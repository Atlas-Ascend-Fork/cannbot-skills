# perf — Conv 前向性能实现（conv2d / conv3d）

> 定位：与 `../conv2d/` **同一条数据流**（GM → L1 → L0 → MMAD → L0C → FIXPIPE），
> 把范式中「性能优化」类章节（tiling.md §1.4/§2.3/§3.1–§3.7、compute-flow.md §6.7/§6.8、
> sync-implementation.md §3）落到可运行的实现，供已理解范式的阶段使用。
>
> **本目录不进入 `example-routes.yaml`**：它与教学版是同一条数据流的两种形态，
> 同时注入会让每个命中 `SlidingWindow` 的算子重复载入两份实现。进入路径是
> `adapters/ascendc/index.md` 的 §3 索引表与 §5 消费规则 3（教学版编码核对 →
> 性能阶段改看本目录）。

## 1 与 `../conv2d/` 的分工

| | `../conv2d/`（教学实现） | `../perf/`（本目录） |
|---|---|---|
| 目的 | 理解数据流与指令语义 | 在正确的前提下压缩搬运量与空转 |
| tiling | 单一路径：贪心绑核 + L1 逐级收缩 | 候选枚举 + 真实 footprint 校验 + 时间模型选优 |
| 绑核 | `do → batch → M` 贪心，不切 N | `batch × mDim × nDim`（M 模式）/ `batch × nDim × hoDim × woDim`（HW 模式），因子切分 |
| 缓冲 | L1/L0A/L0B/L0C 各 1 份 | 各 1–2 份可配；L0C 两半槽 ping-pong，或全槽大 tile |
| 权重 | 仅 BL1 全载态 | 每核 Co/nDim 切片；`fullW` 全量驻留、`groupG` 双 chunk 共享 |
| dtype | fp16 | fp16 / bf16 / fp32（原生 Cube） |
| 空间维 | conv2d_kernel.cpp 内含 D 轴循环 | 拆分为 `conv2d/`（2D）与 `conv3d/`（1D/2D/3D） |

两份都以「函数 + 注释」形式给出，不含构建工程；拉起接入（`<<<>>>` 直调 / aclnn 注册）
由上层工作流技能负责，见 `adapters/ascendc/index.md` §6。

## 2 优化点

### 2.1 tiling 决策

| # | 优化点 | 机理 | 出处 |
|---|--------|------|------|
| T1 | 因子绑核 | 每维绑核数取「该维规模（按分形折算）」与核数的公因子，`mDim \| mTiles`、`nDim \| n1Total`，保证整除无碎片；各维之积 ≤ 核数，不做多波 | tiling.md §2.3 |
| T2 | N 轴切核（nDim） | 每核只装载本核的 `Co/nDim` 权重段，weight 的 GM→L1 流量按 1/nDim 下降 | tiling.md §2.1 |
| T3 | M / HW 双模式 | 宽图或 M 模式 L1 装不下时改走 HW 模式（每核 Ho×Wo 矩形、按行取窗），消除展平 M 的跨行约束 | tiling.md §1.4 |
| T4 | 模式选型门限 | HW 需占满 ≥3/4 核；1×1 核要求时间优势 ≥25%；其余要求 ≥5%；M 模式无可行解时 HW 强制 | tiling.md §2.3 |
| T5 | 四笔账代价模型 | fmap + weight（乘带宽系数）+ output 的每核字节，与 cube 每核乘加；排序以流量为首要项 | tiling.md §2.3/§3.7 |
| T6 | 真实 footprint 校验 | 候选按 kernel 的实际分配式校验 L1/L0A/L0B/L0C 与指令位宽（stride 6bit、filter/dilation/pad 8bit、Dn2Nz 16bit 等），不可行即剪枝 | tiling.md §6 产出校验 |
| T7 | 时间模型 | 每核有效速率（GM→L1、L1→L0、16bit / 原生 fp32 Cube 吞吐）+ 每次 MMAD 固定开销；双缓冲取 max、单缓冲取 sum。速率可取默认标定或由调用方覆盖 | buffer-and-types.md §3.2 |
| T8 | 行安全（rowSafe） | `stride>1 && Wout%16≠0` 时强制每个跨行 M 块从列 0 起，尾块只补齐当前行 | compute-flow.md §6.3 |

### 2.2 核内切分与流水

| # | 优化点 | 机理 | 出处 |
|---|--------|------|------|
| K1 | L0 先决策 | 先按 L0A/L0B/L0C 容量定 `hoL0/woL0/nL0`（块越大 MMAD 次数越少），再由 L0 反推 L1 | tiling.md §3.2 |
| K2 | L1 后决策 | L1 预算内取最大 A/B 侧块，缩块顺序为「先缩 N、再缩 K」 | tiling.md §3.3 |
| K3 | K 全载优先 | K 是唯一 reduce 轴，切 K 代价最高：优先 `kL0 == kChunk`（不切），装不下才按 kL0 分步 | tiling.md §3.6 |
| K4 | 大核 K 分块 | `Kh·Kw` 超出 L0A 容量时按 kL0 切 K，使大核可运行（不是性能项，是可运行性） | compute-flow.md §4.5 |
| K5 | `fullW` 权重驻留 | 整份每核权重装载一次并持有跨全部 M 块，weight 装载次数从「M 块数 × K 块数」降为 1 | compute-flow.md §6.7 |
| K6 | `groupG=2` 双 chunk 共享 | 两块的循环序改为「组 → 通道块 → 块 → kL0」，同一 ccb 的权重 MTE2 只付一次，两块各持独立 L0C 累加器 | tiling.md §3.6 |
| K7 | L1 双槽 | fmap 与 weight 各自 1–2 槽，当前块的 MMAD 期间预取下一通道块的 GM→L1 | tiling.md §3.1 |
| K8 | L0A/L0B 双缓冲 | 乒乓推进按 MMAD 步进（非按通道块），隐藏 L1→L0 装载 | sync-implementation.md §3 |
| K9 | L0C 重叠 | 两个半槽交替，使 chunk i 的 Fixpipe 与 i+1 的 MMAD 重叠 | tiling.md §3.1 |
| K10 | L0C 全槽大 tile | 当 `m×n` 超过半槽上限（32768 fp32）时改用单个全槽（≤65536），以放弃重叠换更大的 tile | 本目录新增 |
| K11 | 事件对按槽分配 | 每个缓冲槽一套独立 RAW/WAR 事件，避免双缓冲下的假依赖与事件错配 | sync-implementation.md §3 |

### 2.3 conv3d 额外项

| # | 优化点 | 机理 | 出处 |
|---|--------|------|------|
| D1 | `doDim` 绑核 | Do 作为独立绑核维（不并入 M），与 batch × nDim × hoDim(× woDim) 联合做因子切分 | tiling.md §2.1/§5 |
| D2 | kd 切片 K 归约 | 每个 D 切片按普通 2D H/W 窗口 im2col，沿 K 堆叠；越界 D 切片在 L1 内软件填零 | compute-flow.md §2.2 |
| D3 | `earlyL1` 预取 | 由代价模型决定是否把下一 K 块的 GM→L1 搬运提前到当前块开头：仅在搬运占比 ≥ 计算一半时开启，避免计算受限场景平白增加 L1 争用 | 本目录新增 |

## 3 优化手段与效果（结构性指标）

下列效果由代码结构直接决定，与具体硬件和实测环境无关：

| 优化点 | 结构性效果 |
|--------|------------|
| T1 因子绑核 | 绑核维度组合数由「逐个尝试」降为公因子集合；每核 M 规模为 16 的整数倍，不产生 MMAD 空尾 |
| T2 N 轴切核 | 每核 weight 搬运量 ∝ `1/nDim`；核数越多收益越高 |
| T3/T8 HW 模式 | 窄列窗形状的 fmap 搬运量按「窗宽 / 整行宽」下降；不再需要跨行 M 块的额外约束 |
| K5 `fullW` | weight 装载次数 `M块数 × K块数 → 1`，A 侧单次行带不变 |
| K6 `groupG` | 每两份 chunk 的 weight MTE2 次数减半 |
| K7–K9 双缓冲 | 装载与计算由串行链变为相邻级重叠；理论每步耗时从 `MTE + Cube` 降到 `max(MTE, Cube)` |
| K10 L0C 全槽 | 单 chunk 可用面积上限 ×2（32768 → 65536 fp32），MMAD 次数与 L1→L0 重装次数按块面积成反比下降；代价是失去 Fixpipe/Mmad 重叠 |
| K11 独立事件对 | 消除双缓冲下的假依赖（性能回退）与事件错配（死锁） |
| D3 `earlyL1` | 搬运受限场景下，K 块之间不再等待；计算受限场景保持关闭以免 L1 争用 |

> 本节只给结构性结论。实际收益随 shape、dtype、硬件与工具链版本变化，**不在此处给数字**；
> 调优时以目标环境的 profiler 数据为准（方法见 `generic/verification.md` §8）。

## 4 使用与接入

本目录与 `../conv2d/` 一致，**只交付 tiling + kernel 主体，不含构建工程**。

| 需要的东西 | 来源 |
|------------|------|
| 目录结构、CMake、安装部署 | `ops/ascendc-direct-invoke-template` / `ops/ascendc-registry-invoke-template` |
| `<<<>>>` 内核直调拉起 | `ops/ascendc-direct-invoke-template` |
| aclnn 注册拉起（含 Cube 核类型声明 `ASCENDC_TPL_KERNEL_TYPE_DECL(KT, ASCENDC_TPL_AIC_ONLY)`） | `ops/ascendc-registry-invoke-template` |
| 用例设计、golden、精度判定 | `generic/verification.md` |

调用契约（每个算子两对 `extern "C"` 入口，host 侧编译）：

```cpp
// 1) host tiling：由规格算 TilingData（0 = 成功）；unsupported=1 表示该 shape 无可行 tiling
void conv2d_calc_tiling(Conv2DTiling *out, uint32_t batch, uint32_t cin, uint32_t hin, uint32_t win,
                        uint32_t cout, uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
                        uint32_t dh, uint32_t dw, uint32_t pt, uint32_t pb, uint32_t pl, uint32_t pr,
                        uint32_t dtypeCode);   // dtypeCode: 0=fp16, 1=fp32, 2=bf16

// 2) kernel 拉起：blocks 取 tiling.nDim*hoDim*woDim*batch(2D) / 再乘 doDim(3D)
void launch_conv2d_kernel(GM_ADDR x, GM_ADDR w, GM_ADDR bias, GM_ADDR y,
                          const Conv2DTiling &tiling, uint32_t blocks, uint32_t inCode, void *stream);
```

`conv3d` 同名对应为 `conv3d_calc_tiling` / `launch_conv3d_kernel`，多出 `din/kd/sd/dd/pdh/pdt` 入参。
TilingData 结构体定义在各自的 `*_tiling_data.h`，host 与 device 必须引用同一份。

### 4.1 换平台：覆盖代价模型标定

候选 tiling 的排序依赖"估算耗时"，其中用到的**带宽与算力无法从平台查询**
（`PlatformAscendCManager` 只提供容量）。这些值以 `Conv2DCostModel` / `Conv3DCostModel`
（定义在各自的 `*_tiling_data.h`）给出默认标定，并在每次调用时传入：

```cpp
// 默认入口：使用内置标定 kConv2DCostModelDefault / kConv3DCostModelDefault
void conv2d_calc_tiling(Conv2DTiling *out, /* 规格入参 */, uint32_t dtypeCode);

// 覆盖入口：同一套 tiling 逻辑，速率由调用方按目标硬件给出
void conv2d_calc_tiling_cm(Conv2DTiling *out, /* 规格入参 */, uint32_t dtypeCode, ConvCostModel cm);
void conv3d_calc_tiling_cm(Conv3DTiling *out, /* 规格入参 */, uint32_t dtypeCode, Conv3DCostModel cm);
```

| 字段 | 含义 | 2D 默认 | 3D 默认 |
|------|------|--------:|--------:|
| `loadRateBperNs` | GM→L1 有效带宽（B/ns/core） | 64 | 34 |
| `mte1RateBperNs` | L1→L0 带宽（B/ns/core） | 320 | 320 |
| `cubeRate16PerNs` | 16bit Cube 吞吐（MAC/ns/core） | 6300 | 6300 |
| `cubeRateFp32PerNs` | 原生 fp32 Cube 吞吐（MAC/ns/core） | 440 | 440 |
| `mmadFixedNs` | 每次 MMAD 固定开销（ns） | 60 | 100 |
| `earlyL1CopyRatio` | 预取门槛：单块搬运 ≥ 计算 × 该比例 | — | 0.5 |

3D 的 `loadRateBperNs` 更低，是因为它的 weight 是 `Kh·Kw` 小片聚集、fmap 是逐通道行聚集，
持续带宽低于 2D 的整行连续拷贝。标定方法见 `adapters/ascendc/buffer-and-types.md` §3。

> 覆盖模型只改变"选哪个候选"，**不改变正确性**：可行性由 `FootprintCheck`
> （与 kernel 实际分配式同口径）判定，与速率无关。参数非法（≤0）时调用方应回落到默认值。

## 5 已知约束

- **groups = 1**：不含分组 / depthwise 逻辑。
- **fp32 走原生 Cube**：不启用 HF32（把操作数舍入到 10 bit 尾数会突破 fp32 精度门），
  因此 fp32 的吞吐显著低于 16bit；如需更高 fp32 性能需另做拆分补偿算法，不在本实现范围。
- **不覆盖** Winograd、FFT、纯 Vector 滑窗等变体（`generic/scene.md` 的差异扩展点）。
- `unsupported=1` 时调用方必须拒绝执行，不得拉起 kernel（buffers 会越界）。
