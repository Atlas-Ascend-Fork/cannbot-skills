<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式 CANNBotDSL 实现指引

> **层级**：CANNBotDSL 语言适配层叶子文档。通用层算法见 [../../generic/index.md](../../generic/index.md)；谓词真值见 [capability-mapping.md](capability-mapping.md)。
>
> 本文描述通用层算法到 DSL 三层结构、编译实例、Buffer/workspace、同步与验证的落地设计；具体 API 签名以目标版本资料为准，本文不复制完整 API 签名。本适配层不携带 example 目录。

## 1 算法路径 → DSL 三层结构映射

| 路径 | 通用层模型 | DSL 落地 | 关键约束 |
|---|---|---|---|
| FastDFT（直接 DFT） | 小 N 直接 DFT 矩阵乘/逐频点求和，norm 折叠 | Host 计算形状与 scale；Kernel 用 SIMT grid-stride 按输出 `(b,k)` 计算；每线程一个频点 | `TRIG_GEN`/`SIMT_VF`/`COMPLEX_LAYOUT`；相位整数模归约；输出实虚交错 |
| FastDFT（矩阵乘） | `Y = X · W`，W 为 DFT 矩阵（含 norm） | Host 选矩阵 tile；SIMT kernel 生成交错列布局的 W 到 GM；Cube kernel 用 `cb.matmul` 分块 N/K 累加 | `PLAN_GEN`、`CUBE_MATMUL`、`MATMUL_TILE`、`GM_WORKSPACE`、`MTE_COPY`；M/N/K 对齐与补齐 |
| Cooley-Tukey（radix-2） | 2 的幂长度：bit-reversal + 逐级蝶形 | 每 block 负责一个 batch；UB 双 Buffer 存 real/imag；阶段间 `cb.simt.syncthreads()`；输出半频谱 | `SIMT_VF`、`COMPLEX_LAYOUT`、`UB_BUDGET`、`DOUBLE_BUFFER`；`n` 为 2 的幂 |
| Cooley-Tukey（三级混合基） | `n = a*b*c`，三级小 DFT + twiddle | 每 block 负责 batch；UB 内两级 Buffer 交替：小 DFT → 合并 b → 合并 a；相位归约后 `sincos` | 因子 `a,b,c` 的乘积等于 `n`；静态 Buffer 容量；阶段同步；输出半频谱 |
| Bluestein | chirp-z：补零到 `M=next_pow2(2n-1)`，卷积用两次 FFT 与一次 IFFT | 每 block 生成自身使用的 `b` plan（或由前序 kernel 生成），再做 `a` 序列、乘 `b` 频谱、IFFT、乘 `conjBeta`、截取 | `TRIG_GEN`、`SIMT_VF`、`GM_WORKSPACE`/`Buffer`、`UB_BUDGET`；`b` 的负偏移包装、`1/M` 缩放 |
| 2D 行列分离 | 行 FFT → 转置 → 列 FFT → 转回 | 复用 1D 路径（按行/列 batch 展开），转置用 SIMT/视图或 `mem_copy` 分段 | 复用 FFT 路径与同步模型；转置额外临时区与容量核算 |
| STFT（扩展） | 分帧/窗 + 帧内 DFT | AIV/SIMT 分帧与窗提取 → DFT 矩阵乘/FFT → 频点截取与输出整理 | `WINDOW_FRAME` 以组合实现（视图/切片 + `mem_copy` + SIMT）；帧数 `T=(L-nfft)//hop+1`；onesided/normalized/return_complex |

## 2 代码组织（三层职责）

| 层 | 职责 | 边界 |
|---|---|---|
| 公开入口 | 校验 dtype/shape/layout/device/norm/n；准备输出与 workspace；选择算法路径；调用 Host 程序 | 不把设备计算藏在入口或可达辅助函数；不用 torch 设备小算子补算公开结果 |
| Host launcher | 读取元数据、建立零拷贝视图、按配置选择编译实例并启动 kernel | 不读运行期 GM 值（构图期不可读）；只做元数据/分配/视图/启动 |
| Kernel | 系数生成、DFT/FFT 运算、阶段重排、归一化、同步与有效范围写回 | 输入输出布局与语义由规格决定；无效尾块不写入 |

## 3 元数据与编译实例

DSL 不使用 `TilingKey`/`TilingData` 载体，设计按下述方式组织：

1. **运行期元数据**：用 params Tensor（GM 数组）或 kernel 实例属性传递 `n`、batch、norm、路径配置、workspace 偏移等；也可以把形状/路径作为编译期常量。
2. **编译期配置**：影响生成代码的参数（算法路径、`n`、`batch`、线程数、因子 `a/b/c`、`M`、tile 大小、sign/方向等）放入 `Constexpr`/kernel 实例构造参数，不同配置对应独立编译实例。
3. **缓存**：用 `cb.compile(host_launcher, *TensorSpec)` 得到可调用程序，并以 `(algorithm, n, batch, norm, threads, core_count, ...)` 为缓存键；同一形状/配置复用程序对象。
4. **路径分派**：Host 侧 Python 根据 `n`、因子分解、目标设备能力选择算法路径；kernel 内只做已选定路径的计算，不做运行期算法分支。
5. **输出契约**：R2C 输出末轴 `n//2+1` 个复数（实虚交错时最后一维为 2）；C2C 输出 `n` 个复数；C2R 输出 `n` 个实数；STFT 按 `onesided`/`return_complex` 组织输出形状。
6. **平台事实**：生成设计/代码时从目标平台信息获取并固化 `CUBE_VECTOR_RATIO`（1:1 或 1:2），不得假设固定 1:2；代码运行期通过 `get_platform_info()` 获取 `core_num`、`cube_core_num`、`vector_core_num`，通过 `get_mem_size()` 获取 UB/L0/L1 容量；核数、容量不写死，启动配置与 tile 按运行期查询值推导。

## 4 Buffer / RingBuffer / workspace 规划

1. **片上 Buffer**：`Buffer(MemLoc.UB, dtype, make_layout(shape))` 的 shape 为编译期静态值；实/虚分平面时至少需要 `re`/`im` 两组 Buffer；FFT 阶段间用 A/B 两套 Buffer 交替（或 `RingBuffer` 多槽）。
2. **容量预算**：UB 可用预算 = 运行时 `get_mem_size("ub")` 查询值扣除混合 SIMT 的数据缓存/诊断等运行资源；L0/L1 容量同样从 `get_mem_size` 运行时查询；多 Buffer、分形补齐、double buffer 的占用全部计入，不写死容量或核数；超出时减小 tile/改用 GM 临时区。MB 级 plan/多次 FFT 中间量放 GM workspace，不放 UB。
3. **GM workspace**：Host 用 `torch.empty` 分配 plan/中间 workspace/输出；plan 与计算区分离，按形状与核数计算容量；输入张量只读，不修改输入。
4. **有效范围与尾块**：`tile_slice`/显式切片表达有效范围；L0C 有效列/行用 `cb.from_tensor(acc, layout=make_layout(valid_shape))` 取视图后再 `mem_copy` 到 GM；不把补齐区写入公开输出。
5. **搬运与布局**：GM→L1 通过 `mem_copy` 完成 ND→NZ 布局转换；右矩阵在 L0B 按 `(N, K)` 组织（`b_l1.permute(1,0)`）；切片时避免全开放 `:`，使用显式起止/`None`/`tile_slice`。
6. **RingBuffer**：仅当阶段间需要多槽位生产/消费流水时使用，`next_write()`/`next_read()` 配对推进；纯阶段内临时量用 Buffer 即可，深度按容量和在途数据量核定。

## 5 各路径落地设计

### 5.1 FastDFT

**SIMT 直接 DFT（任意 n）**

- 输出任务空间为 `batch × (n//2+1)`；线程以 block/thread 两级 grid-stride 遍历输出 `(b,k)`。
- 第 `(b,k)` 个输出：
  - 相位先在整数域计算 `phase = (uint64(k) * uint64(t)) % n`（64 位中间量），再转 `float32` 角度 `-2π * phase / n`，避免大 `t` 时溢出与 `float32` 角度归约误差；
  - 用 `cb.simt.sincos(angle)` 返回的 `(sin, cos)` 累加 `re += x * cos`、`im += x * sin`（若需要可加 Kahan 补偿或直接累加，按精度与成本取舍）；
  - 输出乘 norm 的 `scale`。
- 适合任意 n 与中小规模；`batch` 展平为二维视图 `(batch, n)`。

**Cube 矩阵乘（`cb.matmul`）**

- 设计 DFT 矩阵 `W`：形状 `(n, cols_pad)`，有效列为 `2*(n//2+1)` 交错 `[cos, -sin, ...]`（列 `2k` 为实部、`2k+1` 为虚部），`cols_pad` 补齐到 64 的倍数；补齐列与补齐行置 0。
- 由 SIMT kernel 在设备侧生成 `W`（`phase=(t*k)%n`，`sincos`，按列写实/虚部并乘 `scale`），或作为外部/前序 kernel 的 plan 输入。
- Cube 侧按 N/K 分块（如每块 64）循环：`GM→L1`（ND→NZ）、`L1→L0A/L0B`（B 侧 `permute`）、`cb.matmul(acc, a_l0, b_l0, init=(kt==0))` 累加；每块 N 完成后用 `from_tensor` 取有效列搬回输出。
- 对齐约束：`M/N` 按 16、`K` 按 `32B/元素字节` 补齐；`L0A/L0B`/`L0C`/`L1` 容量从 `get_mem_size` 运行时查询并决定 tile；`M/N/K` 不超过接口范围；不满足时拆分 M/N/K 或补齐置零。
- 输出布局：`y[b, k, 0]` 为实部、`y[b, k, 1]` 为虚部；norm 已在 `W` 中折叠，输出不再乘 scale。

### 5.2 Cooley-Tukey

**radix-2（2 的幂 n）**

1. 每个 block 负责 batch 子集（`for b in range(block, batch, core_count)`）；block 内维护 `re/im` 两组 UB Buffer，长度 `n`。
2. 搬入输入实部、虚部置 0；做 bit-reversal 置换（线程按索引跨步，配对位置仅由一侧线程交换）；`syncthreads()`。
3. 逐级蝶形：`length = 2,4,...,n`，每级 `half=length/2`，蝶形对 `(i0,i1)` 乘旋转因子 `exp(-j2πj/length)`；每级后 `syncthreads()`。
4. 输出只写前 `n//2+1` 个频点并乘 norm scale；实虚交错输出。
5. 线程数与 block 数按任务量/UB 预算选择；block 内同步必须全覆盖。

**三级混合基（`n=a*b*c`）**

1. 将 `n` 分解为有序三因子 `a,b,c`（可含 1；每因子按目标设计上限，如 64）；`m=b*c`。
2. 每个线程负责若干最终/中间索引，在 UB 的双 Buffer（A/B 各 real/imag）间做三阶段：
   - 第一阶段：对每个 `(j,j2)` 做长度 `c` 的 DFT，写 B（索引可按 `(j*b+j2)*c+p2` 组织）；
   - 第二阶段：对 `p=q2*c+p2` 做 `b` 点合并并乘 twiddle，写 A（索引 `j*m+p`）；
   - 第三阶段：对每个 `p` 做 `a` 点合并并乘 twiddle，写 B（索引 `q*m+p`，即自然输出序）。
3. 每个阶段结束 `syncthreads()`；相位用 64 位整数模归约后求角（或等价的相位分解），再 `sincos`；输出截取 `n//2+1` 频点。
4. 因子选择兼顾小 DFT 规模和阶段运算量；Buffer 静态长度按 `n` 分配（四组 `n` 个 float）；超出 UB 时切 batch 或改用 GM workspace。

**说明**：radix-2 与混合基共享阶段同步、双 Buffer 与输出截取设计；实现路径按 `n` 的因子结构与目标容量选择，不同路径独立编译实例。

### 5.3 Bluestein

1. 取 `M = next_pow2(2n-1)`（最小满足卷积无混叠的 2 的幂；它是通用层 `M ∈ [2n-1, 2*next_pow2(n)]` 搜索区间中的一种选择）；`M` 进编译配置。
2. 计划序列：
   - `b[m] = exp(+jπ m²/n)`，`m=0..n-1`；负偏移 `m'=M-m` 对称填充；其余为 0；相位用 64 位整数 `m² mod (2n)` 归约；
   - `a[t] = x[t] * exp(-jπ t²/n)`，`n` 之后补零到 `M`；
   - 对 `b` 和 `a` 做正向 FFT（复用 radix-2 FFT 设计），相乘得卷积频谱，再 IFFT 并乘 `1/M`；
   - 输出 `k=0..n//2`：乘 `exp(-jπ k²/n)` 与 norm scale，写 `y[b,k,0/1]`。
3. `b` 只依赖 `n`，可每 block 独立生成（无需跨核共享），或由同 stream 前序 kernel 生成到 GM plan。
4. UB 需四组 `M` 长度 float（`a_re/a_im/b_re/b_im`）或按阶段复用；`M` 较大时改 GM workspace + 分块搬运。
5. 反向 FFT 的 `1/M` 缩放只施加一次；`conjBeta`/norm 缩放不重复叠加。

### 5.4 2D 与 STFT 扩展

- **2D**：把行/列分别展开为 batch 维复用 1D FFT；行 FFT → 转置 → 列 FFT → 转回；转置额外 workspace 与同步按 `UB_BUDGET`/`GM_WORKSPACE` 规划。
- **STFT**：按 `T = (L - nfft) // hop + 1` 分帧；`winLength < nfft` 时窗居中补零；帧内 DFT 复用 FastDFT/FFT；按 `onesided` 截取 `nfft//2+1` 或 `nfft`，按 `return_complex` 组织输出，`normalized` 缩放可折叠到窗/系数。
- STFT 的 `WINDOW_FRAME` 采用组合实现（无专用窗口/分帧原语）：用视图/切片 + `mem_copy` + SIMT 逐元素实现；实现时验证非整窗、居中补零、hop 边界与多帧布局。

## 6 同步与 plan 发布

- **块内**：UB 阶段之间的读写依赖用 `cb.simt.syncthreads()`；所有线程必须到达同一屏障，不放在部分线程分支内。阶段内写不同位置的线程无需额外同步，读其他线程写入的 UB 必须屏障。
- **块间**：按 batch/帧分块时不同 block 的写域互不重叠，不依赖块间同步。
- **plan 生成**：优先每 block 独立生成所需 plan 子集，或由同 stream 前序 kernel 生成到 GM（利用流顺序，不依赖跨核发布）；若必须跨核发布，按目标版本官方同步接口和参与核集合设计，并在产出中说明依据。
- **跨引擎**：SIMT 与搬运/矩阵乘的交接由 Buffer 访问依赖和阶段边界保证；显式同步只在需要跨线程/跨阶段可见性时添加。

## 7 精度、布局与接口约定

- **相位**：大 `t` 的 `k*t` 或 `m²` 先在 64 位整数域取模（`% n` / `% 2n`）再转为 `float32` 弧度，避免 32 位溢出；`sincos` 返回 `(sin, cos)`，注意顺序。
- **累加**：默认逐项累加；n 较大或对精度敏感时可用 Kahan 补偿或分块累加；精度口径与独立 golden 对齐。
- **归一化**：Host 计算 `scale`（backward=1、forward=1/n、ortho=1/√n）；FastDFT 折叠进 `W`，其他路径在输出或系数阶段乘入，避免重复缩放。
- **布局**：复数拆 real/imag 分平面组织；输出按接口约定实虚交错；R2C 只写 `n//2+1` 个频点（交错时为 `2*(n//2+1)` 个元素）。
- **边界**：`n=1`、非对齐/奇数长度、非 2 幂、质数长度、`batch=0` 按路径能力处理；不支持时在 Host 返回明确错误，不在 kernel 内静默截断。

## 8 陷阱与自检

### 8.1 常见陷阱

| 陷阱 | 规避 |
|---|---|
| 构图期读取运行期 GM 值 | Host 只读 shape/dtype/device 元数据；值依赖走参数 Tensor/kernel 内读取或前序 kernel |
| 全开放切片 `[:, :]` | 使用显式起止、`None` 或 `tile_slice`；L0C 取有效范围用 `from_tensor` |
| Matmul N/K 未对齐 | M/N 按 16、K 按 32B/元素字节补齐；补齐区置 0；不为无效列写输出 |
| 相位直接算 `-2π*k*t/n` | 先在 64 位整数域 `% n`（或 `% 2n`）归约，再转角度；避免溢出与大角度 float32 误差 |
| `sincos` 返回值顺序 | `cb.simt.sincos(x)` 返回 `(sin, cos)`；写复数时确认实部取 `cos`、虚部取 `sin`（按角度符号约定） |
| `syncthreads` 放在分支/不同迭代次数中 | 屏障放在所有线程共同到达的阶段边界；循环内屏障要求同 block 线程迭代结构一致 |
| 复数/交错布局混用 | 计算阶段使用分平面 Buffer，输出阶段统一转交错；不要在同一缓冲区混用两种索引 |
| 双缓冲/临时区溢出 | 四组 `M`/`n` Buffer 与矩阵 tile 都计入 UB/Capacity 预算；大尺寸改 GM workspace |
| 运行时算子分支 | 算法路径由 Host 选择并编译独立实例；kernel 内不做路径运行期分支 |
| Host 侧 torch 设备补算 | 输出/workspace 仅 `torch.empty`，不在入口做设备乘加/转换/初始化 |
| 反向缩放叠加 | Bluestein 的 `1/M` 与 norm 缩放各只施加一次；通过 golden 验证 |
| 未确认跨核同步形态 | 采用每 block 独立 plan 或同 stream 前序 kernel；使用跨核同步前核对目标版本接口与参与集 |
| 平台事实写死或假定固定 1:2 | `CUBE_VECTOR_RATIO` 在生成设计/代码时从平台信息获取并固化；代码运行期用 `get_platform_info()` 获取 core_num/cube/vector 核数、用 `get_mem_size()` 获取 UB/L0/L1 容量；核映射与 tile 按实际值推导 |

### 8.2 产出与验证义务

每个 DSL 实现决策按如下格式回答：

```text
适用前提 → 最小代码位置/伪代码 → 生命周期或同步不变量 → 对应 Unit 测试
```

- 数学语义、输出 shape/dtype/布局以当前算子规格为准；Buffer 容量、tile、线程/核配置按数据流与资源预算推导。
- 引用待确认/运行时核定项（混合 VF `THREAD_MAX` 上限、混合 SIMT 实际可用 UB 预算、跨核同步参与集/行为等）的结论必须声明假设并给出验证义务。
- 用独立 golden 覆盖：不同 `n`（2 的幂/非 2 幂/质数/奇数）、`batch` 规模与多维 shape、`norm=1/2/3`、边界与极值、布局与尾块；golden 不依赖被测算子实现。
- 执行资源核对：UB Buffer 总字节数、workspace 大小、Matmul tile 容量与对齐、输出有效范围。

## 9 扩展方式

新增频域变换或变体时按以下接入点扩展，复用已有设计模型：

1. **算法路径**：在通用层算法路由中定义判据，DSL Host 选择独立编译实例；共用 FFT/DFT/plan/输出截取组件。
2. **元数据**：新参数进入 params Tensor 或编译期常量；保持输出 shape/布局/norm 契约一致。
3. **资源模型**：复用 Buffer/workspace 预算、tile 与对齐规则；仅在新增中间量时扩展容量推导。
4. **同步**：优先块内 `syncthreads` 与 block 独立分工；需要全局发布时按 capability-mapping 的接口与验证义务补证。
5. **能力合同**：新算法引用新能力时，先在通用 `capability-contract.md` 定义谓词，再在本适配层 `capability-mapping.md` 填真值/验证义务，最后更新本指引。
