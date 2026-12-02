# 参考资料：核型声明与 tiling key 改法速查

Stage 2 改造时必读。所有改法的编译期写法、生效范围与验证点。

## 1. 核型声明 API 一览

| 写法 | 位置 | 生效范围 | 典型用法 |
|---|---|---|---|
| `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1)` | kernel 入口函数体内 | 该入口全部 tiling key 的默认核型 | Pattern A |
| `KERNEL_TASK_TYPE(key, KERNEL_TYPE_MIX_AIC_1_1)` | kernel 入口函数体内 | 指定 tiling key | 按 key 分支 |
| `ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1)` | tiling key 头模板参数 | 该模板组合 | Pattern B/C |
| `#define X ASCENDC_TPL_MIX_AIC_1_1` + 宏引用 | tiling key 头 | 全部引用点 | Pattern B 宏映射 |
| `KERNEL_TYPE_MIX_AIC_1_1` 直接作宏值（`FIA_ARCH35_TASK_TYPE`） | 公共头 | 引用的入口 | Pattern B 变体 |
| `ASCENDC_TPL_MIX_AIC_AUTO` | 共享 tiling key 头 | 解析宏 | Pattern E |

## 2. 条件宏写法规范

1. 首选：`#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))`。
2. 同时兼容 devkit 宏别名时（arch92 专属文件内）：`#if defined(__DAV_920R1__) || defined(__DAV_920R2__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))`。
3. `#else` 分支必须保留原 3510 逻辑原样（含 `KERNEL_TYPE_MIX_AIC_1_2`、原 include、原常量），保证 3510 二进制不变。
4. 若同时存在 `__CCE_AICORE__` 判断（310/220 等），`__NPU_ARCH__` 分支独立成块，不合并条件。
5. 注释必须写明映射语义与范围，样板：
   `// A6(ascend960) AIC:AIV为1:1，混合核型由AIC_1_2映射为AIC_1_1（仅影响device侧实例化核型，不影响host tilingKey）`

## 3. tiling key 头文件改法（Pattern B/C）

1. 宏映射：在 `#define` 处加架构分支（见 cv11-adaptation-patterns.md Pattern B），不改动 `GET_TPL_TILING_KEY` 调用与模板参数列表顺序。
2. 新增 SOC 维度（Pattern C）：在 `ASCENDC_TPL_UINT_DECL(SOC_VERSION_TYPE, ASCENDC_TPL_4_BW, ...)` 的枚举中追加 920 值（如 `WQBMMV2_SOC_DAV9201`、`DLQBMM_SOC_MIX_AIC_1_1`），并在 `ASCENDC_TPL_SEL` 组合集中为 920 增加条目；host 侧 `GET_TPL_TILING_KEY` 传参需携带对应 SOC 值。
3. `#elif` 整套模板：`#if` 段（3510 模板集）→ `#elif 9201||9202` 段（920 模板集）→ `#else`（兜底），每段自成模板组合，互不共享 key 数值。
4. 核对 tiling key 位宽不溢出（新增维度占位后总位宽仍 ≤ 64）。

## 4. kernel 入口改法（Pattern A/D）

1. 每个 `extern "C" __global__ __aicore__` 入口独立核对；多入口文件（apt + 非 apt）逐个覆盖。
2. `KERNEL_TASK_TYPE_DEFAULT` 在 `GET_TILING_DATA*` 之前声明。
3. 920 分支若需切换 include（920 专属头/调度器），include 放在文件级 `#if` 中（flash_attention_score_grad_apt.cpp 模式），入口内只保留核型与实现选择。
4. arch92 专属入口命名约定：`*_entry_arch92.h` / `*_apt_arch92.cpp` / `*_920.h`；共享件放 `arch35_92/` 并在文件内用 `#if` 微分支。

## 5. 验证点

1. 分别以 `--soc=ascend950` 与 `ascend960dt/ascend960pr` 编译，确认 950 产物中核型宏展开仍为 1_2（可用预编译输出 `-E` 抽查 `KERNEL_TASK_TYPE_DEFAULT` 展开结果）。
2. grep 检查：`rg "9201" <op>/op_kernel` 的每个命中都人工归类（核型/调度/能力/注释）。
3. 运行期核对：msdebug 观测 AIC/AIV 核数与 `aivNumRatio`（如算子透传该字段）符合 1:1。
4. UT：host tiling UT 中对核数、比例字段的断言按 920 分支补齐（rotate_quant tests/ut 样板：`EXPECT_EQ(data->aivNumRatio, expectedAivRatio)`）。
