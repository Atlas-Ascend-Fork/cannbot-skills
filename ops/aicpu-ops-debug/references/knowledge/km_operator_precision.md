# AICPU 算子精度问题定位知识地图

> **文档目的**：为 AI 提供 AICPU 算子精度问题的系统性定位指南，使 AI 能够按照结构化流程逐步分析、匹配根因并给出修复建议。

---

## 1. 场景识别（精度分析第一步）

收到精度问题后，**首先必须明确**以下两个关键信息，它们直接决定后续整个定位流程的走向。

### 1.1 问题来源

| 来源 | 处理原则 |
|------|----------|
| **实际网络使用场景** | 必须定位根因并修复，不允许以"复检通过"作为规避路径 |
| **泛化用例场景** | 可使用泛化用例判定规则复检、标杆切换等策略辅助判定 |

### 1.2 标杆类型

| 标杆类型 | 说明 |
|----------|------|
| **单标杆（CPU 或 GPU）** | NPU 只需对一个标杆对齐 |
| **双标杆（CPU + GPU 同时比较）** | 可能存在天然不对齐的情况（见 1.3） |

### 1.3 双标杆天然不对齐策略

#### double / complex128

- 无法通过升精度规避，双标杆下会天然失败
- 若基于 **CPU单标杆** 或 **GPU单标杆** 能通过，说明算子精度正常，提供单标杆执行结果即可
- 后续若有明确需求要求和 CPU 或 GPU 对齐精度，则根据需求调整精度标杆

#### complex64

- **方案一**：升精度到 complex128，用例在双标杆下能通过（double 和 complex128 使用 CPU 作为单标杆复跑）
- **方案二**：按泛化用例判定规则（见 2.1 节）复跑并校验是否通过
  - 若通过则认为精度正常
- 若换标杆/复检都没过，需要进一步确认算子实现路径（见第 6 章）

---

## 2. 精度判定规则

### 2.1 两套判定规则

AICPU 算子精度判定使用两套规则，**泛化用例场景默认使用泛化用例判定规则**，实际网络使用场景使用精度标准主文档：

| 规则 | 适用场景 | 关键判定内容 |
|------|----------|--------------|
| **精度标准（主文档）** | 实际网络使用场景 | 算子精度判定的总体规则，包含各数据类型的判定指标、阈值和公式 |
| **泛化用例判定规则** | 泛化用例场景 | 主文档的补充版本，针对泛化用例的判定规则，按其判定指标和阈值逐项校验 |

判定流程要点：
- 数据类型为 **double / complex128**：双标杆下天然失败，按 1.3 节策略走单标杆验证
- 数据类型为 **complex64**：优先升精度到 complex128 复跑双标杆；或按泛化用例判定规则复检
- 其他数据类型：按泛化用例判定规则的判定指标和阈值逐项校验
- 具体的判定指标、阈值和公式请查阅所用 CANN 版本对应的精度标准文档

---

## 3. 常见误报排除清单

以下情况被报成"精度问题"，但实际并非算子 bug。**在进入根因分析前先逐项排除**：

| # | 误报类型 | 说明 | 排查方法 |
|---|----------|------|----------|
| 1 | **版本不匹配** | 测试环境 CANN 版本与标杆版本不一致 | 确认 CANN 版本号是否一致 |
| 2 | **输入数据超范围** | FP16 输入超出表示范围（±65504）导致饱和，不是算子 bug | 检查输入数值范围是否在数据类型表示范围内 |
| 3 | **期望值本身错误** | 标杆脚本有 bug，算出来的"正确答案"其实是错的 | 用 TF/PyTorch 单独验证标杆结果 |
| 4 | **环境差异（芯片型号）** | 不同芯片型号之间，硬件行为本身可能不同 | 确认芯片型号是否与标杆环境一致 |
| 5 | **数据生成方式不一致** | np.random.seed 不一致，或数据范围设置不同导致输入本身就不同 | 确认种子和数据生成逻辑完全一致 |

---

## 4. 环境信息采集清单

定位精度问题前，**必须采集以下信息**（AI 可逐条向用户询问）：

- [ ] CANN 版本号
- [ ] 芯片型号（请向用户确认具体型号）
- [ ] 数据类型（float32 / float16 / complex64 / complex128 / double / ...）
- [ ] 输入 shape 和数值范围
- [ ] 标杆类型（单标杆 CPU / 单标杆 GPU / 双标杆）
- [ ] 标杆框架（PyTorch / TensorFlow）
- [ ] 是否走 AICPU（aclnn or 图模式）
- [ ] 精度失败的数值差异量级（差多少？最后几位？数量级？）

---

## 5. Broadcast 限制排查

### 5.1 触发条件

当算子执行报错，且涉及 broadcast 操作时，优先排查本限制。

### 5.2 限制规则

当满足 broadcast 关系的两个输入 a 和 b 的数据类型或推导后的数据类型在以下类型中时：

**COMPLEX64、COMPLEX128、DOUBLE、INT16、UINT16、UINT64**

除了满足基本广播规则，还需满足如下条件，否则广播会失败，导致算子执行报错：

> **条件：连续的需要广播的轴和连续的不需要广播的轴合并之后的维度要求小于 6。**

### 5.3 举例

- **广播失败**：`a.shape=(5,1,5,1,5,1)`，`b.shape=(5,5,5,5,5,5)`，没有需要合并的轴，最后维度为 6，**广播报错**
- **广播成功**：`a.shape=(5,1,5,5,1,1)`，`b.shape=(5,5,5,5,5,5)`，在第 2 和 3 维都不需要广播，4 和 5 维都需要广播，分别连续合并，合并后的维度为 4，**广播成功**

### 5.4 参考文档

各开源仓均有对外资料，链接如下：

| 仓库名 | 链接 |
|--------|------|
| ops-cv | https://gitcode.com/cann/ops-cv/blob/master/docs/zh/context/broadcast_relationship.md |
| ops-math | https://gitcode.com/cann/ops-math/blob/master/docs/zh/context/broadcast_relationship.md |
| ops-nn | https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/broadcast_relationship.md |
| ops-transformer | https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/context/broadcast_relationship.md |

---

## 6. 确认算子实现路径

确认算子到底走的是哪条实现路径，是精确定位的关键。

### 6.1 aclnn 模式

查看代码中 `AicpuTaskSpace` 的第三个参数：

```cpp
static internal::AicpuTaskSpace space("OpType", ge::DEPEND_IN_SHAPE, true/false);
```

- 第三个参数为 `true` → 走 **TensorFlow 原生实现**
- 第三个参数为 `false` → 走 **AICPU 自研实现**

### 6.2 图模式

查看配置文件：

| 配置文件 | 含义 |
|----------|------|
| `aicpu_kernel.ini` 支持 | AICPU 自研实现 |
| `aicpu_kernel.ini` 不支持，但 `tf_kernel.ini` 支持 | 大概率走 TensorFlow 原生实现 |

排查命令：
```bash
grep 算子名 aicpu_kernel.ini tf_kernel.ini
```

### 6.3 日志确认（最准确）

设置日志级别为 **info**，执行算子后查看日志关键字：

| 关键字 | 含义 |
|--------|------|
| `RunCpuKernel` | 自研实现 |
| `RunTfKernel` | TensorFlow 原生实现 |

自研实现日志示例：
```
KERNEL_LOG_INFO("RunCpuKernel[%s], run time is [%lf] us.", type.c_str(), ...);
```

TF 原生实现日志示例：
```
AICPUE_LOGI("End Compute: RunTfKernel:%s, run time is [%lf] us.", op_kernel_->name().c_str(), ...);
```

### 6.4 TensorFlow 原生实现的通用判定原则

> **适用于所有走 TensorFlow 原生实现的算子**

TensorFlow 原生实现的数值行为对齐 TensorFlow，与 PyTorch 可能存在固有差异。针对算子在 AICPU 上执行（调用 TensorFlow 原生实现）时出现与 PyTorch 精度不一致的问题，按以下原则判定：

| 条件 | 判定与处理原则 |
|------|------|
| **有模型场景**（如 torch.sin/torch.svd/torch.mean 实际使用 complex64） | 属于需解决的精度一致性问题：将对应数据类型路由到 AICore 侧实现（可参考 7.1 案例 2 的路由规避方式），以保证与标杆的精度一致性 |
| **无模型场景**（仅泛化用例触发） | 属于已知的框架实现差异（TensorFlow 原生实现与 PyTorch 数值行为不同），非算子缺陷，当前版本不修改算子实现 |

### 6.5 自研算子标杆框架确认

适用场景：确认走 AICPU 自研实现（日志关键字 `RunCpuKernel`），但精度与标杆不一致。

**排查步骤**：

1. **确认标杆使用的是 PyTorch 还是 TensorFlow**
2. **若标杆为 PyTorch** → 用 TensorFlow 写一个该算子的简单 demo 测试
3. **对比 TF demo 结果与 NPU 结果**：
   - 若一致 → 自研实现是对标 TF 的，差异来自 TF 与 PyTorch 行为不同（框架差异，非 bug）
   - 若不一致 → 自研实现本身有 bug，进入根因匹配（第 7 章）
4. **若确认是 TF/PyTorch 差异** → 研究 PyTorch 源码，评估自研是否可修改实现来对齐 PyTorch 精度

---

## 7. 高频根因分类与典型案例

### 根因分类总览

| # | 根因类别 | 典型案例数 | 识别特征 |
|---|----------|------------|----------|
| 7.1 | C++ 未定义行为（UB）— Eigen 向量化溢出 | 2 | x86 通过 ARM 失败；标量通过向量失败；complex 类型 |
| 7.2 | 编译优化精度差异（fmadd/ffp-contract） | 1 | O2 编译；ARM vs x86 精度微差；反汇编可见 fmadd 指令 |
| 7.3 | 代码逻辑分支错误 | 1 | 特定参数组合触发；mask/strides/空输入等边界条件 |
| 7.4 | 标杆变更未同步 | 1 | 标杆近期有变更；特定场景返回值与期望不一致 |
| 7.5 | 框架特性内存管理遗漏 | 1 | 新特性上线后出现；脏数据模式；cache/复用场景 |

---

### 7.1 C++ 未定义行为（UB）— Eigen 向量化溢出

#### 根因本质

根据 C++ 标准，浮点数转换为整数类型时，若转换后的值超出目标类型可表示范围，属于 **Undefined Behavior（UB）**：

```cpp
float a = -299.0f;
uint8_t b  = static_cast<uint8_t>(a);   // UB: -299 超出 uint8_t 范围
uint32_t c = static_cast<uint32_t>(a);  // UB: -299 超出 uint32_t 范围
```

AICPU 算子底层依赖 TensorFlow 编译的 Eigen 库。Eigen 开启 `EIGEN_VECTORIZE`（SIMD 向量化优化）后，在处理 complex64 类型、vector 及以上维度的批量数据时：
- **x86**：SSE/AVX 指令完成向量化转换，"看起来正常"，但这只是当前实现的结果，并非 C++ 标准保证
- **ARM**：NEON 不支持 complex→int 的 SIMD 转换，Eigen 退回 fallback 路径执行普通 C++ 实现，执行了 UB 代码，得到不同结果

**关键认知**：
1. fallback 本身不是 Bug，是 Eigen 在 ARM 上因 SIMD 能力不足的正常退回策略
2. ARM 不是问题所在，不同 ARM 环境表现也可能不同
3. 根本问题是代码依赖了 UB，两个平台的结果都不被 C++ 标准保证

#### 案例 1：SplitV 算子 AICPU 精度失败

**问题描述**

aclnnSplitTensor、aclnnSplitWithSize 涉及的 SplitV 算子，在 EVB 单板走 AICPU 场景出现精度失败。

**问题分析**

ARM 平台触发 C++ 未定义行为（UB），与 x86 表现不同。

验证代码：
```cpp
#include <iostream>
int main() {
    float a = -299.0f;
    uint8_t b = static_cast<uint8_t>(a);
    std::cout << static_cast<uint32_t>(b) << " " << static_cast<uint32_t>(a) << std::endl;
    return 0;
}
```

| 平台 | `uint8_t` 结果 | `uint32_t` 结果 |
|------|----------------|-----------------|
| x86 | 255 | 4294967295 |
| ARM | 0 | 0 |

这是同一 UB 在不同平台的不同实现表现，根本问题是代码依赖了未定义行为，而非 ARM 平台缺陷。x86 上"看起来正常"也只是 UB 的某种实现结果，并非正确行为。

**问题结论**

**非问题关闭**（2025-11-26）。经分析，x86 和 ARM 的结果都不被 C++ 标准保证，两个平台均处于 UB 状态。最终判定为非问题。

---

#### 案例 2：aclnnExp/aclnnInplaceExp complex64 精度失败

**问题描述**

aclnnExp、aclnnInplaceExp 算子单标杆高精度通过，但新增泛化用例中，**complex64 数据类型**出现精度失败。失败用例的输入 shape 为 vector 及以上维度，标量场景不受影响。

**问题分析**

AICPU 路径的 Exp 算子底层依赖 TensorFlow 编译的 Eigen 库。TensorFlow 编译 Eigen 源码时开启了 `EIGEN_VECTORIZE`（SIMD 向量化优化），该优化在处理 complex64 类型、vector 及以上维度的批量数据时，向量化指令导致中间计算结果溢出，从而产生精度误差。标量场景不受影响是因为未触发向量化计算路径。

代码修改（PR [#727](https://gitcode.com/cann/ops-math/pull/727/diffs)）：

```cpp
// 修改前：所有类型都走 AICPU
static internal::AicpuTaskSpace space("Exp", ge::DEPEND_IN_SHAPE, true);

// 修改后：complex64 类型不走 AICPU，改为走 AICore
static internal::AicpuTaskSpace space("Exp", ge::DEPEND_IN_SHAPE,
    self->GetDataType() != ge::DataType::DT_COMPLEX64);
```

采用路由规避策略，禁止 complex64 走 AICPU（Eigen）路径，改走 AICore 计算，从根本上规避 UB 场景。

**问题结论**

**问题解决关闭**（2026-01-21）。缺陷归属为本组件问题，编码阶段引入，根因为代码逻辑实现错误。采用路由规避策略（而非修复 Eigen 源码），通过禁止 complex64 走 AICPU 路径，从根源上消除溢出场景。

---

### 7.2 编译优化精度差异（fmadd/ffp-contract）

#### 根因本质

编译选项 `-O2` 默认开启 `-ffp-contract` 后，ARM 编译器生成 `fmadd`（浮点数加乘融合）指令。`fmadd` 将浮点数的乘法和加法看作不可分割的一个操作，**不对中间结果进行舍入**，导致精度与不使用融合指令时存在差异。

验证方法：
1. 反汇编确认存在 fmadd 指令：`objdump -d <binary> | grep fmadd`
2. 关闭 ffp-contract 重编验证：`g++ -O2 -ffp-contract=off ...`
3. 对比关闭前后精度结果

#### 案例：ACLNNInverse float32 精度标杆对比有差异

**问题描述**

MatrixInverse（Inverse）算子输入为 float32 类型，在 ARM Kd85 上精度值与标杆不一致。

**问题分析**

ARM 环境下编译选项 O2 默认开启 `-ffp-contract`，生成 `fmadd` 指令。`fmadd` 是 `fadd` 和 `fmul` 的融合优化指令，将浮点数乘法和加法视为不可分割的操作，不对中间结果进行舍入，导致精度上与标杆存在差异。

反汇编验证：
```bash
# 开启 ffp-contract（默认）
objdump -d demo | grep fmadd
# 结果：大量 fmadd 指令，如：
#   401b38:  1f492000  fmadd  d0, d9, d6, d6
#   404b3c:  1f4c2008  fmadd  ...
# ...（数十条 fmadd）

# 关闭 ffp-contract 后重编
g++ -O2 -ffp-contract=off demo_matrixslove.cc -o demo_off
objdump -d demo_off | grep fmadd
# 结果：无 fmadd 指令，精度差异消失
```

**问题结论**

**按已知编译差异处理，不修改算子实现。**

ARM 编译器 `-ffp-contract` 导致的精度差异属于融合乘加指令（fmadd）不舍入中间结果带来的预期行为，强制关闭该编译选项会影响算子性能。在通过反汇编和关闭 `-ffp-contract` 重编确认差异仅由 fmadd 引起后，判定为非算子缺陷，**保持现状，不建议通过关闭 `-ffp-contract` 的方式修复**。

---

### 7.3 代码逻辑分支错误

#### 根因本质

算子实现中对特定参数组合的分支处理存在逻辑错误，导致在特定输入场景下计算结果错误。这类问题的特征是：
- 不是所有场景都失败，只有特定参数组合触发
- 常见触发条件：mask 参数全置位、负 strides、空输入、特殊 shape 等

#### 案例：StridedSlice AICPU 精度不达标

**问题描述**

StridedSlice 算子（走 AICPU 路径）在特定输入场景下，切片索引计算错误，导致未完成计算便提前返回，出现精度问题。

触发条件：
```
x:          shape(114, 601401), val=-3.4028235e+38
begin:      [104, 549653]
end:        [0, 0]
strides:    [-1, -1]
begin_mask: -1（所有维度忽略 begin）
end_mask:   0
```

该 case 语义为：strides 全负（反向遍历），begin_mask=-1 表示忽略 begin 由系统推导起始位置，end=[0,0] 表示反向终点。期望输出 shape 为 (114, 601401) 的完整反向切片，但实际输出索引错误、数据不完整。

**问题分析**

StridedSlice AICPU 实现中，当 `begin_mask=-1`（全维度忽略 begin）与 `strides` 全为负值组合时，切片起止索引的推导逻辑存在分支错误：

1. 正常情况下，`begin_mask=-1` 表示忽略 begin 参数，由 strides 方向自动推导起始位置——strides 为负时应从**末尾**开始（即 `dim_size - 1`），end=[0,0] 表示反向终止位置为索引 0（含）
2. 但代码中对该组合场景的索引计算走了错误分支，导致计算出的起始索引等于终止索引或非法值，slice 长度为 0 或计算提前终止，返回了未初始化/不完整的数据

修复方式：修正 StridedSlice 算子中 `begin_mask` 全置位 + 负 strides 场景下的索引推导逻辑，确保 strides < 0 时忽略 begin 后的起始位置正确推导为 `dim_size - 1`，end=[0,0] 在反向模式下被正确解释为包含索引 0 的终止边界。

**问题结论**

**问题解决关闭**（2026-03-17）。继承版本引入，编码阶段产生，根因为**代码逻辑实现错误导致分支走错**。

---

### 7.4 标杆变更未同步

#### 根因本质

精度标杆（benchmark）的行为规则发生了变更，但算子实现未同步更新。这类问题的特征是：
- 算子本身实现逻辑没有 bug
- 但与最新标杆的行为不一致
- 常见于空 tensor、零值、边界值等特殊场景的返回值规则

#### 案例：ReduceMean 算子空 tensor 场景精度失败

**问题描述**

ReduceMean 算子在空 tensor 场景下，geir 通路的 EVB 单板执行出现精度失败。空输入时算子返回值与更新后的标杆（benchmark）不一致。

**问题分析**

AICPU ReduceMean 算子之前对标 TF1x 的行为，空 tensor 场景下的返回规则为：
- 整型：返回 0
- `DT_UINT32`/`DT_UINT64`：返回 `std::numeric_limits<T>::max()`（类型最大值）
- 浮点型：返回 NaN
- `DT_COMPLEX64`/`DT_COMPLEX128`：返回 0

现标杆已变更，空 tensor 场景统一规则为：
- **浮点型（DT_FLOAT16/DT_FLOAT/DT_DOUBLE）→ 返回 NaN**
- **其余所有类型（含 DT_UINT32/DT_UINT64）→ 统一返回 0**

代码修改（PR [#2244](https://gitcode.com/cann/ops-math/pull/2244)）：

```cpp
// 修改前：UINT32/UINT64 空tensor返回类型最大值
static const std::vector<DataType> OutputZeroValue = {
    DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8,
    DT_UINT16, DT_COMPLEX64, DT_COMPLEX128};
static const std::vector<DataType> OutputMaxValue = {DT_UINT32, DT_UINT64};
// UINT32/UINT64 走 std::numeric_limits<T>::max()

// 修改后：UINT32/UINT64 空tensor也统一返回0
static const std::vector<DataType> OutputZeroValue = {
    DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8,
    DT_UINT16, DT_UINT32, DT_UINT64, DT_COMPLEX64, DT_COMPLEX128};
// OutputMaxValue 分支整体删除
```

**问题结论**

**问题解决关闭**（2026-04-22）。继承版本引入，编码阶段产生，根因为**代码逻辑实现错误**——标杆已变更但算子未同步更新，导致空 tensor 场景下 `DT_UINT32`/`DT_UINT64` 返回最大值而非期望的 0。

---

### 7.5 框架特性内存管理遗漏

#### 根因本质

引入新框架特性（如 kernel cache）时，实现不完整，导致特定执行路径上的内存管理遗漏。这类问题的特征是：
- 新特性上线后出现
- 只在特定条件下触发（如 cache 命中时）
- 脏数据模式：结果看起来"有值"但值不正确

#### 案例：MulNoNan ascend 后端计算结果与标杆不一致

**问题描述**

MulNoNan 算子 ascend 后端计算结果与标杆不一致，出现精度偏差。

**问题分析**

自定义算子支持 kernel cache 之后，device 侧执行流程中，当命中 cache 缓存时，**未更新 workspace 的地址和 size**。此时 workspace 指向的仍是上一次执行时的内存区域，该区域可能已被释放或被其他算子复用，导致脏数据污染了当前算子的 input 内存，从而产生精度异常。

本质是 kernel cache 特性引入时，cache 命中分支的内存管理遗漏：
- cache **未命中**时：正常分配 workspace，地址和 size 正确更新
- cache **命中**时：跳过了 workspace 的更新逻辑，使用了过期的内存信息

修复方式：在 cache 命中分支中补充 workspace 地址和 size 的更新逻辑，确保命中缓存后仍使用正确的内存区域。

**问题结论**

**问题解决关闭**（2026-04-16）。继承版本引入，编码阶段产生，根因为**代码实现遗漏**——方案设计中已规划 kernel cache 特性，但实现不完整，cache 命中路径遗漏了 workspace 内存信息的同步更新，导致脏数据写入算子输入内存。

---

## 8. 复现脚本编写要点

> 不同算子的参数、属性、调用方式差异很大，无法提供通用模板。以下给出编写思路和真实案例参考。

### 8.1 编写要点

复现脚本的核心目的是：**用最小输入、固定种子、单算子调用，在 TF/PyTorch 上跑出标杆结果，与 NPU 结果对比**。

编写时注意以下几点：

| 要点 | 说明 |
|------|------|
| **固定种子** | `np.random.seed(SEED)` 确保每次生成相同输入 |
| **最小化输入** | 用问题 case 中触发失败的最小 shape 和数据类型，避免无关干扰 |
| **精确还原参数** | 还原问题 case 的所有算子属性（strides、mask、axis 等），缺一不可 |
| **结果打印完整** | 打印 shape、dtype、数值，确保对比维度完整 |
| **NPU 配置** | TF 脚本需包含 NPU 配置（见下方案例），才能在 NPU 上执行 |

### 8.2 真实案例参考：Mean 算子 TF 复现脚本（在 NPU 上执行）

以下脚本以 Mean 算子为例，是一个典型的 AICPU 算子精度复现脚本结构：

```python
import tensorflow as tf
import numpy as np
import npu_bridge

SEED = 42
np.random.seed(SEED)

# NPU 配置（TF 脚本在 NPU 上运行必须包含）
session_config = tf.compat.v1.ConfigProto()
custom_op = session_config.graph_options.rewrite_options.custom_optimizers.add()
custom_op.name = "NpuOptimizer"
custom_op.parameter_map["use_off_line"].b = True
custom_op.parameter_map["min_group_size"].b = 1

with tf.Graph().as_default() as g:
    # 构造输入（精确还原问题 case 的 shape、dtype、数值范围）
    data_ = tf.compat.v1.placeholder(shape=(3, 4), dtype=tf.float32)
    data = np.random.uniform(-1.0, 1.0, size=(3, 4)).astype(np.float32)

    # 调用算子
    mean_out = tf.raw_ops.Mean(input=data_, axis=[0], keep_dims=False)

    with tf.compat.v1.Session(config=session_config, graph=g) as sess:
        result = sess.run(mean_out, feed_dict={data_: data})

    print("NPU result:", result)
    print("Shape:", result.shape)
    print("Dtype:", result.dtype)
```

### 8.3 真实案例参考：Mean 算子 PyTorch 对标脚本（在 CPU 上执行）

用**相同的输入**，在 PyTorch 上跑标杆结果，用于与 TF/NPU 结果对比：

```python
import torch
import numpy as np

# 使用与 TF 脚本完全相同的种子和输入
SEED = 42
np.random.seed(SEED)
input_data = np.random.uniform(-1.0, 1.0, size=(3, 4)).astype(np.float32)
input_tensor = torch.from_numpy(input_data)

# 调用 PyTorch 对应算子（参数与 TF 脚本一致：axis=0, keepdim=False）
result = torch.mean(input_tensor, dim=0, keepdim=False)

print("PyTorch result:", result.numpy())
print("Shape:", result.shape)
print("Dtype:", result.dtype)
```

### 8.4 TF vs PyTorch 对比验证思路

当需要确认"差异是 TF/PyTorch 框架差异还是算子 bug"时：

1. **用相同的输入数据**（相同 seed、相同 shape、相同 dtype）
2. **TF 脚本**：直接调用 `tf.raw_ops.算子名`（不带 NPU 配置，在 CPU 上跑）
3. **PyTorch 脚本**：调用对应的 `torch.算子名`
4. **对比两者的输出**：若 TF 和 PyTorch 结果本身就不同 → 框架差异；若相同但都与 NPU 不同 → NPU 算子有 bug

---

## 9. 诊断命令速查

| 场景 | 命令/方法 |
|------|-----------|
| **反汇编确认 fmadd** | `objdump -d <binary> \| grep fmadd` |
| **关闭 ffp-contract 重编** | `g++ -O2 -ffp-contract=off <source> -o <output>` |
| **查看日志确认实现路径** | 设置日志级别为 info，执行后 grep `RunCpuKernel` 或 `RunTfKernel` |
| **查看 AicpuTaskSpace 参数** | 在代码中搜索 `AicpuTaskSpace.*算子名` |
| **查看 kernel 配置** | `grep 算子名 aicpu_kernel.ini tf_kernel.ini` |

---

## 10. AI 定位决策树

按照以下步骤逐步执行，每一步的判断结果决定下一步走向。

### Step 1：场景识别

```
收到精度问题
│
├── 是实际网络使用场景？
│   └── 是 → 必须定位根因并修复，跳到 Step 4
│
├── 是泛化用例场景？
│   └── 是 → 进入 Step 2
│
└── 无法判断？
    └── 询问用户：这是实际网络使用中遇到的问题，还是测试用例泛化发现的问题？
```

### Step 2：误报排除（仅泛化用例）

```
逐项检查：
├── CANN 版本是否一致？
├── 输入数据是否在 dtype 表示范围内？
├── 标杆脚本的期望值是否正确？（可用 TF/PyTorch 单独验证）
├── 芯片型号是否与标杆环境一致？
└── 数据生成方式（seed、范围）是否一致？

任一项不通过 → 修正后重跑，问题可能消失
全部通过 → 进入 Step 3
```

### Step 3：环境信息采集

```
向用户采集以下信息（未提供则逐条询问）：
□ CANN 版本号
□ 芯片型号
□ 数据类型
□ 输入 shape 和数值范围
□ 标杆类型（单标杆/双标杆）
□ 标杆框架（PyTorch/TensorFlow）
□ 是否走 AICPU
□ 精度差异量级
```

### Step 4：Broadcast 限制排查（有报错时）

```
算子是否报 broadcast 错误？
├── 是 → 检查是否涉及 COMPLEX64/128/DOUBLE/INT16/UINT16/UINT64
│   ├── 是 → 检查合并后维度是否 < 6
│   │   ├── 否 → 这是已知的 broadcast 限制，非 bug
│   │   └── 是 → 进入 Step 5
│   └── 否 → 进入 Step 5
└── 否 → 进入 Step 5
```

### Step 5：数据类型对齐策略（仅泛化用例）

```
检查数据类型：
├── double / fp64 / complex128？
│   └── 是 → 双标杆必败，建议走单标杆（CPU 或 GPU 单跑验证）
│
├── complex64？
│   └── 是 →
│       ├── 方案一：升精度到 complex128 复跑双标杆
│       ├── 方案二：按泛化用例判定规则复检
│       └── 若复检通过 → 判定为精度正常
│
└── 其他数据类型 → 进入 Step 6
```

### Step 6：确认算子实现路径

```
确认实现路径：
│
├── TF 原生实现（RunTfKernel）？
│   └── 是 → 应用通用判定原则（见 6.4）：
│       ├── 确认模型侧是否有 complex64 等实际使用场景
│       ├── 有场景 → 将对应数据类型路由到 AICore 侧实现
│       └── 无场景 → 已知的框架实现差异，非算子缺陷，保持现状
│
├── 自研实现（RunCpuKernel）？
│   └── 是 → 确认标杆框架：
│       ├── 标杆为 PyTorch → 用 TF demo 验证
│       │   ├── TF demo 与 NPU 一致 → TF/PyTorch 框架差异，非算子 bug
│       │   └── TF demo 与 NPU 不一致 → 自研实现有 bug，进入 Step 7
│       └── 标杆为 TensorFlow → 直接进入 Step 7
│
└── 无法确认？
    └── 用日志（info 级别）grep 关键字确认
```

### Step 7：根因模式匹配与修复建议

```
匹配以下 5 类根因模式：

├── 7.1 C++ UB — Eigen 向量化溢出
│   识别特征：
│   ├── x86 通过 ARM 失败
│   ├── 标量通过向量失败
│   └── 数据类型为 complex64
│   修复建议：路由规避（AicpuTaskSpace 第三个参数设为 false）或修 UB 源码
│
├── 7.2 编译优化精度差异（fmadd）
│   识别特征：
│   ├── float32 精度微差
│   ├── O2 编译环境
│   └── ARM 平台
│   验证方法：objdump -d | grep fmadd；-ffp-contract=off 重编
│   修复建议：保持现状，不通过关闭 -ffp-contract 修复（会影响性能）
│
├── 7.3 代码逻辑分支错误
│   识别特征：
│   ├── 特定参数组合触发
│   ├── mask/strides/空输入等边界条件
│   └── 不是所有场景都失败
│   修复建议：修正对应参数组合下的分支逻辑
│
├── 7.4 标杆变更未同步
│   识别特征：
│   ├── 标杆近期有变更
│   ├── 特殊场景（空 tensor、零值等）返回值不对
│   └── 算子本身逻辑无 bug
│   修复建议：同步更新算子行为以匹配新标杆规则
│
└── 7.5 框架特性内存管理遗漏
    识别特征：
    ├── 新特性（kernel cache 等）上线后出现
    ├── cache 命中/复用场景触发
    └── 脏数据模式（结果有值但不正确）
    修复建议：在遗漏的执行分支中补充 workspace/内存信息的同步更新
```

---

## 11. 附录

### 11.1 PR 汇总表

| 算子 | PR 链接 |
|------|---------|
| aclnnExp/aclnnInplaceExp | https://gitcode.com/cann/ops-math/pull/727 |
| ReduceMean | https://gitcode.com/cann/ops-math/pull/2244 |

### 11.2 参考链接汇总

| 文档 | 链接 |
|------|------|
| Broadcast 限制（ops-cv） | https://gitcode.com/cann/ops-cv/blob/master/docs/zh/context/broadcast_relationship.md |
| Broadcast 限制（ops-math） | https://gitcode.com/cann/ops-math/blob/master/docs/zh/context/broadcast_relationship.md |
| Broadcast 限制（ops-nn） | https://gitcode.com/cann/ops-nn/blob/master/docs/zh/context/broadcast_relationship.md |
| Broadcast 限制（ops-transformer） | https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/context/broadcast_relationship.md |

> 精度标准主文档、泛化用例判定规则、complex64 精度对齐参考等文档的关键内容已在第 2 章和第 1.3 节中提炼，如需查阅完整原文请查阅所用 CANN 版本对应的精度标准文档。
