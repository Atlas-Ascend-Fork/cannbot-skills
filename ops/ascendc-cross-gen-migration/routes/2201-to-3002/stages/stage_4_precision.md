# 阶段 4：精度验证（含 Subnormal 测试；CPU golden 与设备侧 pytest 分置）

**前置条件**：`[GATE-3] BUILD=PASS INSTALL=PASS` 已输出。

## LOADED 检查点（MUST 全部完成后才能写测试代码）

| 序号 | MUST READ 文件 | LOADED Token |
|------|---------------|-------------|
| 1 | `../../references/precision-testing/pytorch-binding-build-guide.md` | `[LOADED] pytorch-binding-build-guide` |
| 2 | `../../references/precision-testing/torch_aclnn_helper.h.template` | `[LOADED] torch_aclnn_helper.h.template` |
| 3 | `../../references/precision-testing/OPS_PRECISION_STANDARDS.md` | `[LOADED] OPS_PRECISION_STANDARDS` |
| 4 | `references/m300-port-guide.md` | `[LOADED] m300-port-guide` |

**全部 4 个 LOADED Token 输出后，方可继续。任何一个缺失 → STOP。**

## 执行分置（本路线 MUST）

| 工作 | 执行位置 | 说明 |
|------|---------|------|
| CPU golden 生成 | 本地 / 任意 fp64 环境（CPU） | golden 在 CPU 上以 fp64/契约精度计算，**与 NPU 有无 fp64 硬件无关**——不得以"目标平台 dtype 未实证"为由降低标杆精度 |
| PyTorch 绑定构建 | BUILD_HOST（编译）+ TARGET_HOST（加载验证） | 绑定 .so 在 8.5.1 侧编译，`torch.ops.load_library` 验证在设备侧 |
| pytest 执行 | **TARGET_HOST（310B 设备）** | `source ${TARGET_HOST_CANN_SET_ENV}` 后执行；输出回传 `${OP_DIR}/evidence/` |

## 比对原则：算子与标杆双向互检

本 skill 的精度标杆由阶段 1 根据确定的算子契约准备（CPU 高精度参考实现）。310B 实测结果与标杆的比对是**双向互检**：

- **结果一致** → 迁移与标杆互相印证，双双可信
- **结果差异大** → 不默认算子错、也不默认标杆错：MUST 先按 Step 4.6.3 重新检验标杆（标杆精度对齐 / denormal 域判别），确认标杆无误后，再进入算子侧根因分析（Step 4.6.1 / 4.6.2）

禁止绕过标杆检验直接把差异归因于算子。

**Stage 4 硬约束**：

1. **真实调用**：被测实现 MUST 通过真实 `torch.ops.npu.<op>` 调用；CPU 参考实现仅用于生成 golden，不能替代被测实现。
2. **用例规模**：计划并实际执行的精度用例 MUST ≥30，且不得存在 SKIPPED / NOT RUN。
3. **覆盖范围**：用例 MUST 覆盖全契约 dtype/layout，以及契约涉及的 NaN/Inf、subnormal 和边界特殊值。

**310B 路线补充**：
- dtype 覆盖矩阵按 stage 0/1 实证结果裁剪（T1）——**未实证 dtype 不得臆造排除**：先跑该 dtype 用例实测（这正是 T1 的运行面实证），实测不支持才移除并声明
- subnormal 相关预期见 Part C（本路线不预设 FTZ 裁剪结论，T6）
- 精度问题归类表含"3002 平台问题（errata 候选）"行（Step 4.6.1）——新发现回填 `m300-port-guide.md` §6 空表（T2）

**★ 若阶段 1 扫描发现算子使用 Exp/Ln/Sqrt/Div/Reciprocal/Rsqrt，MUST 设计 subnormal 测试用例（310B 下为实证性质，见 Part C）。**

## Step 4.0：API 精度参考（按需）

具体 API 的精度约束或数据类型支持，查 BUILD_HOST 8.5.1 安装目录头文件/API 文档，或 `$DEVKIT_PATH/docs/zh/api/`（引用时核对版本与架构声明，不以其新声明证明 8.5.1 已支持）。读取后输出：`[LOADED] <相对路径>`。

## Step 4.1：构建 PyTorch 绑定

### 为什么必须构建

CANN OPP 安装的算子包**不会**自动注册到 `torch.ops.npu`。需要额外构建 PyTorch C++ Extension，通过 `EXEC_NPU_CMD` 将 aclnn 接口注册到 PyTorch。

### 唯一标准方式

使用 `torch_aclnn_helper.h` 中的 `EXEC_NPU_CMD` 宏。

**工程形态分支**：torch-extension raw-launch 形态（stage_1「工程形态判定」命中）**无 aclnn 接口**，`EXEC_NPU_CMD` 不适用——按已加载 `pytorch-binding-build-guide.md` 的「raw-launch 形态绑定」节执行（npu 命名空间注册直调 + 无 Tensor 参数 op 追加 CompositeExplicitAutograd），同样满足"经 `torch.ops.npu` 调用"要求。

**禁止**：
- 手动 aclnn C API（`aclnnXxxGetWorkspaceSize` + `aclnnXxx`）
- `import ascend_kernel` 直接加载 .so
- 不使用 `torch_aclnn_helper.h` 自己写绑定

### 构建流程

按照已加载的 `pytorch-binding-build-guide.md` 执行（aclnn 接口名/调度路径确认与 Python 调用规范见 `../../references/precision-testing/aclnn-interface-guide.md`）：

1. 创建 `op_name/pytorch/` 目录；复制 `torch_aclnn_helper.h.template` 重命名为 `torch_aclnn_helper.h`
2. 创建 `.cpp` 绑定文件（`EXEC_NPU_CMD` + `TORCH_LIBRARY_FRAGMENT(npu, m)` + `TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)`）
3. 创建 `CMakeLists.txt`（纯 C++ 编译，`LANGUAGES CXX`，链接 `dl`，**不**链接 `libcust_opapi.so`）
4. 在 BUILD_HOST 编译（`source ${BUILD_HOST_CANN_SET_ENV}`），产物 .so 传 TARGET_HOST 验证：
   ```python
   import torch
   torch.ops.load_library("path/libcustom_ops.so")   # 在 TARGET_HOST 执行
   # 确认 torch.ops.npu.op_name 可调用
   ```

### 关键踩坑点

| 踩坑 | 修复 |
|------|------|
| `NPU arch is not supported!!!` | 使用了 ASC 编译器，改为纯 C++ |
| `aclnnXxx not in libopapi.so` | 运行时找不到 libcust_opapi.so，设置 `LD_LIBRARY_PATH`（TARGET_HOST 侧） |
| `undefined symbol: _ZN...` | 可能是扩展与实际加载它的 PyTorch/LibTorch ABI 不匹配，也可能是依赖库未解析。先在 TARGET_HOST 执行 `${TARGET_HOST_PYTHON_PATH} -c "import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)"`，绑定构建使用 `-D_GLIBCXX_USE_CXX11_ABI=<查询值>`，禁止固定写 1；配置一致后仍失败时，再用 `ldd` 检查缺库并核对 PyTorch/CANN 版本，不把缺库或版本不匹配误判为 ABI 问题 |
| `no member named 'is_npu'` | 改用 `x.device().type() == c10::DeviceType::PrivateUse1` |
| 绑定 .so 在设备机加载失败 | 编译/运行两侧 CANN 版本不匹配 | 核对两端 8.5.1 一致（stage_0 预检项） |

## Step 4.2：生成测试用例

基于阶段 1 的算子源码分析摘要生成。

### 用例设计原则

1. **全 dtype 覆盖**：每种**实证支持**的 dtype 都必须测试；T1 未实证 dtype 以本阶段实测完成实证（实测不支持→移除并声明，计入 T1 回写）
2. **shape 不要过大**：单个用例元素数不超过 200K
3. **用例总数 ≥ 30**：`(len(TEST_SHAPES) + len(BOUNDARY_VALUES)) * len(SUPPORTED_DTYPES) >= 30`
4. **覆盖条件触发路径两侧**：迁移方案中含条件触发的机制（同步路径、dtype 分支、errata 登记项触发条件），用例须覆盖**命中与不命中两侧**
5. **排布全覆盖**：覆盖迁移前算子支持的所有数据排布（input_layout / format 枚举全部取值），逐排布给出精度结论。精度无法通过的排布**仍须保留为正式用例并如实报告失败**，禁止静默移除

**310B 路线用例差异**：

1. **dtype 覆盖矩阵按实证状态动态构成**（上述原则 1）——初始轮次允许把 T1 待实证 dtype 纳入"实证用例"（预期即"记录支持与否"），实证完成后矩阵固化
2. **errata 登记项触发路径两侧覆盖**（细化通用第 4 条）：阶段 1 Step 1.3.2 登记的高危特征（DataCopyPad/CAST_RINT/标量读写/GatherMask/裸 Mmad/移位 mask），用例须覆盖触发与不触发两侧
3. **fp32 matmul 类**：精度路线在 cube dtype 实证（T1）后按门禁语义选定并在报告声明；未选定前该类用例按"记录实测误差分布"执行，不得据此直接输出 PASS/FAIL 结论之外的主观判断

### 用例组成

**Part A：常规 Shape 测试**

| 维度 | 推荐 shape |
|------|-----------|
| 1D | (128,), (1024,), (4096,), (8192,) |
| 2D | (32, 512), (64, 768), (128, 1024) |
| 3D | (8, 16, 64), (4, 128, 256) |

**Part B：边界值测试**

| 算子类型 | 推荐边界值 |
|----------|-----------|
| 有域限制 | 域边界 + 临近值 + 典型值 + 大值 |
| 无域限制 | 0.0, 1.0, -1.0, 100.0, -100.0 |
| 量化类 | 0.0, 正负1.0, 正负最大值, 正负最小非零值 |

**Part C：★ Subnormal 场景测试（条件性 MUST）**

**触发条件**：阶段 1 扫描发现算子使用 Exp/Ln/Sqrt/Rsqrt/Div/Reciprocal **且**输入可能包含 subnormal。否则跳过本 Part。

| 测试维度 | 推荐输入值 | 说明 |
|---------|----------|------|
| FP32 最小正常数 | `np.float32(np.finfo(np.float32).tiny)` | 正常与 subnormal 的边界 |
| FP32 subnormal 正数 | `np.float32(np.finfo(np.float32).tiny / 2)` | 典型 subnormal 值 |
| FP32 subnormal 极小值 | `np.float32(np.finfo(np.float32).tiny * 1e-3)` | 极小 subnormal（≈1.17e-41；勿用 tiny/1e10，会下溢为 0） |
| FP16 最小正常数 | `np.float16(np.finfo(np.float16).tiny)` | FP16 边界 |
| FP16 subnormal 正数 | `np.float16(np.finfo(np.float16).tiny / 2)` | FP16 subnormal |
| 混合输入 | 正常值 + subnormal 值混合 | 验证部分元素 subnormal 的处理 |
| 全 subnormal | 全部元素为 subnormal | 验证纯 subnormal 输入 |

**Subnormal 测试注意事项（310B 语义）**：
- CPU 参考实现（如 `torch.log` / `torch.exp`）支持 subnormal，输出非零
- **310B 是否裁剪 subnormal 未实证（T6）**——本路线不预设 FTZ 裁剪结论：subnormal 用例的预期是「**记录实测行为**」（输出为 0 还是近似 CPU），结果如实入报告
- 实测结论 MUST 回写 `references/m300-port-guide.md` §7 T6（知识闭环）
- 若实测确认裁剪 → 后续按 eps 规避思路适配

## Step 4.3：生成测试脚本

**MUST** 使用 `../../references/precision-testing/test_op_precision_aclnn_template.py.template` 模板（复制后去除 `.template` 后缀再填充）。

**前置要求**：编写完整测试脚本前，MUST 先按 `../../references/precision-testing/precision-test-pre-validation-guide.md` 做小规模逐元素数值前置验证（确认 NPU 与 CPU 参考语义一致）。

### 核心规范

1. **NPU 调用方式**：`torch.ops.npu.op_name(...)`（禁止 PyTorch 原生同名接口）
2. **数据生成**：CPU 生成 → `.to(device)` 搬到 NPU（golden 用 CPU 副本）
3. **进度输出**：`print(msg, flush=True)`，每 case 显示当前/总数
4. **NaN 检查**：常规有限值用例在调用前检查输入不含 NaN；契约允许 NaN 并规定传播行为的算子，其 NaN/Inf 特殊值用例按契约单独调用并断言传播行为，不统一排除
5. **量化输出**：round 后 clamp 再转整型，用 MaxAbsErr 而非 MERE/MARE

## Step 4.4：执行精度测试（TARGET_HOST）

```bash
source ${TARGET_HOST_CANN_SET_ENV}
export ASCEND_RT_VISIBLE_DEVICES=${NPU_VISIBLE_DEVICE}
${TARGET_HOST_PYTHON_PATH} -m pytest test_op_name_precision.py -v --tb=short
```

执行输出（含逐 case 结果与汇总）记录远程绝对路径并回传 `${OP_DIR}/evidence/`。

## Step 4.5：精度标准

**判定标准**（混合容差 + 双门限，真源 `ops-precision-standard`）：逐元素 `|actual - golden| ≤ atol + rtol × |golden|` **且** `matched_ratio ≥ 0.99` **且** `max_abs_error ≤ max_abs_error_limit`。各 dtype 阈值表见 `../../references/precision-testing/OPS_PRECISION_STANDARDS.md`。

| 输出类型 | 判定标准 |
|---------|---------|
| 整型输出（INT4/8/16） | 0 误差精确匹配（matched_ratio = 1.0） |
| 浮点输出 | 混合容差 + 双门限：matched_ratio ≥ 0.99 且 max_abs_error ≤ max_abs_error_limit |

MERE/MARE 仅作**分析指标**输出，不作为通过判定依据。

## Step 4.6：精度问题排查

当精度测试失败时，按五阶段流程在本 skill 内排查。

### ★ Step 4.6.0：失败处理前置约束

1. **禁止规避失败**：不得通过修改 threshold、跳过 case、修改输入数据范围、缩减 dtype 列表等方式让失败用例"通过"（T1 实证不支持的 dtype 移除属"实证裁剪"，必须在报告声明实证依据，不得与规避混同）
2. **禁止跳过分析**：任何 FAIL / NaN / Inf 都 MUST 进入下方根因分析流程，禁止直接标注"已知限制"后跳过
3. **N_FAIL > 0 时禁止输出 GATE-4 PASS**：进入根因分析；未获用户接受的失败输出 `[GATE-4] PRECISION=N/M_PASS BLOCKED`（M < N）——已获用户接受的非缺陷豁免按第 4 条输出 CONDITIONAL，不适用本条
4. **★ 已归类的非缺陷小差异：用户接受决策通道**：根因分析完成且差异归类为**非缺陷类**（差异不大、非极端错误/公式错误引起，如 dtype 表示粒度、denormal 域相对误差度量放大、标杆精度不匹配）时，MUST 向用户呈现证据（超标元素数/占比/abs 误差范围/归类依据）并**询问用户是否接受**：
   - 用户**接受** → `[GATE-4] PRECISION=N/M_PASS CONDITIONAL (USER_ACCEPTED: <归类>, <涉及用例数>)`，豁免明细 MUST 在精度报告中如实呈现
   - 用户**不接受** → 继续按归类处置（修复/升级/停止并报告）
   - **禁止**将极端错误（NaN/Inf 根因未定、公式错误、正常值域真实精度缺陷）纳入此通道

### ★ Step 4.6.1：NaN/Inf 强制根因分析

**任何 precision / functional test 出现 NaN 或 Inf 输出时，MUST 执行以下根因分析。根因确定且归类完成前，禁止输出 GATE-4 PASS。**

**MUST 检查以下根因路径**：

| 序号 | 检查项 | 检查方法 |
|------|--------|--------|
| 1 | Division by zero | 追踪所有 Div/Reciprocal 操作，检查分母是否可能为 0 |
| 2 | Overflow | 中间结果是否超出 dtype 最大值（FP16 max=65504, FP32 max=3.4e38） |
| 3 | Underflow | 中间结果是否低于 dtype 最小可表示值（含 subnormal） |
| 4 | Sqrt/Rsqrt/Div/Reciprocal 输入 | Sqrt 输入负数、Div 分母 0 |
| 5 | dtype conversion | Cast 路径丢失精度或产生 0（如 FP32→FP16 小值下溢） |
| 6 | intermediate values | 追踪计算链，定位首次出现 NaN/Inf 的位置 |
| 7 | eps / epsilon / 常量 | eps/常量在所有支持 dtype 下是否可表示/下溢为 0、是否导致除零 |
| 8 | reference implementation | CPU 参考实现本身是否有 bug |
| 9 | 搬运路径 | 输出全零/旧值时优先排查搬运类 API 是否实际执行（拷贝类 API 静默失败是跨平台常见形态——须输出数据对拍，不看调用成功） |

**MUST 判断问题归类**：

| 归类 | 说明 | 对 GATE-4 的影响 |
|------|------|-----------------|
| **3002 平台问题（errata 候选）** | 310B 特有行为差异（如搬运静默失败、cast 异常、同步可见性）——**登记 `m300-port-guide.md` §6 空表（T2）** | 按规避方案修复后重新测试；登记留痕 |
| 原始算子问题 | A2/A3 上同样存在（非迁移引入） | 需说明并评估是否修复 |
| dtype 表示范围问题 | 常量/eps 在目标 dtype 下不可表示（下溢为 0） | 修改常量值或增加 dtype 守卫 |
| 测试设计问题 | 输入数据不合理（超 dtype 范围） | 修正测试设计后重新测试 |
| reference 问题 | CPU 参考实现本身有 bug | 修正 reference 后重新测试 |
| 其他 | 以上均不适用 | 详细说明 |

**禁止直接用"已知限制"跳过分析。** 即使最终结论是"不修复"，也 MUST 在报告中记录：根因、归类、是否 310B 特有、为什么不修复、对迁移验收的影响。

### ★ Step 4.6.2：FP16 精度失败强制调试流程

**当 FP16 FAIL 且 FP32 PASS 时，MUST 执行以下调试流程，禁止直接标注"FP16 已知限制"后结束。**

**Phase 1: 误差分析**——先看数据分布：

| 失败现象 | 最可能原因 | 下一步 |
|----------|-----------|--------|
| FP16 失败，FP32 通过 | 目标架构路径未升精度到 FP32 | Phase 2 查 Cast 路径 |
| 输出全零 | CopyOut 未执行 / GM 偏移错 / **搬运静默失败（errata 候选）** | Step 4.6.1 第 9 项 + Phase 2 查 CopyOut |
| 输出含 NaN/Inf | 除零 / 溢出 | **★ Step 4.6.1 强制根因分析** |
| 全部偏差，CosSim约1 | 系统性精度损失 | Phase 2 查升精度 |
| 周期性/条纹状错误 | tile 边界 / 搬运偏移 | Phase 3 实验 |
| 仅尾部元素错 | 尾 tile 长度 / 对齐 | Phase 2 查尾 tile |
| **subnormal 输入输出全零** | 可能是 subnormal 裁剪（T6 待实证），也可能是搬运丢失 | Phase 2 先查搬运路径，再按 subnormal 实证流程定位并回写 T6 |
| **仅极小值输入失败** | eps/常量下溢或 subnormal 行为 | Phase 2 查 dtype 可表示性 + T6 |
| **matched_ratio 未达标但超标元素极少、MARE（分析指标）远超 rtol** | denormal/near-zero 域相对误差放大或标杆精度不匹配 | **Step 4.6.3 判别流程** |
| **卡死/超时（aicore timeout），特定 shape/dtype 组合触发** | 同步路径问题（同步点集合粒度错配 / 三合一核分支行为 T7） | 查 Step 1.5 同步盘点，按处置决策禁用不可行路径复测 |

> **注意**：死锁/卡死类问题插桩输出**无法到达**——卡在同步点前的核不会执行插桩语句。此类问题不得依赖插桩定位，直接用"触发条件分析 + 禁用不可行路径复测"验证。

**★ FP16 FAIL + FP32 PASS 时，Phase 2 MUST 检查**：

| 检查项 | 检查方法 |
|--------|---------|
| Cast 路径 | FP16 路径是否升精度到 FP32；cast RoundMode 语义 |
| Accumulation dtype | 累加/乘法中间结果在 FP16 还是 FP32 |
| Intermediate precision | 追踪计算链每一步中间精度 |
| API precision behavior | Sqrt/Div 在 FP16 下的精度行为 |
| Reference precision | CPU 参考实现在 FP32 还是 FP16 计算 |
| Near-zero MARE | 近零值 MARE 放大——按 Step 4.6.3 判别流程处理 |

**Phase 2 完成后 MUST 给出**：① 根因 ② 是否 310B 特有 ③ 是否修复及理由 ④ 对迁移验收的影响。

**如果不修复，MUST 在精度报告中记录上述 4 项，但不允许将 GATE-4 标记为 PASS——除非 N_FAIL == 0。**

**Phase 2: 代码审查**——按阶段 1 扫描命中项与 m300-port-guide §3/§6 排查
**Phase 3: 实验隔离**——控制变量缩小范围（block_dim=1 多核隔离 / 固定规律输入 / 缩小 shape）
**Phase 4: 插桩定位**——`AscendC::printf` / `DumpTensor`（卡死类不适用，见上注）
**Phase 5: 修复验证**——修复后重新编译安装测试

最多 3 轮调试循环。3 轮后仍失败则停止并向用户报告。

### ★ Step 4.6.3：MARE 爆炸判别流程（matched_ratio 未达标但超标元素占比极低时 MUST 执行）

**适用信号**：matched_ratio 略低于 0.99、CosSim≈1，但超标元素占比极低（典型 0.001%~0.01%），且 MARE（分析指标）远超 rtol 数十倍。此类"爆炸"绝大多数是**度量在特定数值域的放大**而非真实计算错误，禁止未走本流程就下"精度缺陷"结论，也禁止走完本流程后直接放宽阈值。

**判别三步（顺序执行）**：

**第 1 步：标杆精度对齐检查（最优先——排除"假爆炸"）**
将 golden 的输入按算子声明的 dtype 先量化再计算（中间转换点匹配算子声明行为），重算 MERE/MARE：
- 重算后全部通过 → 根因是**标杆精度高于算子契约**。归类：测试设计问题；处置：修正标杆后重测，GATE-4 以修正后结果计

**第 2 步：denormal 域分桶统计（识别"度量放大"）**
按 `|golden|` 分桶统计相对误差分布（典型桶：[0,1e-3)/[1e-3,1e-2)/[1e-2,1e-1)/[0.1,1)/[1,+∞)）：
- 超标元素**全部**落在 denormal 域且绝对误差 ≤ 数个 ulp → 根因是**相对误差度量在 denormal 域无判别力**。归类：dtype 表示粒度；处置：不修复（提升中间精度=改变算子数值行为，超出迁移范围）；按 Step 4.6.0 第 4 条询问用户是否接受（接受→CONDITIONAL；不接受→按 N_FAIL 实际值输出 BLOCKED）
- 超标元素分布在正常值域 → **真实精度缺陷**，进入 Phase 2 代码审查

**第 3 步：对照实验（可选加固）**
同输入跑原版（未迁移）二进制：逐位一致 → "非迁移引入"结论升级为实证；不同 → 迁移引入，回到 Phase 2 定位差异。

**禁止事项**：
- 禁止跳过第 1 步直接把 MARE 超标当作 NPU 缺陷
- 禁止对 denormal 域元素静默剔除后宣称全过——分桶统计与豁免判定 MUST 在报告中如实呈现
- 禁止以此流程为名放宽阈值或删除失败用例

## Step 4.7：生成精度报告

MUST 生成并在对话中展示（格式用 `../../references/precision-testing/precision_report_template.md`；批量执行+报告自动生成可用 `run_precision_report_aclnn_template.py.template`）：

1. 总览表（总用例/通过/失败/通过率）
2. 常规 Shape 测试结果
3. 边界值测试结果
4. **★ Subnormal 场景测试结果**（如适用，含 310B 实际行为记录与 T6 回写结论）
5. 按 dtype 汇总统计（含 dtype 实证状态：实证支持/实证不支持/T1 待实证→实证结果）
6. 关键发现（3 条以上结论）
7. **★ errata 候选登记清单**（实测发现并回填 m300-port-guide §6 的条目）

报告 `<op>_precision_report.md` + `.json` 落盘（与测试脚本同目录），副本回传 `${OP_DIR}/evidence/`。

## Gate 输出条件

- [ ] PyTorch 绑定已构建并通过验证（TARGET_HOST 上 `torch.ops.npu.<op>` 可调用）；全部精度用例均通过真实 `torch.ops.npu.<op>` 调用被测实现
- [ ] 计划并实际执行的用例数 >= 30（无 SKIPPED / NOT RUN）
- [ ] 全部实证支持 dtype 已测试（未实证 dtype 已按实证程序处置并声明）
- [ ] 全契约 layout 与契约涉及的特殊值（NaN/Inf、subnormal、边界值）均已覆盖
- [ ] **★ Subnormal 场景用例已测试**（当算子使用 Exp/Ln/Sqrt/Div/Reciprocal/Rsqrt 时）
- [ ] **★ FP16 subnormal 用例已测试**（`np.float16(np.finfo(np.float16).tiny / 2)`，当算子使用上述 API 时）
- [ ] **★ 无 NaN/Inf 输出，或已按 Step 4.6.1 完成根因分析并归类**
- [ ] **★ 无 FP16 FAIL，或已按 Step 4.6.2 完成调试并给出根因和归类**
- [ ] **★ N_PASS == N_TESTS（N_FAIL == 0）**——全部用例通过，或存在已归类的非缺陷小差异且已按 Step 4.6.0 第 4 条获得用户接受（CONDITIONAL，豁免明细入报告）
- [ ] 精度报告已生成并在对话中展示，副本回传 `${OP_DIR}/evidence/`
- [ ] **★ 未通过修改 threshold / 跳过 case / 修改输入数据等方式规避失败**

310B 路线追加检查项：

- [ ] dtype 覆盖矩阵的实证状态已声明（T1 回写：支持/不支持逐项落盘）
- [ ] errata 登记项触发两侧已覆盖；新发现已回填 `m300-port-guide.md` §6（T2）
- [ ] subnormal 实测行为已记录并回写 T6（使用 Exp/Ln/Sqrt/Div/Reciprocal/Rsqrt 的算子）
- [ ] fp32 matmul 类算子的路线决策与精度档声明已写入报告（如适用）

**全部通过（N_FAIL == 0）→ 输出 `[GATE-4] PRECISION=N/N_PASS` → 进入阶段 5**

**存在失败（N_FAIL > 0）→ 进入根因分析流程 → 未获用户接受：输出 `[GATE-4] PRECISION=N/M_PASS BLOCKED`（M < N），修复后重新测试、重新评估 GATE-4；已按 Step 4.6.0 第 4 条获得用户接受：输出 `[GATE-4] PRECISION=N/M_PASS CONDITIONAL`（豁免明细入报告）→ 进入阶段 5**

**禁止行为**：
- 禁止在 N_FAIL > 0 时输出 GATE-4 PASS
- 禁止通过跳过失败 case 让 N_FAIL 变为 0
- 禁止通过放宽 threshold 让失败 case 变为通过
- 禁止通过修改输入数据范围避免触发失败
- 禁止将 NaN/Inf 直接标注为"已知限制"而不执行 Step 4.6.1 根因分析
