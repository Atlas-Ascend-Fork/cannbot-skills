# 常量折叠（Constant Folding）

## 1 模块介绍

### 1.1 功能概述

常量折叠是 GE 图编译器中一项核心的**编译期优化**能力。其核心思想是：在图编译阶段，识别出所有输入均为常量（Const）的算子节点，在主机侧（Host CPU）提前完成计算，将计算结果写回为新的常量节点，从而消除运行时在设备侧不必要的计算开销。

常量折叠分为**两级计算引擎**：
1. **AICPU 算子内核**（优先级高）：通过 `OpKernelRegistry` 查找算子的 Host CPU 实现，覆盖最广泛的算子类型
2. **GE 内置 Host Kernel**（兜底）：若 AICPU 引擎不支持该算子，回退到 GE 内置的 Host Kernel（约 40 种常见算子）

### 1.2 解决的问题

在深度学习计算图中，大量节点的输入在编译期即可确定（如模型权重、超参数、Shape 相关操作），这些节点如果留到运行时在设备上执行，会带来两方面问题：

- **不必要的计算开销**：Shape、Rank、Size 等纯元信息操作完全可以在编译期完成
- **阻碍后续优化**：未折叠的常量节点阻挡了死代码消除（DCE）、公共子表达式消除（CSE）等优化的开展

常量折叠将这些编译期可确定的计算提前到 Host 侧完成，生成新的 Const 节点替换原算子节点。

### 1.3 常量折叠的 Pass 体系

GE 常量折叠由多个 Pass 协作完成，它们都位于 `air/compiler/graph/passes/standard_optimize/constant_folding/`，继承关系如下：

```
BaseNodePass
  └── FoldingPass              (核心折叠动作：创建Const节点、删除原节点、重连数据边)
        ├── PotentialFoldingPass   (引入"潜在常量"概念和计算调度)
        │     ├── ConstantFoldingPass     (标准常量折叠，主入口Pass)
        │     ├── DimensionComputePass    (维度计算折叠)
        │     └── ReplaceWithEmptyConstPass (空张量替换)
        └── PotentialConstTakenEffectPass (潜在常量延迟生效)
  └── DimensionAdjustPass       (维度调整折叠，直接继承BaseNodePass)
```

其中 `ConstantFoldingPass` 是主入口 Pass，执行**两级回退**计算策略：
1. 先尝试 `ComputeWithHostCpuKernel`（AICPU 引擎，通过 `OpKernelRegistry` 查找）
2. 若失败，回退 `ComputeWithBuiltInKernel`（GE 内置 Kernel，通过 `KernelFactory` 查找）

> 代码位置：`air/compiler/graph/passes/standard_optimize/constant_folding/constant_folding_pass.cc:84-95`

---

### 1.4 整体框图与 V1/V2 流程

#### 1.4.1 整体计算流程

```
┌──────────────────────────────────────────────────────────────────────┐
│                      GE 图编译流程                                    │
│                                                                      │
│  ConstantFoldingPass::ComputePotentialWeight                         │
│           │                                                          │
│           │ 验证所有输入是否为 Const 节点                               │
│           │                                                          │
│     ┌─────┴──────────┐                                               │
│     │ 两级回退策略     │                                               │
│     └──┬──────────┬──┘                                               │
│   优先级1│          │优先级2                                           │
│        ▼          ▼                                                  │
│  ComputeWith    ComputeWith                                          │
│  HostCpuKernel  BuiltInKernel                                        │
│  (AICPU引擎)    (GE内置Kernel)                                        │
└────────┼──────────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  OpKernelRegistry::CreateHostCpuOp(op_type)                          │
│         │                                                            │
│         │ 查找 create_fns_[op_type]                                   │
│         │ (由 HostCpuEngine::Initialize 阶段注册)                      │
│         │                                                            │
│    ┌────┴─────────────────────────────────────┐                      │
│    │ V2路径 (优先)          V1路径 (兜底)        │                      │
│    │ HostCpuKernelWrapperOpV2  HostCpuKernel-  │                      │
│    │ .Compute()               WrapperOp       │                      │
│    │ → CpuConstantFolding     .Compute()       │                      │
│    │   ComputeNew()           → g_folding_     │                      │
│    │ → LookupV2Binding()       compute_func_   │                      │
│    │   命中V2?                  → CpuConstant-  │                      │
│    │   ├Yes: run_cpu_kernel    FoldingCompute  │                      │
│    │   └No: RunCpuKernel(V1)   New() → V1/V2  │                      │
│    │       (aicpu内部)          选择逻辑        │                      │
│    └──────────────────────────────────────────┘                      │
│                                                                      │
│    ops仓独立算子 (REGISTER_HOST_CPU_OP_BUILDER)                       │
│    如 GatherV2HostCpuOp::Compute() 直接执行                           │
└──────────────────────────────────────────────────────────────────────┘
```

#### 1.4.2 V1 流程（旧路径）

V1 是常量折叠的原始路径，涉及**cann仓**和**ops仓**两个仓库协作。

**涉及二进制：**

| 二进制 | 编译位置 | 运行时路径 |
|--------|----------|------------|
| `libconstant_folding_ops.so` | `asl/ops/cann/ops/built-in/aicpu/folding/CMakeLists.txt` | `opp/built-in/op_impl/host_cpu/` |
| `libops_host_cpu.so` | `asl/ops/ops/built-in/host_cpu/` | `opp/built-in/op_impl/host_cpu/` |

**V1 的算子注册方式：**

- **cann 仓**使用 `REGISTER_CPU_KERNEL` 宏注册算子到 `aicpu::CpuKernelRegister` 单例（GE 不感知）
- **ops 仓**使用 `REGISTER_HOST_CPU_OP_BUILDER` 宏注册算子到 `ge::OpKernelRegistry`（GE 直接感知）

```cpp
// cann仓: asl/ops/cann/ops/built-in/aicpu/impl/kernels/normalized/gatherv2.cc
REGISTER_CPU_KERNEL("GatherV2", GatherV2CpuKernel);

// ops仓: asl/ops/ops/built-in/host_cpu/gather_v2.cpp
REGISTER_HOST_CPU_OP_BUILDER("GatherV2", ge::GatherV2HostCpuOp);
```

**V1 桥接层（`libops_host_cpu.so` 内部）：**

`host_cpu_kernel_wrapper.cpp`（asl/ops/ops仓）在 `Initialize` 函数中：
1. 通过 `ASCEND_HOME_PATH` 定位 `libaicpu_const_folding.so`（若不存在则找旧路径）
2. `dlopen` 该 so，获取 `InitCpuConstantFoldingNew` 和 `CpuConstantFoldingComputeNew` 函数指针
3. 调用 `init_func` 传入 `HostCpuKernelWrapperOp::Create` 工厂函数
4. 该函数内部遍历 `CpuKernelRegister` 所有已注册的 V1 算子，为每个 op_type 注册 `HostCpuKernelWrapperOp` 到 `OpKernelRegistry`

> 代码位置：`asl/ops/ops/built-in/host_cpu/host_cpu_kernel_wrapper.cpp:60-136`

**V1 计算流程：**

```
HostCpuEngine::Run
  → OpKernelRegistry::CreateHostCpuOp(op_type)
  → 返回 HostCpuKernelWrapperOp 实例（ops仓桥接层）
  → HostCpuKernelWrapperOp::Compute()
      → g_folding_compute_func_(op, inputs, outputs)  // 即 CpuConstantFoldingComputeNew
      → BuildNodeDef()  // 将 GE Tensor 转换为 aicpu NodeDef
      → CpuKernelContext ctx(HOST); ctx.Init(&node_def)
      → CpuKernelRegister::Instance().RunCpuKernel(ctx)  // 调用 cann 仓算子 compute()
```

#### 1.4.3 V2 流程（新路径）

V2 是常量折叠的演进路径，**整体实现下沉到 air 仓**，不依赖 ops 仓的桥接层。

**涉及二进制：**

| 二进制 | 编译位置 | 运行时路径 |
|--------|----------|------------|
| `libaicpu_const_folding.so` | `air/compiler/engines/cpu_engine/cpu_engine/aicpu_const_folding/` | `$ASCEND_HOME_PATH/compiler/lib64/` |
| `libopconstant_folding_*.so` | 各算子包（cann/cv/math等）编译 | `opp/built-in/op_impl/host_cpu/` |

**V2 核心改进：**

1. **外部算子包 V2 C ABI**：各算子包（`libopconstant_folding_*.so`）导出三个符号：
   - `GetAllRegisteredOpTypesV2()` — 返回所有已注册的 op_type 列表
   - `IsRegisteredV2(op_type)` — 检查指定 op_type 是否已注册
   - `RunCpuKernelV2(CpuKernelContext&)` — 直接执行算子（不需要 `CpuKernelRegister` 中转）

2. **op_type 级别索引**：初始化时为每个外部 so 构建 `op_type → V2ModuleBinding` 反向索引，计算时直接命中对应 so

3. **桥接层也在 air 仓**：`HostCpuKernelWrapperOpV2`（`air/compiler/engines/cpu_engine/cpu_engine/aicpu_const_folding/host_cpu_kernel_wrapper.cpp`）

> 代码位置：`air/compiler/engines/cpu_engine/cpu_engine/aicpu_const_folding/folding.cc`

**V2 初始化流程（`InitCpuConstantFoldingNew`）：**

```
InitCpuConstantFoldingNew(create_fn)
  ├── 1. LoadConstantFoldingSo(base_path)
  │     遍历 opp/built-in/op_impl/host_cpu/ 目录
  │     找到所有 libopconstant_folding_*.so（排除 libconstant_folding_ops.so）
  │     对每个 so:
  │       dlopen → TryBindV2Symbols()
  │       获取 GetAllRegisteredOpTypesV2 / IsRegisteredV2 / RunCpuKernelV2
  │       存入 g_v2_bindings 向量
  │
  ├── 2. V1 注册（本地 CpuKernelRegister）
  │     ops = CpuKernelRegister::Instance().GetAllRegisteredOpTypes()
  │     RegisterHostCpuOp(ops, create_fn)  // 每个 op_type 注册到 OpKernelRegistry
  │
  └── 3. V2 注册（外部 so）+ 构建反向索引
        for each binding in g_v2_bindings:
          ops_v2 = binding.get_all_op_types()
          for each op_type:
            g_v2_op_index[op_type] = &binding  // 先到先得，不覆盖
          RegisterHostCpuOp(ops_v2, create_fn)  // 注册到 OpKernelRegistry
```

**V2 计算流程（`CpuConstantFoldingComputeNew`）：**

```
CpuConstantFoldingComputeNew(op, inputs, outputs)
  ├── LookupV2Binding(op_type_str)
  │     查 g_v2_op_index 索引
  │     命中 → 获取对应 V2ModuleBinding（含 run_cpu_kernel 函数指针）
  │     未命中 → 检查 V1 CpuKernelRegister 是否有该算子
  │
  ├── BuildNodeDef(op, op_type, inputs, outputs, node_def)
  │     将 GE Operator/Tensor 转换为 aicpu protobuf 格式
  │
  ├── CpuKernelContext ctx(HOST); ctx.Init(&node_def)
  │
  └── if (hit_binding != nullptr):
        hit_binding->run_cpu_kernel(ctx)     // V2: 直接调用外部 so 的 RunCpuKernelV2
      else:
        CpuKernelRegister::Instance().RunCpuKernel(ctx)  // V1: 走 aicpu 内部注册表
```

#### 1.4.4 HostCpuEngine 的加载与注册决策

`HostCpuEngine::Initialize`（`air/base/host_cpu_engine/host_cpu_engine.cc:98-137`）控制所有 so 的加载顺序和注册策略：

```
HostCpuEngine::Initialize(path_base)
  │
  ├── 1. dlopen libconstant_folding_ops.so（不调用 Initialize）
  │     目的：触发 cann 仓 REGISTER_CPU_KERNEL 的静态注册到 CpuKernelRegister
  │     不调用 Initialize 是为了避免过早绑定桥接层
  │
  ├── 2. dlopen libops_host_cpu.so（不调用 Initialize）
  │     目的：触发 ops 仓 REGISTER_HOST_CPU_OP_BUILDER 的静态注册到 OpKernelRegistry
  │     此时 ops 仓的算子（如 GatherV2HostCpuOp）已注册
  │     注释原文："必须先 dlopen 让其 file-scope 静态注册先写入 op_type 路由，
  │               但此时不调用其 Initialize，给后续的 libaicpu_const_folding.so
  │               Initialize 留出'后写覆盖'的机会"
  │
  ├── 3. dlopen + Initialize libaicpu_const_folding.so
  │     调用其 Initialize → InitCpuConstantFoldingNew(HostCpuKernelWrapperOpV2::Create)
  │     该函数内部：
  │       a) 加载所有外部 libopconstant_folding_*.so 并绑定 V2 符号
  │       b) 为每个 V1/V2 op_type 注册 HostCpuKernelWrapperOpV2 工厂到 OpKernelRegistry
  │       c) 由于步骤2中 ops 仓算子已注册，V2 注册通过 last-write-wins 覆盖同名 op_type
  │
  └── 4. 回退逻辑
        if (aicpu_init_ok == false && ops_host_cpu_handle != nullptr):
          InvokeLibInitialize(ops_host_cpu_handle)  // V1 兜底：调用 ops 仓的 Initialize
        这确保即使 V2 路径不可用，V1 桥接层仍然能工作
```

**关键设计：last-write-wins**

V2 路径成功时，同一个 op_type（如 "GatherV2"）在 `OpKernelRegistry` 中会有两次注册：
1. 步骤2中 ops 仓注册了 `GatherV2 → GatherV2HostCpuOp`
2. 步骤3中 V2 路径注册了 `GatherV2 → HostCpuKernelWrapperOpV2`

由于 `OpKernelRegistry::RegisterHostCpuOp` 使用 `map[key] = value` 赋值（后写覆盖），最终生效的是 V2 的工厂。运行时 `CreateHostCpuOp("GatherV2")` 返回 `HostCpuKernelWrapperOpV2`，由 V2 的 `LookupV2Binding` 决定走 V2 外部 so 还是 V1 内部 `CpuKernelRegister`。

> 代码位置：`air/graph_metadef/register/op_kernel_registry.cpp:21-23`

### 1.5 关键二进制总览

| 二进制 | 来源仓 | 编译产物路径 | 注册方式 | 角色 |
|--------|--------|-------------|----------|------|
| `libaicpu_const_folding.so` | air | `compiler/lib64/` | V2桥接层自身用 `REGISTER_HOST_CPU_OP_BUILDER` | V2 主 so，含 `InitCpuConstantFoldingNew`/`CpuConstantFoldingComputeNew` |
| `libconstant_folding_ops.so` | cann (asl/ops/cann) | `opp/built-in/op_impl/host_cpu/` | 内部算子用 `REGISTER_CPU_KERNEL` | V1 主 so，静态链接 `cpu_kernels_static` |
| `libopconstant_folding_*.so` | 各算子包 | `opp/built-in/op_impl/host_cpu/` | 导出 V2 C ABI 符号 | V2 外部算子包（cv/math 等） |
| `libops_host_cpu.so` | ops (asl/ops/ops) | `opp/built-in/op_impl/host_cpu/` | `REGISTER_HOST_CPU_OP_BUILDER` | V1 桥接层 + ops 仓独立算子 |

### 1.6 编译流程集成

常量折叠在 GE 图编译的多个阶段被调用：

| 编译阶段 | 执行的 Pass | 说明 |
|----------|-------------|------|
| GraphPrepare | ReplaceWithEmptyConstPass、DimensionComputePass（标记模式）、ConstantFoldingPass | 先完成维度推断，再执行标准折叠 |
| OptimizeStage1 | ReplaceWithEmptyConstPass、DimensionComputePass、ConstantFoldingPass、DimensionAdjustPass | 常量折叠主战场 |
| OptimizeStage2 | ConstantFoldingPass、DimensionAdjustPass | 合并子图后再折叠 |
| BeforeAutofuse | ConstantFoldingPass | 确保融合 Pass 面对最优化的图结构 |

### 1.7 配置参数

| 参数键 | 参数值 | 说明 |
|--------|--------|------|
| `ge.oo.constantFolding` | `"true"` / `"false"` | 控制常量折叠优化开关 |
| `ge.oo.level` | `"O1"` / `"O2"` / `"O3"` | 优化等级，O1 及以上默认启用 |

用户可通过 `atc` 命令或 `aclgrphBuildModel` API 配置，也可通过节点属性 `_do_not_constant_folding` 跳过特定节点的折叠。

---

## 2 问题一：常量折叠初始化阶段 SIGSEGV（creatorMapV2_ 多单例错配）

### 2.1 问题描述

在模型编译阶段，GE 初始化（`GEInitialize`）过程中触发 `HostCpuEngine::Initialize`，加载常量折叠相关 so 时发生 SIGSEGV（段错误），进程 coredump。

**Core 堆栈：**

```
#0  std::vector::_M_realloc_insert() in libcv_constant_folding_ops.so
#1  aicpu::CpuKernelRegister::GetAllRegisteredOpTypesV2() const in libcv_constant_folding_ops.so
#2  InitCpuConstantFoldingNew() in libaicpu_const_folding.so
#3  Initialize() in libaicpu_const_folding.so
#4  ge::HostCpuEngine::LoadLib() in libge_common.so
#5  ge::HostCpuEngine::Initialize() in libge_common.so
```

**现象：**
- `CpuKernelRegister::RegisterV2` 已注册（通过 `REGISTER_CPU_KERNELV2` 宏在 `libcv_constant_folding_ops.so` 加载时完成），`creatorMapV2_` 有数据
- 但 `InitCpuConstantFoldingNew` 执行 `GetAllRegisteredOpTypesV2` 时，拿到的 `creatorMapV2_` 的 size 为 0
- 随后在 `vector::_M_realloc_insert` 过程中访问无效内存，导致 SIGSEGV

### 2.2 问题分析

#### 根因：多个 so 各自持有独立的 CpuKernelRegister 单例

问题出在 `CpuKernelRegister` 单例的**多副本**问题。调用链如下：

```
libcv_constant_folding_ops.so（opbase 编译产物）
  ├── 静态链接 aicpu_context（含 cpu_kernel_register.cc）
  ├── 编译选项 -fvisibility=hidden（大部分符号不导出）
  ├── REGISTER_CPU_KERNELV2 宏展开 → 写入本 so 的 creatorMapV2_
  └── 导出3个 C ABI 符号（visibility("default")）：
      ├── GetAllRegisteredOpTypesV2() → 调用本 so 的 Instance().GetAllRegisteredOpTypesV2()
      ├── IsRegisteredV2()            → 调用本 so 的 Instance().IsRegisteredV2()
      └── RunCpuKernelV2()            → 调用本 so 的 Instance().RunCpuKernelV2()

libaicpu_const_folding.so（air 仓编译产物）
  ├── 也静态链接了 cpu_kernel_register.cc（或者编译了自己的副本）
  ├── 也拥有自己的 CpuKernelRegister::Instance()（函数局部 static）
  └── 其 Instance() 的 creatorMapV2_ 始终为空（因为没有 REGISTER_CPU_KERNELV2 在此 so 中执行）
```

**关键机制：**
1. `CpuKernelRegister::Instance()` 是**函数局部静态变量**（Meyer's Singleton）
2. 由于 `-fvisibility=hidden`，`CpuKernelRegister` 类本身对外不可见
3. 即使通过 `dlopen(RTLD_GLOBAL)` 加载，dynamic linker **不会合并** hidden 的类和 static 变量
4. 因此每个 so 的 `Instance()` 返回**不同的对象地址**，各自有独立的 `creatorMapV2_`

**修复前的代码逻辑（folding.cc 旧版本）：**

```cpp
// 旧代码：使用全局函数指针（最后加载的 so 覆盖）
GetAllRegisteredOpTypesV2Fn g_get_all_op_types_v2 = nullptr;
RunCpuKernelV2Fn g_run_cpu_kernel_v2 = nullptr;

void LoadConstantFoldingSo(...) {
    // 对每个 so：
    handle = dlopen(so_path);
    g_get_all_op_types_v2 = dlsym(handle, "GetAllRegisteredOpTypesV2");  // 最后一个 so 覆盖
    g_run_cpu_kernel_v2 = dlsym(handle, "RunCpuKernelV2");               // 最后一个 so 覆盖
}

int32_t InitCpuConstantFoldingNew(...) {
    LoadConstantFoldingSo(base_path);
    // 直接调用全局指针（只指向最后一个 so）
    auto ops_v2 = g_get_all_op_types_v2();  // ← 这里调用的是最后一个 so 的函数
    // 但 g_get_all_op_types_v2 指向的函数内部用的是那个 so 的 Instance()
    // 而 folding.cc 自己的 Instance() 是空的
    // 如果函数和 this 错配，就会访问到错误的 creatorMapV2_（size=0）
}
```

**Coredump 触发路径：**

1. `HostCpuEngine::Initialize` 加载 `libcv_constant_folding_ops.so`（dlopen, RTLD_GLOBAL）
2. 该 so 加载时，`REGISTER_CPU_KERNELV2` 静态注册写入**该 so 自己的** `creatorMapV2_`
3. `HostCpuEngine` 接着 dlopen `libaicpu_const_folding.so` 并调用其 `Initialize`
4. `Initialize` → `InitCpuConstantFoldingNew` → `LoadConstantFoldingSo`
5. 对每个 `libopconstant_folding_*.so` 执行 `dlsym(handle, "GetAllRegisteredOpTypesV2")`
6. 由于多个 so 都导出同名符号 + RTLD_GLOBAL，可能发生符号冲突
7. 调用时函数和对象实例（`this`/单例）**错配**：函数来自 so A，但 `Instance()` 解析到 so B 的空单例
8. 空 map 上执行 `vector::push_back` 触发 `_M_realloc_insert` → SIGSEGV

#### 结论

用户初步分析**正确**：注册和执行不在同一个 so 里，`creatorMapV2_` 不是同一份。具体来说是 `opbase` 的 `aicpu_context` 静态库以 `-fvisibility=hidden` 编译，被多个 so 各自静态链接后，每个 so 拥有独立的 `CpuKernelRegister` 单例，且 dynamic linker 不合并 hidden 符号。

### 2.3 修复方案

#### 方案对比

| 方案 | 做法 | 代价 | 适配多 so |
|------|------|------|-----------|
| **A（采用）** | folding.cc 中每个 dlopen 的 handle 绑定一组 V2 函数指针（per-handle binding），调用时严格配对 | 改动仅集中在 air/folding.cc | 天然支持 |
| B | opbase 不再将 cpu_kernel_register.cc 静态链接进 ops so，改为 weak undef 符号 | 需双仓协同，opbase 构建要改 | 支持 |
| C | 将 cpu_kernel_register.cc 编成独立 `libaicpu_register.so`，两边动态链接 | 新增 so + 部署流程调整 | 支持 |

#### 采用方案 A：per-handle binding

改动集中在 `air/compiler/engines/cpu_engine/cpu_engine/aicpu_const_folding/folding.cc`，核心变更：

**1）将全局函数指针改为 per-handle 结构体：**

```cpp
// 修复前：3个全局函数指针（最后加载的 so 覆盖）
GetAllRegisteredOpTypesV2Fn g_get_all_op_types_v2 = nullptr;
IsRegisteredV2Fn g_is_registered_v2 = nullptr;
RunCpuKernelV2Fn g_run_cpu_kernel_v2 = nullptr;

// 修复后：每个 dlopen handle 绑定一组函数指针
struct V2ModuleBinding {
    void *handle = nullptr;
    GetAllRegisteredOpTypesV2Fn get_all_op_types = nullptr;   // 来自同一 handle
    IsRegisteredV2Fn is_registered = nullptr;                  // 来自同一 handle
    RunCpuKernelV2Fn run_cpu_kernel = nullptr;                 // 来自同一 handle
    std::string so_name;
};
std::vector<V2ModuleBinding> g_v2_bindings;                    // 多个 so，多个 binding
std::unordered_map<std::string, const V2ModuleBinding *> g_v2_op_index;  // op_type → binding 索引
```

**2）TryBindV2Symbols 从同一 handle dlsym 所有符号：**

```cpp
void TryBindV2Symbols(void *handle, const std::string &so_name) {
    V2ModuleBinding binding;
    binding.handle = handle;
    binding.so_name = so_name;
    // 三个符号全部从同一个 handle 获取，确保配对
    binding.get_all_op_types = dlsym(handle, "GetAllRegisteredOpTypesV2");
    binding.is_registered   = dlsym(handle, "IsRegisteredV2");
    binding.run_cpu_kernel  = dlsym(handle, "RunCpuKernelV2");
    g_v2_bindings.emplace_back(binding);
}
```

**3）InitCpuConstantFoldingNew 遍历所有 binding 分别注册：**

```cpp
// 对每个 binding，调用该 so 自己的 get_all_op_types()
// 这确保函数和 Instance() 来自同一个 so
for (const auto &binding : g_v2_bindings) {
    auto ops_v2 = binding.get_all_op_types();  // ← 调用的是该 so 的函数，操作该 so 的 Instance
    for (const auto &op_type : ops_v2) {
        g_v2_op_index.emplace(op_type, &binding);  // 构建反向索引
    }
    RegisterHostCpuOp(ops_v2, create_fn);
}
```

**4）CpuConstantFoldingComputeNew 使用命中的 binding：**

```cpp
const V2ModuleBinding *hit_binding = LookupV2Binding(op_type_str);
if (hit_binding != nullptr) {
    // V2：严格配对——用该 binding 的 run_cpu_kernel（来自同一 so）
    ret = hit_binding->run_cpu_kernel(ctx);
} else {
    // V1：走本地 CpuKernelRegister（libaicpu_const_folding.so 自己的）
    ret = aicpu::CpuKernelRegister::Instance().RunCpuKernel(ctx);
}
```

**关键保障：** 每个 `V2ModuleBinding` 中的函数指针和它们操作的 `CpuKernelRegister::Instance()` 严格来自**同一个 dlopen handle**，不存在跨 so 的函数-实例错配。

### 2.4 问题结论

| 项目 | 内容 |
|------|------|
| 问题分类 | SIGSEGV（段错误），编译期 coredump |
| 根因 | `CpuKernelRegister` 单例因 `-fvisibility=hidden` + 静态链接在多个 so 中各自独立，修复前代码将 A so 的函数与 B so 的实例错配使用 |
| 影响范围 | 所有使用常量折叠 V2 路径的场景，当 `libopconstant_folding_*.so` 存在时必现 |
| 修复方案 | per-handle binding，每个 dlopen handle 的 V2 函数指针严格配对使用 |
| 修改文件 | `air/compiler/engines/cpu_engine/cpu_engine/aicpu_const_folding/folding.cc` |
| 验证方式 | 新增 UT `InitCpuConstantFoldingNew_MultiOpsSoNoCrash`，模拟多个 `lib*_constant_folding_ops.so` 共存场景 |

---

## 3 问题二：TransData 算子缺少 groups 属性导致引擎分配失败

### 3.1 问题描述

在模型编译阶段（离线编译 lora 相关模型），GE 图优化过程中 TransData 算子引擎分配失败，导致编译终止。

**错误日志：**

```
[ERROR] GetDNNEngineName: ErrorNo: 1343242282(assign engine failed)
  [Check][OpSupported] Op type TransData of ops kernel AIcoreEngine is unsupported,
    reason: [Dynamic shape check]: The format and dtype is not precisely equivalent...
[ERROR] GetDNNEngineName: ErrorNo: 1343242282(assign engine failed)
  [Check][OpSupported] Op type TransData of ops kernel aicpu_ascend_kernel is unsupported,
    reason: Transdata Op does not have attr group.
[ERROR] GetDNNEngineName: ErrorNo: 1343242282(assign engine failed)
  [Get][DNNEngineName] Can't find any supported ops kernel and engine of const1_var_trans_0,
    type is TransData
[ERROR] SelectEngine: Can not find engine of op name const1_var_trans_0 type TransData
```

**现象：**
- AICore 引擎不支持该 TransData（format/dtype 不匹配）
- AICPU 引擎（`aicpu_ascend_kernel`）也不支持，原因是 "Transdata Op does not have attr group"
- 所有引擎均不支持 → 编译失败

### 3.2 问题分析

#### 根因：groups 属性为可选，但代码强制校验

问题出在 `CheckTransDataSupported` 函数中。TransData 算子的 `groups` 属性是**可选属性**，框架生成的 TransData 节点不一定携带该属性。

**修复前的代码逻辑：**

```cpp
// 修复前：GetInt 失败时直接返回 false，不给出默认值
int groups = 0;
if (!AttrUtils::GetInt(op_desc_ptr, "groups", groups)) {
    unsupported_reason = "Transdata Op does not have attr group.";
    return false;   // ← 直接拒绝，导致引擎分配失败
}

// groups 为 0 时也不满足后续 groups > 1 的条件
if (groups <= 1 && ...) {
    // ...
    return false;
}
```

调用链：

```
GE 图编译 → 引擎分配（Engine Placer）
  → 遍历所有 OpsKernelInfoStore 检查算子是否支持
  → aicpu_ascend_kernel::CheckSupported(node)
    → AicpuOpsKernelInfoStore::CheckTransDataSupported()
      → AttrUtils::GetInt(op_desc, "groups", groups) → 失败（属性不存在）
      → 返回 false + unsupported_reason = "Transdata Op does not have attr group"
  → AICore 也返回 unsupported
  → 所有引擎均不支持 → 编译失败
```

> 代码位置：`air/compiler/engines/cpu_engine/common/aicpu_ops_kernel_info_store/aicpu_ops_kernel_info_store.cc:202-231`

#### 关键点

1. TransData 算子的 `groups` 属性在算子定义中是**可选属性**（optional），不是必填的
2. 框架在图优化阶段插入的 TransData 节点（如格式转换）通常不设置 `groups` 属性
3. 当 `groups` 未设置时，合理的默认语义是 `groups = 1`（即不分组，正常的数据重排）
4. 旧代码在获取 `groups` 失败时直接返回 unsupported，导致这些合法的 TransData 节点无法被任何引擎接管

### 3.3 修复方案

修改方式简单直接：当 `groups` 属性不存在时，使用默认值 1 而非拒绝。

**修复后的代码：**

```cpp
int groups = 1;  // 默认值设为 1
if (!AttrUtils::GetInt(op_desc_ptr, "groups", groups)) {
    // groups 是可选属性，没有时默认为 1
    AICPUE_LOGW("Transdata Op does not have attr groups, using default value 1");
}
// 继续后续格式检查逻辑...
```

> 代码位置：`air/compiler/engines/cpu_engine/common/aicpu_ops_kernel_info_store/aicpu_ops_kernel_info_store.cc:213-217`

**修改要点：**
1. `groups` 初始值从 0 改为 1
2. `GetInt` 失败时不再 `return false`，而是打日志后继续，使用默认值 1
3. 后续的 `groups <= 1` 检查逻辑不变（当确实为非分组场景且格式正常时仍返回 false，这是性能保护逻辑，防止 groups=1 的简单格式转换走 AICPU 导致性能劣化）

### 3.4 问题结论

| 项目 | 内容 |
|------|------|
| 问题分类 | 编译失败（引擎分配失败） |
| 根因 | `CheckTransDataSupported` 中 `groups` 属性获取失败时直接返回 unsupported，未使用默认值 |
| 影响范围 | 所有框架插入的、未携带 `groups` 属性的 TransData 节点，特别是 lora 等动态 shape 模型 |
| 修复方案 | `groups` 属性不存在时使用默认值 1，不拒绝 |
| 修改文件 | `air/compiler/engines/cpu_engine/common/aicpu_ops_kernel_info_store/aicpu_ops_kernel_info_store.cc` |
