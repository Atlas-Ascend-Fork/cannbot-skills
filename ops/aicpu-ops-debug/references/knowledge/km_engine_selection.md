# AICPU引擎选择问题定位指导

## 一、问题概述

### 1.1 引擎选择失败的定义

在图模式下，GE（Graph Engine）负责为每个算子选择执行引擎（AICore、AICPU、TF引擎）。当所有引擎均无法支持某个算子的特定参数组合时，会发生引擎选择失败，导致图编译阶段报错，任务无法下发执行。

### 1.2 常见表现

- 模型编译/下发阶段直接报错，返回错误码
- plog 中出现 `Can't find any supported ops kernel and engine` 类 ERROR 日志
- 用户反馈"算子注册了但还是报 unsupported"

### 1.3 日志特征

在 plog 中，引擎选择失败的核心 ERROR 信息通常包含以下关键词：
- `Can't find any supported ops kernel and engine`
- `is unsupported`
- `AIcoreEngine` / `aicpu_tf_kernel` / `aicpu_ascend_kernel`

这些日志标志着 GE 在依次尝试各引擎后均未命中可用 kernel，最终宣告失败。

---

## 二、引擎选择机制背景

### 2.1 图模式下算子引擎选择优先顺序

GE 按以下优先级依次为算子选择执行引擎：

| 优先级 | 引擎 | 说明 |
|--------|------|------|
| 1 | AICore | NPU 高性能计算引擎，优先尝试 |
| 2 | AICPU | NPU 侧辅助计算引擎，处理 AICore 不支持的算子 |
| 3 | TF（aicpu_tf_kernel） | 回退到 CPU 侧 TensorFlow 引擎执行 |

选择逻辑：GE 从高优先级引擎开始，在对应引擎的算子信息库（`tf_kernel.json` / `ascend_kernel.json`）中查找匹配的 kernel。若当前引擎无匹配 kernel（即该算子在此引擎下 unsupported），则降级到下一优先级引擎继续查找。若所有引擎均无匹配，则报引擎选择失败。

### 2.2 本文档聚焦范围

本文档聚焦于以下场景的定位指导：
- 算子在 **AICPU 引擎**（`aicpu_ascend_kernel`）下报 unsupported
- 算子在 **TF 引擎**（`aicpu_tf_kernel`）下报 unsupported
- 即：算子已有注册，但因特定原因（如输出 dtype 不正确）导致信息库匹配失败

对于算子完全未注册、未编译入库等基础问题，不在本文档讨论范围内。

---

## 三、问题日志模式分类

### 模式1: `Can't find any supported ops kernel and engine of xxx`

**日志样例：**
```
E  Can't find any supported ops kernel and engine of op[DropOutGenMaskV3], node_name[DropOutGenMaskV3_1]
```

**含义：** GE 依次尝试了所有引擎（AICore → AICPU → TF），均未找到匹配的 kernel。这是最严重的失败形态，表示该算子在所有引擎的信息库中都没有匹配记录。

**指向：** 需要排查该算子在各引擎下的注册情况，以及输入/输出 dtype、format 是否与信息库定义匹配。

---

### 模式2: `Op type xxx of ops kernel AIcoreEngine is unsupported`

**日志样例：**
```
E  Op type[DropOutGenMaskV3] of ops kernel[AIcoreEngine] is unsupported
```

**含义：** 算子在 AICore 引擎下无匹配 kernel。这通常是**预期行为**——说明该算子本就设计为不运行在 AICore 上，需降级到 AICPU 或 TF 引擎。

**指向：** 此日志本身不一定代表问题，需结合后续引擎的选择结果判断。若最终引擎选择成功（在 AICPU 或 TF 中命中），则可忽略。

---

### 模式3: `Op type xxx of ops kernel [aicpu_tf_kernel/aicpu_ascend_kernel] is unsupported`

**日志样例：**
```
E  Op type[DropOutGenMaskV3] of ops kernel[aicpu_ascend_kernel] is unsupported
```

或：
```
E  Op type[DropOutGenMaskV3] of ops kernel[aicpu_tf_kernel] is unsupported
```

**含义：** 算子在 AICPU 引擎（`aicpu_ascend_kernel`）或 TF 引擎（`aicpu_tf_kernel`）下仍无匹配 kernel。这说明该算子虽然在代码层面有 AICPU/TF 实现，但当前输入/输出的 dtype、format 等信息与信息库中注册的匹配规则不一致，导致无法命中。

**指向：** 这是本文档重点关注的日志模式。需要排查算子信息库配置和 infershape 推导结果。

---

### 各模式的含义与指向汇总

| 模式 | 严重程度 | 是否预期 | 定位方向 |
|------|----------|----------|----------|
| 模式2（AICore unsupported） | 低 | 通常预期 | 仅在后续引擎也失败时需关注 |
| 模式3（AICPU/TF unsupported） | 高 | 非预期 | 检查信息库配置 + infershape 输出 |
| 模式1（全部 unsupported） | 最高 | 非预期 | 上述排查的综合 |

---

## 四、定位分析思路

### Step1: 算子信息库配置检查

**目标：** 确认算子在目标引擎的信息库中是否有正确的注册条目。

**操作步骤：**

1. 定位信息库文件：
   - AICPU 引擎：`ascend_kernel.json`（或 `aicpu_ascend_kernel` 对应的 json）
   - TF 引擎：`tf_kernel.json`（或 `aicpu_tf_kernel` 对应的 json）

2. 在对应 json 文件中搜索算子名（如 `DropOutGenMaskV3`），检查：
   - 是否存在该算子的条目
   - 注册的输入/输出 dtype 列表是否覆盖了实际场景需要的类型
   - 注册的输入/输出 format 列表是否覆盖了实际场景需要的格式

3. 对比实际运行时的输入 dtype 与信息库中的注册项是否匹配。

**判断依据：** 若信息库中缺少对某种 dtype 的注册，则该 dtype 组合不会被匹配到，直接导致 unsupported。

---

### Step2: 结合日志分析 before_infer/after_infer 输出 dtype 是否符合预期

**目标：** 通过对比 infershape 前后的输出 dtype，判断算子 infershape 是否正确推导了输出类型。

**操作步骤：**

1. 在 plog 中搜索对应算子节点的 `before_infer` 和 `after_infer` 相关日志。

2. 对比 before_infer 和 after_infer 的输出信息：
   - before_infer：展示进入 infershape 前的输出描述（可能是未确定的或默认值）
   - after_infer：展示 infershape 完成后的输出描述（应包含确定后的 dtype 和 shape）

3. 重点检查：
   - after_infer 的输出 dtype 是否为信息库中注册的合法 dtype
   - after_infer 的输出 dtype 是否与实际期望一致
   - 是否存在 dtype 为空、为 `DT_UNDEFINED`、或为不正确的类型

**判断依据：** 若 after_infer 的输出 dtype 与信息库注册不匹配，则 infershape 的推导存在问题。

---

### Step3: 算子 infershape 代码审查

**目标：** 检查算子 infershape 实现代码，定位输出 dtype 推导的具体缺陷。

**操作步骤：**

1. 定位算子的 infershape 实现文件（通常在算子工程目录下的 `cc_src` 或对应目录中）。

2. 审查 infershape 函数实现，重点关注：
   - **所有分支路径** 是否都设置了输出 dtype
   - 异常/错误分支（如参数校验失败）是否有提前 return，**是否在 return 前漏设输出 dtype**
   - 条件分支（如 if-else、switch-case）是否每个分支都覆盖了输出 dtype 的设置
   - 输出 dtype 的赋值逻辑是否正确（是否依赖了错误的输入或中间变量）

3. 特别注意：
   - infershape 中的异常分支处理（如参数不合法时的 early return）
   - 输出 tensor 的 dtype 赋值语句是否在所有可能的执行路径上都会被执行

**判断依据：** 若存在分支路径未设置输出 dtype，则运行时命中该分支时，输出 dtype 为未定义或默认值，与信息库不匹配，导致 unsupported。

---

### 完整定位流程图

```
引擎选择失败（Can't find any supported ops kernel and engine）
│
├─ Step1: 检查信息库配置
│   ├─ 信息库中无该算子条目 → 注册缺失问题（不在本文档范围）
│   └─ 信息库中有条目但 dtype 不匹配 → 进入 Step2
│
├─ Step2: 分析 before_infer / after_infer 日志
│   ├─ after_infer 输出 dtype 正确 → 信息库注册范围不足，需扩展注册
│   └─ after_infer 输出 dtype 异常 → 进入 Step3
│
└─ Step3: 审查 infershape 代码
    ├─ 所有分支都正确设置 dtype → 检查 dtype 赋值逻辑的正确性
    └─ 存在分支未设置 dtype → 定位到根因：infershape 异常分支未设置输出 dtype
        └─ 修复：在缺失分支补充输出 dtype 设置
```

---

## 五、典型案例：DropOutGenMaskV3 输出 dtype 不对

### 5.1 问题描述与现象

**问题现象：** 用户在使用 DropOutGenMaskV3 算子时，图编译阶段报错，提示找不到可用的引擎和 kernel。

**报错信息：**
```
E  Op type[DropOutGenMaskV3] of ops kernel[AIcoreEngine] is unsupported
E  Op type[DropOutGenMaskV3] of ops kernel[aicpu_ascend_kernel] is unsupported
E  Op type[DropOutGenMaskV3] of ops kernel[aicpu_tf_kernel] is unsupported
E  Can't find any supported ops kernel and engine of op[DropOutGenMaskV3], node_name[DropOutGenMaskV3_1]
```

**分析日志模式：** 模式1（全部 unsupported），同时伴随模式2和模式3。

---

### 5.2 问题日志解读

逐条分析日志含义：

1. `AIcoreEngine is unsupported`：DropOutGenMaskV3 不是 AICore 算子，AICore 不支持是预期行为。
2. `aicpu_ascend_kernel is unsupported`：AICPU 引擎不匹配——说明该算子信息库条目中，没有匹配当前输入/输出组合的 kernel。**这是关键线索。**
3. `aicpu_tf_kernel is unsupported`：TF 引擎同样不匹配。
4. `Can't find any supported ops kernel and engine`：所有引擎尝试完毕，最终失败。

**初步判断：** 问题出在 AICPU/TF 引擎的匹配环节，需要排查信息库和 infershape。

---

### 5.3 定位过程

#### Step1: 信息库检查

在 `ascend_kernel.json`（或对应 AICPU 信息库）中查找 DropOutGenMaskV3：

```
"DropOutGenMaskV3": {
    "input_dtypes": [...],
    "output_dtypes": ["int8"],
    ...
}
```

发现该算子在信息库中**已注册**，输出 dtype 注册为 `int8`。信息库本身配置存在且 dtype 定义明确。

但问题在于：**实际运行时算子 infershape 推导出的输出 dtype 与信息库注册的 `int8` 不一致**，导致匹配失败。

#### Step2: plog before/after infer 对比

在 plog 中找到 DropOutGenMaskV3 节点的 infershape 相关日志：

**before_infer：**
```
outputs: [dtype: DT_UNDEFINED, shape: [?]]
```

**after_infer：**
```
outputs: [dtype: DT_UNDEFINED, shape: [8]]
```

关键发现：**after_infer 的输出 dtype 仍为 `DT_UNDEFINED`**，shape 已推导出来（变为 `[8]`），但 dtype 未被正确设置。

这意味着 infershape 代码在处理该场景时，只推导了 shape，**遗漏了输出 dtype 的设置**。

#### Step3: infershape 代码分析

定位到 DropOutGenMaskV3 的 infershape 实现代码，审查发现：

```cpp
// infershape 实现示意（简化）
Status DropOutGenMaskV3InferShape(ge::GraphOpPtr& op) {
    // 参数校验
    auto shape = op->GetInputDesc(0).GetShape();
    if (shape.GetDimNum() == 0) {
        // 异常分支：输入 shape 维度为 0
        // 此处直接 return，未设置输出 dtype！
        return GRAPH_FAILED;
    }

    // 正常分支
    auto out_desc = op->GetOutputDesc(0);
    out_desc.SetDataType(DT_INT8);
    out_desc.SetShape(shape);
    (void)op->UpdateOutputDesc(0, out_desc);
    return GRAPH_SUCCESS;
}
```

**根因定位：** 在异常分支（输入 shape 维度为 0 的情况）中，代码直接 return `GRAPH_FAILED`，但**在此之前没有设置输出 dtype**。当实际运行命中该异常分支时，输出 dtype 保持 `DT_UNDEFINED` 状态，与信息库注册的 `int8` 不匹配，导致引擎匹配失败。

---

### 5.4 根因

**根本原因：** DropOutGenMaskV3 的 infershape 实现中，**异常分支未设置输出 dtype**。

正常执行路径下，infershape 会将输出 dtype 设为 `DT_INT8`，与信息库匹配成功。但当命中异常分支（提前 return）时，输出 dtype 未被赋值，保持 `DT_UNDEFINED`，与信息库中注册的 `int8` 不匹配，GE 误认为该算子在所有引擎下都 unsupported。

---

### 5.5 修复方案

**修复方式：** 在 infershape 的异常分支中，在 return 前补充输出 dtype 的设置。

```cpp
Status DropOutGenMaskV3InferShape(ge::GraphOpPtr& op) {
    auto shape = op->GetInputDesc(0).GetShape();
    if (shape.GetDimNum() == 0) {
        // 修复：在异常分支中也设置输出 dtype
        auto out_desc = op->GetOutputDesc(0);
        out_desc.SetDataType(DT_INT8);
        (void)op->UpdateOutputDesc(0, out_desc);
        return GRAPH_FAILED;
    }

    auto out_desc = op->GetOutputDesc(0);
    out_desc.SetDataType(DT_INT8);
    out_desc.SetShape(shape);
    (void)op->UpdateOutputDesc(0, out_desc);
    return GRAPH_SUCCESS;
}
```

**修复要点：**
- 确保所有执行路径（包括异常/错误分支）都正确设置了输出 dtype
- 输出 dtype 的值应与信息库注册值保持一致
- 即使 infershape 整体返回失败，GE 仍会使用已设置的输出描述进行引擎匹配

---

## 六、常见排查 Checklist

| 序号 | 检查项 | 检查方法 | 预期结果 |
|------|--------|----------|----------|
| 1 | 信息库中是否存在该算子条目 | 在 `tf_kernel.json` / `ascend_kernel.json` 中搜索算子名 | 存在对应条目 |
| 2 | 信息库中输出 dtype 注册是否正确 | 查看条目中 `output_dtypes` 字段 | 包含正确的 dtype 类型 |
| 3 | before_infer 输出描述 | plog 中搜索 `before_infer` + 算子节点名 | 输出 dtype 初始状态 |
| 4 | after_infer 输出描述 | plog 中搜索 `after_infer` + 算子节点名 | 输出 dtype 为确定值（非 DT_UNDEFINED） |
| 5 | after_infer dtype 与信息库是否一致 | 对比 Step4 结果与 Step2 的信息库注册 | dtype 完全一致 |
| 6 | infershape 正常分支是否设置 dtype | 审查 infershape 代码主路径 | 正确设置输出 dtype |
| 7 | infershape 异常分支是否设置 dtype | 审查所有 early return / 异常处理路径 | 每个分支 return 前都已设置 dtype |
| 8 | infershape 中条件分支是否全覆盖 | 检查 if-else / switch-case 每个分支 | 所有分支都设置了输出 dtype |
| 9 | dtype 赋值逻辑是否正确 | 检查 dtype 取值来源（是否依赖了错误变量） | 赋值逻辑与信息库定义一致 |
| 10 | 修复后验证 | 重新编译算子 → 重新执行模型 | 引擎选择成功，不再报 unsupported |
