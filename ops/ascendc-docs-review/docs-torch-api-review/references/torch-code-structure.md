# Torch 算子代码目录结构参考

> 本文件描述 ops-nn 仓算子的通用代码结构，是检查 `docs/torchapi_<算子名>.md` 时定位代码证据的依据。
> 文中路径使用 `<领域>`、`<算子名>`、`<soc>` 等占位符，其中 **算子名为 snake_case**（如 `situ_glu`），对应 aclnn 文档中的大驼峰接口名（如 `SituGlu`）。
> 文内代码片段均取自样例算子 [activation/situ_glu](https://gitcode.com/cann/ops-nn/tree/master/activation/situ_glu) 的真实源码，**其中的属性名、默认值、数据类型、芯片列表均为该算子特有值，不可作为其他算子的默认预期**。

## 快速定位算子代码

拿到待检文档后：

1. 从文件名 `torchapi_<算子名>.md` 或一级标题 `# <算子名>` 提取算子名（snake_case）。
2. 在 ops-nn 仓定位 `<领域>/<算子名>/` 目录（如 `activation/situ_glu/`）。
3. 按下文的结构与检查点映射表，到 `torch_extension/`、`op_host/` 等目录取证。

## 标准算子项目结构

ops-nn 仓按 `<领域>/<算子名>/` 组织，目录通常包含：

```text
<领域>/<算子名>/                          # 如 activation/situ_glu
├── CMakeLists.txt                       # 构建入口
├── README.md / README_en.md             # 算子说明（中/英）
├── docs/                                # API 文档目录
│   ├── aclnn<OpName>.md / _en.md        # aclnn C 接口文档（大驼峰）
│   └── torchapi_<算子名>.md / _en.md    # torch 接口文档（质检目标）
├── examples/
│   └── test_aclnn<OpName>.cpp           # aclnn C++ 调用示例
├── op_graph/                            # GE 图侧
│   ├── <算子名>_proto.h                 # IR 原型定义
│   └── fusion_pass/                     # 图融合 pass
├── op_host/                             # Host 侧
│   ├── <算子名>_def.cpp                 # 算子原型定义（dtype/format/attr/芯片注册）
│   ├── <算子名>_infershape.cpp          # shape 推导
│   ├── <算子名>_tiling.cpp / .h         # tiling 实现
│   └── config/<soc>/                    # 各 SoC 运行时配置（soc 名如 ascend910b、
│                                        #   ascend910_93、ascend950 等，因算子而异）
├── op_kernel/                           # Kernel 侧
│   └── <算子名>.cpp / .hpp              # Ascend C kernel 实现
├── tests/
│   ├── pytest/test_<算子名>_network.py  # torch 层网络精度测试（常含 CPU 参考实现）
│   ├── st/                              # 系统测试
│   └── ut/                              # 单元测试
└── torch_extension/                     # torch 扩展层（torchapi 文档核心代码依据）
    ├── __init__.py                      # 包初始化，聚合算子导入
    ├── <算子名>.py                       # torch API 注册（schema/Meta/PrivateUse1）
    ├── graph_convert_<算子名>.py         # TorchAir 图模式 fx→GE 转换器
    └── csrc/<算子名>.cpp                 # pybind11 C++ 绑定，派发 aclnn 接口
```

## 目录职责与质检意义

| 目录 | 职责 | 对 torchapi 文档质检的意义 |
| --- | --- | --- |
| `docs/` | 中英双语文档，aclnn 与 torchapi 成对 | `torchapi_<算子名>.md` 为待检目标；`aclnn<OpName>.md` 可交叉参考 |
| `torch_extension/` | torch API 的注册、绑定与图模式转换 | **函数原型、参数、shape 约束、图模式支持的第一手证据** |
| `op_host/` | 算子原型定义、shape 推导、tiling | **数据类型、数据格式、产品（芯片）支持证据** |
| `op_kernel/` | Ascend C kernel 实现 | 计算公式语义、确定性计算的底层证据 |
| `tests/pytest/` | torch 层网络精度测试 | CPU 参考实现，用于核对文档计算公式与示例 |
| `examples/` | aclnn C++ 调用示例 | torchapi 文档一般不直接引用，仅交叉参考 |
| `op_graph/` | GE IR 原型与融合 pass | 图模式行为的底层依据 |

## torch_extension/ 设计详解（核心）

### torch_extension/<算子名>.py —— 函数原型的唯一权威来源

基于 `torch.library` 三段式注册，结构固定。以 situ_glu 为例：

```python
class SituGluOpBuilder(OpBuilder):
    def schema(self):
        return (
            "situ_glu(Tensor x, *, int dim=-1, float beta=1.0, float linear_beta=0.0, "
            "bool activate_left=True) -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def situ_glu_meta(x, *, dim=-1, ...):
            return x.new_empty(_situ_glu_shape(x, dim))   # CPU 侧 shape 推导

@impl(get_as_library(), builder.name, "PrivateUse1")
def situ_glu(x, *, dim=-1, ...):
    op_module = builder.load()                            # 加载 JIT 编译的 csrc
    return op_module.situ_glu(x, dim, beta, linear_beta, activate_left)
```

关键设计（各算子一致）：

- **schema 字符串**：完整定义函数名、参数名、参数类型、默认值、`*` 后的 keyword-only 参数、返回类型。文档《函数原型》章节必须与其逐项一致。参数与默认值本身因算子而异，以各算子 schema 为准。
- **Meta 实现**：注册 `"Meta"`，在无 NPU 环境下完成 shape 推导与参数校验（`torch.compile` 依赖）。
- **PrivateUse1 实现**：注册 `"PrivateUse1"`（NPU dispatch key），加载 csrc 编译产物并调用。
- **shape 约束辅助函数**（如 situ_glu 的 `_situ_glu_shape`）：集中放置 rank 下限、`dim` 归一化与取值范围、奇偶性等校验，输出 shape 规则。具体约束因算子而异，以此函数为准。

### torch_extension/csrc/<算子名>.cpp —— C++ 绑定与 aclnn 派发

pybind11 绑定，将 torch 调用派发到底层 aclnn 两段式接口。以 situ_glu 为例：

```cpp
at::Tensor situ_glu(const at::Tensor& x, const int64_t dim, const double beta,
                    const double linear_beta, const bool activate_left)
{
    CheckNpuTensor(x, "x");                                    // defined + NPU device 检查
    at::Tensor y = at::empty(GetSituGluOutputShape(x, dim), x.options());
    ACLNN_CMD(aclnnSituGlu, x, dim, beta, linear_beta, activate_left, y);  // 派发 aclnn
    return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("situ_glu", ...); }
```

关键设计（各算子一致）：

- 输入检查函数（如 `CheckNpuTensor`）：输入必须是已定义且位于 NPU 的 Tensor，错误信息形如 `"x must be on NPU device"`。
- shape 推导函数（如 `GetSituGluOutputShape`）：与 Python 侧 shape 辅助函数**逻辑对偶**（校验规则、输出 shape），错误信息一致，两侧均可作为文档 shape 约束的证据。
- `ACLNN_CMD`：宏封装 aclnn 调用，torch 层不直接暴露 workspace/executor 细节，因此 torchapi 文档**没有** aclnn 文档的两段式接口章节。
- 上限类约束（如最大 25 维）一般来自 CANN 包内 aclnn 实现（`ACLNN_MAX_SHAPE_RANK`），不在本仓 torch_extension 中；下限与取值约束以 torch_extension 为准。

### torch_extension/graph_convert_<算子名>.py —— TorchAir 图模式转换器

以 situ_glu 为例：

```python
@register_fx_node_ge_converter(torch.ops.cann_ops_nn.situ_glu.default)
def convert_situ_glu(x, *, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True, meta_outputs=None):
    return ge_op(op_type="SituGlu", inputs={"x": x},
                 attrs={"dim": attr.Int(dim), "beta": attr.Float(beta), ...},
                 outputs=["y"], ir=IrDef("SituGlu")...)
```

关键设计（各算子一致）：

- 装饰器目标是 `torch.ops.cann_ops_nn.<算子名>.default`，即同一 schema 在图模式下复用。
- `ge_op` 的 `op_type`、`attrs`（属性名、类型、默认值）、`outputs` 应与 `op_host/<算子名>_def.cpp` 的算子定义一致。
- torchair 未安装时抛 `RuntimeError`（不能图模式运行）。
- **该文件存在且注册成功，是文档"支持 TorchAir 图模式调用"约束的直接代码证据**；缺失则文档不得声明图模式支持。

### torch_extension/__init__.py

包初始化文件，聚合导入各算子注册模块，保证 `import cann_ops_nn` 后算子可通过 `cann_ops_nn.<算子名>(...)` 调用（文档调用示例的入口）。

## op_host/ —— 数据类型与产品支持证据

### op_host/<算子名>_def.cpp

以 situ_glu 为例：

```cpp
static const std::vector<ge::DataType> xDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};

this->Input("x").ParamType(REQUIRED).DataType(xDtype)
    .Format({ge::FORMAT_ND, ...}).AutoContiguous();
this->Output("y").ParamType(REQUIRED).DataType(xDtype)...;
this->Attr("dim").AttrType(OPTIONAL).Int(-1);
this->Attr("beta").AttrType(OPTIONAL).Float(1.0);
this->Attr("linear_beta").AttrType(OPTIONAL).Float(0.0);
this->Attr("activate_left").AttrType(OPTIONAL).Bool(true);

this->AICore().AddConfig("ascend910b");
this->AICore().AddConfig("ascend910_93");
this->AICore().AddConfig("ascend950");
this->AICore().AddConfig("ascend960dt");
this->AICore().AddConfig("ascend960pr");
```

质检取值要点（各算子一致）：

- **数据类型**：`Input`/`Output` 的 `DataType` 列表即该算子支持的数据类型，文档《参数说明》《返回值说明》中的数据类型列以此为准。
- **数据格式**：`Format` 一般为 `ND`（torch 侧天然 ND，torchapi 文档通常不单独强调 format）。
- **属性定义**：`Attr` 的名称、类型、默认值与文档参数表及 schema 三方一致。
- **非连续 Tensor**：输入带 `.AutoContiguous()` 时，非连续输入会被自动连续化，torchapi 文档通常无需额外非连续限制说明。
- **产品支持**：`AICore().AddConfig("<soc>")` 注册的 soc 名需映射到文档产品族（结合 [产品名称列表](./aclProductList.md)）：`ascend910b`→Atlas A2 系列（npu="910b"）、`ascend910_93`→Atlas A3 系列（npu="A3"）、`ascend950`→Ascend 950PR&950DT 系列（npu="950"）、`ascend960dt/ascend960pr`→Ascend 960PR&960DT 系列（npu="960"）；未注册的 soc（如 310b/310p/910）对应产品应写"不支持"。960dt/960pr 等新 soc 的文档标签以产品模板为准。

### op_host/config/&lt;soc&gt;/

按 soc 组织的运行时性能/调度配置目录，其子目录名即该算子支持的 soc 集合（因算子而异），可与 `AddConfig` 相互印证。

## tests/ 与 examples/ —— 语义与示例参考

- `tests/pytest/test_<算子名>_network.py`：torch 层精度测试，其中 CPU 参考实现（如 situ_glu 的 `situ_glu_cpu`）是**文档《功能说明》计算公式的代码化表述**（切分顺序、分支、缩放等），shape/dtype 参数化列表可印证文档的数据类型与维度说明。
- `tests/st/`、`tests/ut/`：aclnn 层系统/单元测试。
- `examples/test_aclnn<OpName>.cpp`：aclnn C++ 示例，仅供交叉参考。

## 代码分析检查点（文档章节 ↔ 代码证据映射）

| torchapi 文档章节 | 代码证据位置 | 检查要点 |
| --- | --- | --- |
| 文件名/一级标题 | `docs/torchapi_<算子名>.md`、schema 函数名 | 文件名（snake_case）与标题一致，且与 `cann_ops_nn.<算子名>` 调用名一致 |
| 产品支持情况 | `op_host/<算子名>_def.cpp` 的 `AddConfig(soc)` | soc→产品族映射正确；未注册产品标"不支持" |
| 功能说明 | `tests/pytest/` 的 CPU 参考实现、`op_kernel/` | 计算公式与参考实现语义一致 |
| 函数原型 | `torch_extension/<算子名>.py` 的 `schema()` | 函数名、参数名/类型/默认值、keyword-only `*`、返回类型逐项一致 |
| 参数说明 | schema、shape 约束辅助函数、`op_host` Attr | 参数类型列（Tensor/int/float/bool 等）、默认值、shape 约束（以各算子代码为准） |
| 返回值说明 | Meta 注册（`x.new_empty(...)` 等） | 输出 dtype 与输入的关系、输出 shape 规则与代码一致 |
| 约束说明 | `graph_convert_<算子名>.py` 存在性、`op_kernel/` | 单算子模式/TorchAir 图模式支持声明、确定性计算声明 |
| 调用示例 | `torch_extension/` 用法、`tests/pytest/` | `import torch/torch_npu/cann_ops_nn`、`.npu()`、`torchair.get_npu_backend()` 话术与参数用法正确 |

### 1. 函数原型一致性

检查 `torch_extension/<算子名>.py` 中 `schema()` 字符串与文档《函数原型》是否逐项一致（函数名、参数名、参数类型、默认值、`*` keyword-only 标记、返回类型）。

### 2. 参数约束一致性

检查 Python shape 辅助函数与 csrc 的 shape 推导函数（rank 下限、`dim` 归一化与取值范围、奇偶校验、输出 shape 规则等，以各算子实际代码为准），与文档《参数说明》《返回值说明》的维度列是否一致。

### 3. 数据类型支持

检查 `op_host/<算子名>_def.cpp` 的 `DataType` 列表与文档数据类型列是否一致，并可与 `tests/pytest` 的 dtype 参数化列表交叉印证。

### 4. 产品支持

检查 `op_host/<算子名>_def.cpp` 的 `AICore().AddConfig()` 与 `config/<soc>/` 子目录，映射到文档《产品支持情况》各产品项的支持/不支持结论。

### 5. 图模式支持

检查 `torch_extension/graph_convert_<算子名>.py` 是否存在且注册了 `@register_fx_node_ge_converter`，佐证文档"支持 TorchAir 图模式"表述；不存在时文档不得声明图模式支持。

### 6. 非连续 Tensor 与其他约束

检查 `op_host/<算子名>_def.cpp` 输入是否带 `AutoContiguous()`（自动连续化，文档通常无需非连续限制）；`op_kernel/` 实现方式可佐证确定性计算、性能回退路径等约束表述。
