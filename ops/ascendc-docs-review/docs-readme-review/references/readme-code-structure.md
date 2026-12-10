# 算子 README 代码目录结构参考

> 本文件描述 ops 仓算子的通用代码结构，是检查 `{op_class}/{op_name}/README.md` 时定位代码证据的依据。
> 核心取证对象：`op_host/{op_name}_def.cpp`（参数规格的唯一权威来源）、`examples/`（调用样例代码）、`docs/` 与 `op_graph/`、`torch_extension/`（调用说明跳转目标）。
> 文中路径使用 `{op_class}`、`{op_name}` 等占位符，其中 **算子目录名为小写+下划线**（如 `add_example`），对应 README 一级标题的大驼峰算子名（如 `AddExample`）。

## 快速定位算子代码

拿到待检 README 后：

1. 从一级标题 `# <OpName>` 提取算子名（大驼峰，如 `AddExample`），对应算子目录与文件名的小写形式（`add_example`）。
2. README 本身位于算子目录 `{op_class}/{op_name}/` 下，**待检文档所在目录即为算子目录**，无需按文件名推导。
3. 按下文的结构与取证映射表，到 `op_host/`、`examples/`、`docs/`、`op_graph/`、`torch_extension/` 等实际存在目录中取证。

## 标准算子项目结构

ops 仓按 `{op_class}/{op_name}/` 组织，目录通常包含：

```text
{op_class}/{op_name}/                  # 如 examples/add_example
├── README.md / README_en.md           # 算子说明（README.md 即待检目标）
├── CMakeLists.txt                     # 构建入口
├── docs/                              # API 文档目录
│   ├── aclnn<OpName>.md / _en.md      # aclnn C 接口文档（调用说明跳转目标）
│   └── torchapi_<op_name>.md / _en.md # torch 接口文档（调用说明跳转目标）
├── examples/
│   ├── test_aclnn<OpName>.cpp         # aclnn 调用示例（样例代码链接验证）
│   └── test_geir<OpName>.cpp          # GE 图模式调用示例（样例代码链接验证）
├── op_graph/                          # GE 图侧
│   └── <op_name>_proto.h              # IR 原型定义（GE图模式跳转目标）
├── op_host/                           # Host 侧
│   ├── <op_name>_def.cpp              # 算子原型定义（参数规格第一手证据）
│   ├── <op_name>_infershape.cpp       # shape 推导
│   └── <op_name>_tiling.cpp / .h      # tiling 实现
├── op_kernel/                         # Kernel 侧
│   └── <op_name>.cpp / .hpp           # Ascend C kernel 实现
├── tests/                             # 测试
└── torch_extension/                   # torch 扩展层（PyTorch API 跳转目标）
    ├── <op_name>.py                   # torch API 注册
    └── ...
```

> 目录布局以目标仓实际代码为准（不同仓存在集中布局变体，如 `torch_extension/` 位于仓级目录）；取证时以实际存在的文件为准，本结构用于定位参考。

## 目录职责与质检意义

| 目录/文件 | 职责 | 对 README 质检的意义 |
| --- | --- | --- |
| `README.md` | 算子基本介绍 | 待检目标 |
| `op_host/<op_name>_def.cpp` | 算子原型定义（参数、dtype/format/attr、产品注册） | **参数说明表（参数名、顺序、输入/输出/属性）的第一手证据** |
| `examples/` | aclnn / GE 图模式调用示例 | **调用说明"样例代码"列链接有效性验证** |
| `docs/` | aclnn / torch API 文档 | 调用说明"说明"列跳转目标验证（aclnnXxx.md、torchapi_xx.md） |
| `op_graph/<op_name>_proto.h` | GE IR 原型 | 调用说明 GE图模式跳转目标（ascendIR_xx.md 缺失时的替代目标） |
| `torch_extension/` | torch API 注册、绑定与图模式转换 | 调用说明 PyTorch API 跳转目标 |
| `op_kernel/` | Ascend C kernel 实现 | 计算公式语义参考（README 功能说明交叉参考） |
| `tests/` | 测试 | 交叉参考，非 README 质检直接证据 |

## op_host/<op_name>_def.cpp 取证方法（参数规格一致性）

def.cpp 按算子原型定义输入/输出/属性（INPUT/OUTPUT/ATTR）参数规格（参数名、数据类型、数据格式、必选/可选、产品注册等；具体注册语法以目标仓实际代码为准，取证时以实际文件内容判断，不预设固定语法）。

核对要点（对应可读性"参数规格一致性"规则）：

1. **参数集合**：README 参数说明表行集合与 def.cpp 定义的参数一一对应，多参数、少参数、改名均不一致。
2. **参数顺序**：README 参数表中参数顺序与 def.cpp 定义顺序一致。
3. **输入/输出/属性定位**：与 def.cpp 的定义段一致；def.cpp 中可选参数/属性对应 README 的"可选输入/可选输出/可选属性"。
4. **数据类型/数据格式**：以 def.cpp 注册值为参考核对（无法从 def.cpp 明确解析时不判定，注明原因，不得推测）。

**找不到代码时的处理**：算子目录下不存在 `op_host/` 目录、无 `{op_name}_def.cpp` 或文件中未找到算子参数定义时，报告问题并说明具体原因（列出实际检索路径与就近存在的 `_def.cpp` 文件辅助定位），不得凭记忆或推测判定参数一致性。
