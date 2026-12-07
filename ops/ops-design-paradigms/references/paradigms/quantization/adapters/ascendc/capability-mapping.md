# Quantization AscendC 能力映射（谓词真值表）

> 本文件为 [../../generic/capability-contract.md](../../generic/capability-contract.md) 定义的谓词提供 AscendC 真值与获取方式。通用层文档遇到谓词名时，落地取值以本表为准。

## 谓词真值表

| 谓词 | AscendC 真值 | 获取方式 | 备注 |
|------|-------------|---------|------|
| `vl-fp32` | VL = `VECTOR_REG_WIDTH / sizeof(float)` = 64 元素（寄存器 256B） | 编译期宏 `VECTOR_REG_WIDTH` | VF 内分块循环与尾段 mask 裁剪粒度（`UpdateMask`） |
| `cacheline` | 128B（cacheLineElems = cacheLine / sizeof(x)） | host 侧平台信息接口（Tiling 阶段 `GetPlatformInfo` 系接口） | 切核块粒度与 UB 行对齐基准；**禁止写死** |
| `ub-block` | 32B（`UB_BLOCK_SIZE`） | 编译期宏 `UB_BLOCK_SIZE` | 搬运对齐、DataCopyPad stride 单位、NDDMA 降级判据基准 |
| `ub-capacity` | 平台相关（arch35 与 910 等平台不同） | host 侧平台信息接口获取 ubSize | **禁止写死**；UB 预算字节模型的总量约束 |
| `core-num` | 平台相关 | host 侧平台信息接口获取 coreNum | **禁止写死**；多核切分上限 |
| `atomic-dtype` | Arch35：`float`、`half`、`int16_t`、`int32_t`、`int8_t`、`bfloat16_t` | 官方 API 支持矩阵（`SetAtomicAdd/SetAtomicMax/SetAtomicMin`） | 其他架构待验证：使用前按所用头文件树核对，不满足时回退 workspace 固定顺序归约 |
| `fp8-overflow-ctrl` | float8/hifloat8 输出需 `SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>(0)` 关闭饱和（arch35，`__NPU_ARCH__ == 3510` 分支）；普通 fp16/fp32 → int8/int32 不需要 | 平台编译分支 + 控制寄存器接口 | 待验证：其他平台行为按所用头文件树核对 |

## 使用约定

1. 平台参数（coreNum/ubSize/blockSize/cacheLineSize）必须从接口获取，禁止写死。
2. 标注"待验证"的真值属于假设 + 验证义务：产出中必须声明假设，并给出验证方式（如按实际头文件定义或 ST 用例确认）。
3. 通用层新增能力引用时，先在 [capability-contract.md](../../generic/capability-contract.md) 补谓词定义，再在本表补真值。
