# 案例库（形态举证）

> 案例库是对存量实现的**形态举证**（知识本身），用于佐证判定法则、写法分歧与退化分支真实存在。"位置"列仅为溯源信息，**分析新算子不需要检索这些路径**——判定依据是 [../../patterns.md](../../patterns.md) 的信息层级判据与 [../../generic/outshape-contract.md](../../generic/outshape-contract.md) 四阶段契约，不是"库里怎么写"（自包含声明见 generic）。

| 算子 | 位置 | 输出形态 | infershape 风格 | 定形机制 | 备注 |
|------|------|---------|----------------|---------|------|
| DynamicPartition | ops-math/conversion/dynamic_partition | K 个（DYNAMIC） | InferShape（未知维 -1）+ Range（列表输出同样适用） | 两遍法 + 末核写 yshape + K=1 tiling 预填 | 本范式四阶段全链案例；`IMPL_OP_INFERSHAPE` 侧另声明 `.OutputShapeDependOnCompute({0})` |
| MaskedSelectV3 | ops-math/conversion/masked_select_v3 | 单输出 | -1 + Range | 掩码计数 + shapeout（仅 2 word） | 存量 `InferShapeRange min=1`，但全 false 时 kernel 可写 `[0]`，与 range 契约冲突，属不可照搬反例；tiling 拒空输入 |
| NonZero | ops-nn/index/non_zero | 单输出（transpose 定 rank 顺序） | -1 + Range | ACLNN `OP_OUTSHAPE` | ACLNN 路径代表；`IMPL_OP` 侧声明 `.OutputShapeDependOnCompute({0})` |
| UniqueDim | ops-nn/index/unique_dim | 3 输出（y/idx/count 全 DependOnCompute） | -1 + Range | 排序去重 + 末核全局前缀和终值写 shapeout | IMPL 侧另声明 `.OutputShapeDependOnCompute({0,1,2})`；idx 静态可推、B64_FLAG 全输出置位（y 槽按实际 rank） |
| UniqueConsecutive | ops-nn/index/unique_consecutive | 3 输出（y/idx/count） | -1 + Range | 相邻比较 + 两遍法 | y 槽置位 B64_FLAG（`0x80000001`），idx/count 槽裸 `dimNum`；idx 非空哑输出为 `[1]`、空输入为 `[0]`；ACLNN 多输出 OP_OUTSHAPE 0/1/2；⚠ 存量疑似缺陷：计数绑 raw workspace 基址 |
| StatelessRandomChoiceWithMask | ops-math/random/... | 固定 2 输出 | -1 + Range + InferDataType | 随机选择计数 | **与值依赖组合**：count 是 InputsDataDependency({1})，参与 max 推导 |
| BroadcastGradientArgs | ops-nn/index/broadcast_gradient_args | 固定 2 输出 | -1 + Range（常量分支 host 精确推导） | 单核计数 + kernel 写 out_shape + ACLNN OP_OUTSHAPE（共享 18×int64，槽位 0/9） | 双模实证：常量 infershape 期定形、非常量走三类；单核速决；outshape 占 workspace 槽位（GetWorkspaceSizes(1)） |
| SparseSlice | ops-nn/index/sparse_slice | 3 固定输出（y_indices/y_values 依赖计算，y_shape 静态） | 动态输出 -1 + Range、静态输出正常推导（Range 全输出注册，静态份 min=max） | 两遍法 + 末核写 + 空输入写全 0 模板 | 混合输出形态；**与值依赖组合（tiling 期）**：读 shape/start/size 值预填辅助数据、空盒判空走退化分支；未声明输出的槽位照写 |
| SortedNMS | ops-cv/objdetect/sorted_nms | 单输出 | -1 + Range | 定序骨架：多核成对掩码 + 单核贪心按序 append，0 号核写 shape | 前序决策依赖形态实证；max_output_size 值只影响上界（未做值依赖收紧，max=N——值依赖收紧 range 是可选项） |
| Split / IdentityN / ShapeN / Copy | canndev built-in | 列表输出 | 正常 InferShape | 无需定形 | **反例**：DYNAMIC_OUTPUT 但 shape 已知，非本范式；Pack 同为反例但 DYNAMIC 在输入侧（列表输入、单静态输出） |
| NonZeroWithValue | ops-nn/index/non_zero_with_value | 3 静态输出（value/index 按最坏情况、count=[1]） | 正常 InferShape | 无（**max-size + count 值输出**路线） | **反例（第三路线）**：变长信息编码进 count 的值而非 shape，输出静态、整条 outshape 链路免除；kernel 借两遍法仅做数据定位（定位 ≠ 定形）。NonZero 家族路线分裂（non_zero 走 ACLNN OP_OUTSHAPE）——同名/同家族不构成判定依据 |
| MemSetV2 | ops-math/conversion/mem_set_v2 | 列表输出 | 正常 | 无需定形 | **反例**：DYNAMIC 输入输出但 kernel 无 shapeout 形参（无通道 = 非本范式的决定性判据） |
| Coordinates1DTo2D | ops-math/conversion/coordinates_1d_to_2d | 3 输出 | 正常（输出 shape 复制输入） | 无需定形 | **反例**：注册了 InferShapeRange ≠ 本范式，判定看维长来源 |
| DynamicStitch | ops-math/conversion/dynamic_stitch | 单输出 | 正常 | 无需定形 | **反例**：DYNAMIC 是输入列表（indices/x），输出 shape 由拼接规则推出 |
| ChunkCat | ops-math/conversion/chunk_cat | 单输出 | 正常 | 无需定形 | **反例**：DYNAMIC 在输入 x，y.shape 由列表 shape + attr 纯计算得出 |

> 本案例库源自内部算子库（ops-math / ops-nn / ops-cv / canndev），开源仓不随附这些实现；"位置"列仅保留溯源信息。
