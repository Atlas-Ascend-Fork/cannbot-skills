# Kirin 架构范围与代际隔离

> 硬件规格（核数、L1/L0/UB/BT 容量、Cube/Vec 宽度、`arch-token`、`DtypeMKN` 等）以 `npu-arch` skill 的 `npu-arch/references/npu-hardware-params.md` 为唯一真源，本库不重复维护参数表。

## 1. 本库覆盖代际与目录命名

| 代际目录 | NpuArch | SocVersion |
|---------|---------|-----------|
| `dav3003` | `DAV_3003` | `KirinX90` |
| `dav3113` | `DAV_3113` | `Kirin9030` |

统一使用四位 `davXXXX` 作为代际目录与 `npu_arch` 标识。

## 2. 经验跨代复用边界

1. **Cube 数据流按代组隔离**：`dav3003`/`dav3113`（含 L0A/L0B/L0C）的数据流与 Tiling 逻辑以目标代际实测为准，跨代复用时须重新取证。
2. **资源与核数动态查询**：L1/L0/核数须通过 `PlatformAscendC` 在运行期查询，禁止硬编码。
3. **向量策略按目标代际适配**：`dav3003`/`dav3113` 向量宽度为 128B，展开倍数、repeat 与对齐粒度须按目标代际重评。
4. **不将云端经验直接当 Kirin 实测结论**：Kirin 全系无 L2、耦合核心且无 SIMT，云端（910B/950）经验仅可借用通用思路并在目标 SoC 独立取证。
5. **如实标注实测覆盖范围**：查无目标代际实测证据时记录 `architecture_reference_gap`，不将单代际结果未经验证地推广到其余代际。
