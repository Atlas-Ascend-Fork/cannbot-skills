# 测试报告：3510-to-920x 路线 CV11 分支（cv11-adaptation-patterns）在测试集 B 上的回测

测试方法：对测试集 B（24 算子）按 skill 流程静态推演（scan_cv_ratio.py 扫描 → Pattern 判定 → recipe 预测触点），与仓内实际适配代码逐项比对。实际代码在测试阶段才读取，训练阶段未使用。

## 一、总体结果

| 维度 | 结果 |
|---|---|
| Pattern 判定准确率 | 24/24（判定流程信号唯一） |
| 核型声明触点覆盖 | 24/24（skill 触点扫描能找全全部声明点） |
| 首版 skill 漏项 | 5 类（见第三节，已全部回填校准） |
| 9202 覆盖判定 | 17 个 DT+PR、7 个仅 DT（第二轮逐算子实测确认） |

## 一.2 第二轮回测（融合版 skill + 检视修复后）

对并入 `3510-to-920x` 的 CV11 分支（含检视 P2/P3 修复）复跑全量回测：

| 维度 | 结果 |
|---|---|
| Stage 0 判定 | 24/24 输出 `CV11_BRANCH=ACTIVE`（扫描器在 24 个算子均命中 1_2 声明） |
| 触点完整性（扫描器 decl vs 实际声明） | 首轮 23/24 → 发现扫描器 1 个新缺陷 → 修复后 **24/24** |
| Pattern 判定 | 24/24 与实际实现形态一致（按逐算子表统计；A变体/A(apt) 计入 A 家族，D+A变体 计入 D+A 家族）：A 家族×12（A×10、A变体×1、A(apt)×1）、B×7、C×0、D 家族×4（D×1、D+A×2、D+A变体×1）、E×1 |
| 9202 覆盖（铁律 C4） | 实测 7 个算子守卫仅判 9201（quant_compressor、mc2 系 5 个、mhc_pre）→ skill 判定 `COVERAGE=9201`；其余 17 个 `COVERAGE=9201+9202`；与实际代码逐算子一致 |
| host 配套预测 | 校准后的条件规则（存在 1:2 假设才改）与实际一致：rotate_quant/mhc_pre host 有核数校验，qbmm_v3 有 960 tiling/checker/GetAswWindowLen，mc2 系 host 仅平台门控（无核数假设、无需改） |

**第二轮回测发现并修复的缺陷**（scan_cv_ratio.py）：`classify()` 中 ASCENDC_TPL 快捷判 decl 分支未先查注释，导致注释行提到 `ASCENDC_TPL_MIX_AIC_1_1`（transpose_quant_batch_mat_mul_w8a8_tiling_key.h:39,42）被误标 `[decl]`。修复为注释优先：注释行永不为 decl。注释识别覆盖 `//` 整行/行尾、`/* ... */` 单行与跨行块注释；注释内信号统一标 `[comment]`，不参与 decl 判定。修复后全量 24/24 对齐。回归测试见 `scripts/tests/test_scan_cv_ratio.py`，覆盖字符串/字符字面量中的 `//`/`/*`、跨行块注释、行尾注释、`#define` 注释信号与 310/3003 守卫分类。

## 二、逐算子验证

| 算子 | 模式（预测=实际） | 核型改法实测 | host 配套实测 | 9202 覆盖 |
|---|---|---|---|---|
| conv3d_v2 | E | 共享 cpp DEFAULT 1_2(:170) + arch35 tilingkey AUTO | def.cpp:196-197 AddConfigByArch 复用 950 配置；api_tiling/base_tiling 920 门控 | DT+PR |
| quant_batch_matmul_v3 | B | apt_tiling_key QBMMV3_MIX_AIC_RATION define | **960 专属 host tiling（qbmm_streamk_tiling_960.cpp）+ checker_arch_9201 + GetAswWindowLen** | DT+PR |
| rotate_quant | A | rotate_quant.cpp:40-44 条件 DEFAULT | tiling 校验 aivNum==aicNum；aivNumRatio=1；l0BufferDiv=1；HIFLOAT4 仅 920 | DT+PR |
| transpose_quant_batch_mat_mul | B | TQBMM_MIX_AIC_KERNEL_TYPE define | asw_tiling 用 GetAswWindowLen(npuArch, aicNum) | DT+PR |
| matmul_emu_split_weight | A变体 | 共用 Blaze kernel + 条件 ARGS_SEL | host 5 处 920 分支 | DT+PR |
| sparse_flash_attention_grad | D+A | arch92 专属 + apt include 切换 | op_host/arch92 3 文件 | DT+PR |
| sparse_flash_mla | A | cpp:101 DEFAULT（9201\|\|9202）+ 模板 key :37 | host 1 处 | DT+PR |
| sparse_flash_mla_grad | D+A | arch92 + cpp:90 DEFAULT | op_host/arch92 | DT+PR |
| quant_sparse_flash_mla | A | cpp:61 DEFAULT | host 1 处 | DT+PR |
| mixed_quant_sparse_flash_mla | A | cpp:68 DEFAULT | host 2 处 + host arch92 1 文件 | DT+PR |
| quant_lightning_indexer_v2 | A | cpp:69 DEFAULT（9201\|\|9202） | host 1 处 | DT+PR |
| quant_flash_mla | A | cpp:113 DEFAULT（9201\|\|9202） | host 1 处 | DT+PR |
| quant_compressor | A | cpp:42 DEFAULT（**仅 9201**） | host 1 处 | 仅 DT |
| sparse_lightning_indexer_grad_kl_loss | A | cpp:78 DEFAULT（#elif 9201\|\|9202） | host 3 + arch92 3 | DT+PR |
| exp/flash_attention_score_grad | D | arch92 专属（9201\|\|9202） | op_host/arch92 5 文件 | DT+PR |
| exp/quant_block_sparse_attn | D+A变体 | **功能宏门控**（QBSA_ARCH_9102R1/ARCH92_FP8，arch_select.h 多守卫拼写）→ DEFAULT 1_1 ×2 | op_host/arch92 | DT+PR |
| grouped_matmul_finalize_routing | A(apt) | apt.cpp:220/229/258 DEFAULT | host 3 处 | DT+PR |
| quant_grouped_matmul_inplace_add | B | qgmm_inplace_add_tiling_key.h:85 | host 1 处 | DT+PR |
| allto_all_matmul | B | arch35 tiling key define（**仅 9201**） | host 5 处（平台门控） | 仅 DT |
| matmul_reduce_scatter_v2 | B | MMRS define（仅 9201） | host 7 处（**CCU 组网白名单仅 960dt**） | 仅 DT |
| allto_allv_grouped_mat_mul | A | cpp:42 DEFAULT（仅 9201） | host 1 处 | 仅 DT |
| grouped_mat_mul_allto_allv | A | cpp:39 DEFAULT（仅 9201） | host 2 处 | 仅 DT |
| allto_allv_quant_grouped_mat_mul | B | tiling key define + apt DEFAULT（仅 9201） | host 2 处 | 仅 DT |
| mhc_pre | B | arch35/mhc_pre_tiling_key.h define（仅 9201） | **host blockDim==aivBlockDim 校验（mhc_pre_tiling.cpp:615-619）** | 仅 DT |

## 三、首版 skill 漏项与校准（已回填）

1. **960 专属 host tiling / checker 文件模式**：`qbmm_streamk_tiling_960.cpp`（tiling data 布局复用 3510、按 NpuArch 注册调度）与 `*_checker_arch_9201.cpp`（per-arch dtype checker）。→ 已增补至 cv11-arch92-layout.md"host 侧 960 专属文件"节。
2. **host blockDim 一致性校验**：mhc_pre 920 分支要求 `aivBlockDim_ == blockDim_`。→ 已增补至 cv11-core-pairing-sync.md P2。
3. **binary config 复用注册**：`AddConfigByArch(DAV_9201/9202, aicoreConfigDav3510)` 直接复用 950 配置（conv3d_v2_def.cpp:196-197），非必须新建 config 目录。→ 已增补至 cv11-arch92-layout.md 与 checklist。
4. **AUTO 模式配套结构分支**：conv 系 kernel 类成员/工具类按架构增删（conv2d_v2_api_impl.h:133）、host 能力门控。→ 已增补至 cv11-adaptation-patterns.md Pattern E。
5. **功能宏门控变体**：exp/quant_block_sparse_attn 经 arch_select.h 以 5 种守卫拼写聚合特性宏再分支核型。→ 已增补至 Pattern A 变体。
6. **workspace 约定差异**：调度器切换（Blaze→CMCT）伴随 workspace 约定（rotate_quant.cpp:47）。→ 已增补 S5。
7. **mc2 通信面差异识别**：CCU 组网白名单仅 960dt（reduce_scatter_comm_algo_table.cpp:116,152），属主路线范围。→ 已在 S4 明确"转主路线"并给出识别锚点。

## 四、残余风险

1. 静态推演不能替代真机 Gate：同步 flag 路由、死锁、性能需 960 实机/仿真验证（skill Gate 3~5 强制）。
2. 仅 9201 覆盖的 7 个算子（mc2 系为主）在 960PR 上按当前代码会走 1:2 分支；skill 已要求显式标注 `COVERAGE` 并禁止盲目外推。
3. `ASCENDC_TPL_MIX_AIC_AUTO` 在框架层的最终解析未本地验证（conv2d/conv3d 结论基于仓内宏逻辑推断）。
