# 参考资料：MIX CV 1:2 → 1:1 适配检查单

Stage 6 收尾核对。逐条勾选，全部满足才允许 `[GATE-6] CV11=VERIFIED`。

## 一、判定与声明

- [ ] 已按 cv11-adaptation-patterns.md 判定模式（A~E），记录在 `migration_plan.md` 的 CV11 小节
- [ ] 所有 `KERNEL_TYPE_MIX_AIC_1_2` 声明点（DEFAULT / KERNEL_TASK_TYPE / TPL_SEL / 宏）均在 920 分支覆盖为 `MIX_AIC_1_1`；`rg "MIX_AIC_1_2" <op>/op_kernel` 逐条归类（声明/注释/910B/310 分支）
- [ ] `__CCE_AICORE__ == 220`（910B）、`3003/3113`（310 系列）分支未被误改
- [ ] 无条件 1_1 key（950 CV 1:1 场景）未被当作适配点改动

## 二、核数与配对

- [ ] host 核数经 PlatformAscendC 接口获取；920 分支 AIV 数与 AIC 数对齐（或按 1:1 语义重算）
- [ ] 平台校验分支：920 校验 `aivNum==aicNum`，3510 校验 `aivNum==aicNum*2`
- [ ] 任务起点/步长公式中"每 AIC 的 AIV 数（×2）"按架构分支
- [ ] 同步 flag（SetFlag/WaitFlag/CrossCore*、VEC0/VEC1 组、flag id 偏移）逐条按 1:1 配对推演
- [ ] fixpipe subBlockId / L0 路由无 1:2 残留假设
- [ ] workspace 槽位数随核数核对

## 三、调度与 tiling

- [ ] 调度器选择按架构分支（Blaze/CMCT、ASW/resplit）
- [ ] 架构相关调度参数由 host 计算、经 tiling data 下发（GetAswWindowLen、aivNumRatio、usedCoreNum 等）
- [ ] tiling data 新增字段：host 写入 / kernel 消费 / UT 断言三处齐全
- [ ] tiling key 位宽未溢出；Pattern B 下 tilingKey 数值与 3510 保持一致

## 四、架构守卫与覆盖

- [ ] 条件宏同时覆盖 9201 与 9202（或明确标注 `9202=NEEDS_EVIDENCE`）
- [ ] 宏别名（__DAV_920R1__/__DAV_920R2__）按需双写
- [ ] host 侧 `GetCurNpuArch() == Ops::Base::DAV_9201/DAV_9202` 判定与 kernel 侧 `__NPU_ARCH__` 一致
- [ ] 3510 编译路径零改动（diff 仅出现在 920 分支内）
- [ ] config/ascend960dt、ascend960pr 配置齐备（或经 `AddConfigByArch(DAV_9201/9202, aicoreConfig950)` 复用 950 配置，conv3d_v2 样板）
- [ ] host 侧 960 专属 tiling/checker 文件按需新建并按 NpuArch 注册（qbmm_streamk_tiling_960.cpp、*_checker_arch_9201.cpp 样板）
- [ ] 9202 扩展已论证：条件从 9201 扩到 9201||9202 前，确认无 9202 专属差异（mc2 通信组网等仅 960dt 生效的差异不得盲目外推）

## 五、验证

- [ ] ascend960dt、ascend960pr（若宣称支持）双构建通过
- [ ] 精度用例覆盖：默认路径 + 触发新调度/新配对的边界 shape（大 K、tile 边界、单核）
- [ ] 性能 A/B：同 case 下 950(1:2) vs 960(1:1)，AIV 利用率与核间等待无异常
- [ ] UT：920 分支核数/比例/调度字段断言齐备
- [ ] 回退方案：还原所有 `#if 9201/9202` 分支即回到 950-only 状态

## 六、编译前静态检查（新增，实测高性价比）

- [ ] 对改动目录 grep `__CCE_AICORE__ == 310` / `!= 310`：全部扩为含 `== 920` / `!= 920`（950=310，960=920，见 Pattern F）
- [ ] 对复用 arch35 的实现 grep `__NPU_ARCH__ == 3510`：按需扩为 `|| 9201 || 9202`，避免链接期 undefined symbol
- [ ] `GetTaskRatio() >= 2`、`GetBlockNum() * 2`、`aivNum == aicNum * 2` 等 1:2 假设全部加 9201/9202 分支（1:1 时 AIV 空间 = AIC 数）
- [ ] `AddConfig("ascend960pr")` 与 `ascend960dt` 成对出现；若 shared 头存在 `constexpr asc_get_vf_len()`，先确认 9202 可编译，否则明确 `COVERAGE=9201`
- [ ] 快速冒烟：生成 `*_tmp_aic_*.mk` 后只编译一个 tiling-key target 验证宏展开；全量 `build.sh --ops=<op> --soc=ascend960dt/pr` 在 tiling 变体多时可能极慢

## 七、第三方依赖（新增，实测）

- [ ] 算子是否依赖 `third_party/catlass` / `third_party/ops-tensor`（Blaze/tensor_api）的 A5 路径
- [ ] 依赖方是否存在 `__NPU_ARCH__ == 3510` 未覆盖 920 的常量/函数（CFG_ROW_MAJOR_UB、asc_copy_gm2ub_align 等）
- [ ] mx/fp8/fp4 实例化在 920 上是否触发“scalar float type semantics not supported”
- [ ] 上述任一命中且 9201 本身受阻：标注 `CV11=BLOCKED COVERAGE=NONE BLOCK_REASON=NEEDS_THIRD_PARTY`，或在 PR 中排除该算子的 960 注册；不得标成 `COVERAGE=9201`
