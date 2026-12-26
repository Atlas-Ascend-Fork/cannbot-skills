# 卡片：L1 流式双缓冲、多 Tile 合并状态与跨规模双路径分发

## 触发信号

- `diagnose_profile.py` 已无 P0 结构空泡（`HEALTHY` / `TUNABLE`），但实测距离硬件流拷贝/Cube 天花板仍有 10%–35% 压榨空间；
- 或某项结构优化令长序列/大工作集提速 `≥20%`（乃至数倍），但短序列小幅回退（`>3%`）。

## 最小结构解法

1. **读带宽受限核：`2×64 KB` L1 流式双缓冲**：在 `512 KB` L1 内为流式消费的大输入开辟 `2×64 KB` ping-pong 槽位（`MTE2` 预取下一块与 `MTE1/Mmad` 消费当前块重叠），同时将跨 tile 热输入常驻 L1，避免重复触发 `GM→L1`。
2. **多 Tile 合并向量更新 + 单次 L0C Fixpipe**：当同一输出 tile 需跨多个内层 tile 累加且每块伴随一次向量规约/重标定时，将 **2 个相邻内层 tile 合并为单次向量状态更新**，并在片上 `L0C` 连续累加 2 块后再触发 **1 次 `Fixpipe`**，直接砍掉 `25%–50%` 的 Fixpipe 写回字节与跨核同步次数。
3. **跨规模分化禁止整包回退 → Host Tiling 双路径分发**：
   - 当某优化（如紧凑 mask 预扫描、大 tile 重排、L2 目标外层遍历）在长序列/大工作集获得 `≥20%` 收益但短序列因预扫描/启动固定税回退 `>3%` 时，**禁止整包回退丢弃长序列收益**；
   - 在 Host Tiling 按明确物理阈值（如 `headBytes ≥ 8 KB`、`workspaceBytes > L2` 或序列长阈值）分派双路径：大工作集走优化路径、小工作集走轻量直通路径，并全量复验双档精度与性能。

## 秒级实测探针（910B3 实测锚点）

- `references/probes/fixpipe_quant_l0c_accum_probe.asc`：多步 L0C 累加减少 Fixpipe 写回频次 **`1.80×–1.95×`**。
- `references/probes/cube_l0_double_buffer_probe.asc`：L0A/L0B/L0C 双缓冲重叠 **`1.60×`**。
