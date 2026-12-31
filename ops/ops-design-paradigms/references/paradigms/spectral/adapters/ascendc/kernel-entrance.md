<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral AscendC Kernel 入口设计

> 本文件描述入口职责、模板分发与发布顺序的设计；具体入口签名、宏与调用形态见 [example/rfft1d_package/op_kernel/](example/rfft1d_package/op_kernel/custom_rfft1d_arch35.cpp)。

## 1 入口职责

入口只做四件事：

1. 获取 TilingData（Host 下发的路径、因子、长度、分核、workspace/UB、norm 等）；
2. 按路径做编译期分发，选择对应模板实例；
3. 划分 user workspace：plan 区起始，计算区后移 `planAlignedBytes`；
4. 调用对应路径的执行流程（plan 生成/发布 + 计算）。

算法细节在模板内部，入口不写运行期算法分支。

## 2 模板分发设计

- 每个结构性路径对应一个编译期实例；Host 选择路径后，Kernel 通过编译期分支进入对应流程。
- 路径与实例一一对应；不存在“路径 A 的入口跑路径 B 的计算”。
- 纯参数差异（N、batch、norm、方向、因子）不新增实例，由 TilingData 传入。
- 每个路径的 Matmul 对象注册与初始化顺序按路径确认：FastDFT 先注册后初始化；CT/Bluestein 先初始化后注册；若目标框架顺序要求不同，以实际接口为准并写入设计文档。
- 若平台/接口只实现部分路径，入口只编译已支持实例，Host 对不支持路径返回错误。

## 3 plan 生成与发布设计

```text
[可选] 设备侧 plan 生成（若 plan 获取方式为设备生成）
  → 等待生成阶段全部完成
  → 全核 barrier 发布基础 plan
  → 重置/切换执行上下文
  → 进入计算
```

设计要点：

- **参与集**：需要全核发布时，所有 worker（包括未参与生成的核）都要到达 barrier；不参与计算的核也不能缺席。
- **Bluestein 追加发布**：`ctBeta` 在基础 plan 之后生成，使用独立的跨核标志/等待，不与基础 barrier 混用，避免重复全核同步。
- **plan 与计算分离**：plan 位于 user workspace 起始处并按对齐长度占位；计算区从其后的偏移开始。
- **plan 获取方式**：外部输入/Host 上传时，入口只做读取与一致性检查；设备生成时，入口负责生成、发布与上下文切换。

## 4 每核偏移与尾核设计

- 分核设计需明确每核 batch 区间（基数/尾数或等价描述），区间连续、完整、互不重叠。
- 常见两种设计：
  - **均分式**：`B=0` 不启动计算；`q=ceil(B/C)`、`full=B/q`、`rem=B%q`；前 `full` 核各 `q`，下一核 `rem`，其余核不计算；尾核用真实行数限制读写。
  - **基数+尾数式**：每核 `B/C` 加前 `B%C` 核各 1；按核号计算起点与数量。
- 所有偏移用 64 位计算，防止大 batch/大 n 溢出。
- 非活跃核：在需要全核同步的阶段到达 barrier；计算阶段不启动 Matmul，返回合法但不产生写入。

## 5 路径执行要点（设计）

| 路径 | 执行顺序 | 设计关注 |
|---|---|---|
| FastDFT | plan 准备/发布 → 构造单 Matmul（M=每核行数，N=输出列，K=n）→ 尾核限制行数 → 输出 | 系数矩阵布局、norm 折叠、输出只写有效列；R2C 有效列为 `2*(⌊n/2⌋+1)` |
| Cooley-Tukey | 初始化 → 注册三级 Matmul → 第一级 DFT → 中间重排/复数乘 → 中间级 DFT → 末级 DFT/尾部 → 输出 | 三级 plan 偏移、中间结果 ping-pong、复数乘/重排的同步、尾部截取 |
| Bluestein | 初始化/注册 CT 对象 → 生成并发布 `ctBeta` → 乘 alpha/补零 → 正向 CT → 乘 ctBeta → 反向 CT → 乘 conjBeta → 截取 | 独立 M/workspace、双平面布局、ctBeta 发布、输出截取 |
| STFT（扩展） | AIV 分帧/窗 → AIC DFT 矩阵乘 → AIV 窗/plan 乘与输出整理 | 分帧/窗与 Matmul 的工作区分离、跨引擎同步、onesided/normalized/return_complex |

## 6 入口自检

- [ ] 入口只做协议/分发/workspace 划分，算法在模板内；
- [ ] 每个 TilingKey 有对应模板实例，路径判据可达；
- [ ] plan 区与计算区不重叠，对齐长度与 Host 一致；
- [ ] plan 发布覆盖所有需要参与同步的核；Bluestein 追加发布独立；
- [ ] 每核区间连续、完整、不重叠；尾核/非活跃核有保护；
- [ ] 不支持路径返回明确错误，不静默降级。
