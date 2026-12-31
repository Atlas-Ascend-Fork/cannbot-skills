<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 验证模型

## 1 独立 golden

1. **首选 oracle**：`torch.fft.rfft` / `torch.fft.irfft` / `torch.fft.fft` / `torch.fft.ifft`，按目标接口的 norm 与方向映射。
2. 复数输出以 `torch.view_as_real` 对照实虚交错布局；C2R 输出取实数。
3. 不允许把 kernel 的算法端口当作唯一 oracle；若为分阶段调试需要一个算法端口，它必须与 `torch.fft` 做独立对拍，并在设计文档中声明边界。
4. 调试用算法端口或临时脚本不是范式契约；验收 golden 必须由目标接口独立生成。

## 2 精度口径

- 首批 FP32：输入/输出/plan 生成均为 FP32；容差按目标接口的复数模或实虚分量分别给出。
- R2C/C2R：分别验证实部、虚部与复数模；逆变换再验证与原始输入的差异。
- 特殊值：`0` 输入的频谱应为 `0`；`±Inf/NaN` 按目标接口语义处理并显式记录；近似零值可按接口约定置零（需在设计中写明阈值与依据）。
- 归一化：`norm=1/2/3` 分别与 PyTorch 的 `backward/forward/ortho` 对齐。

## 3 边界用例矩阵

| 类别 | 用例 | 目的 |
|---|---|---|
| 长度边界 | `n=1`、奇数、`n=2` 的幂、非 2 的幂 | 路径选择与尾块 |
| 路径分界 | FastDFT 上限内外、小长度 CT 白名单内外 | 路由与阈值 |
| 因子 | 可分解、不可分解、大质数、`n>4096` 的质数、奇数末级 radix（如 `17^3`） | CT / Bluestein / 尾部截取 |
| Bluestein | 内部 M 边界、`M=pow2` 回退、`large` 分支 | chirp-z 与 workspace |
| batch | `B=1`、大 batch、尾核 `rem>0`、`B=0` | 分核与空任务 |
| norm | 1/2/3 各路径覆盖 | 归一化折叠 |
| 对齐 | 非 32B 对齐长度、非 16/64 倍数 | padding 与非对齐搬运 |
| 布局 | 实虚交错/分平面输出 | 输出契约 |
| STFT（扩展） | `win_length<nfft` 居中补零、`onesided`、`normalized`、`return_complex`、多帧/多 batch | 组合形态边界 |
| plan 获取方式 | 外部 plan / Host 上传 / 设备生成 | 布局、对齐与发布一致性 |
| 数值 | 全零、常量、随机、NaN/Inf、大动态范围 | 数值健康 |
| 内存 | 输出 shape、workspace 越界检查、plan 长度 | 资源边界 |

具体 shape 与用例集合由目标接口和规格决定；本矩阵是设计检查清单，不替代算子级测试集。

## 4 验证义务

1. 每个算法路径的阈值与因子候选必须在目标设备与目标 shape 上标定，设计中给出的数值是初始取值。
2. 引用 `待验证`/待确认能力谓词或运行时平台事实（如混合 VF 的 `THREAD_MAX` 上限、混合 SIMT 可用 UB 预算、跨核同步参与集）的结论必须写出验证义务，不得当作已验证事实；静态文档上限与运行时查询值需分别标注。
3. 精度容差按 dtype 与 norm 分别定义；未给出容差的组合不能进入验收。
4. 输出 shape、实虚布局、NaN/Inf 行为必须与接口契约逐项对齐。
5. 具体算子的验收与运行数据不在范式内记录。

## 5 设计自检

- [ ] 场景判定命中本范式；DCT/NTT 等未覆盖语义不按本范式展开（STFT 按组合形态覆盖）。
- [ ] 路径选择有明确判据（FastDFT / CT / Bluestein），阈值标注为待标定。
- [ ] batch 展平、因子分解、M 搜索、输出 shape 与对齐规则一致。
- [ ] 多核区间连续、互不重叠、完整覆盖；尾核与空任务有明确处理。
- [ ] UB 预算与 workspace 公式同源，plan 对齐与临时区复用一致。
- [ ] plan 发布、阶段间依赖、Cube↔Vector 同步点可追溯。
- [ ] golden 独立于 kernel 实现；容差与边界用例覆盖 norm/方向/布局。
