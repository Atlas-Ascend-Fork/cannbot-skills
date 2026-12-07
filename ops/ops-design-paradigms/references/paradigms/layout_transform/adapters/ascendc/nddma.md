# NDDMA 搬运接口

> **层级**：AscendC 语言适配层（adapters/ascendc/）。`DataCopy<T, dim, config>` 的多维模板重载，利用多维 stride 在单次调用中完成跨步/重复/转置读取。仅替代 CopyIn（GM→UB），CopyOut 仍走 DataCopyPad（[datacopy-pad.md](datacopy-pad.md)）。跨范式公共规则见 [../../../common/nddma-rules.md](../../../common/nddma-rules.md)。
>
> 通用层的路径代号 NDDMA 对应本文接口；能力真值见 [capability-mapping.md](capability-mapping.md)（`TRANSFER_MAX_DIMS` = 5、`CAP_ZERO_STRIDE_REREAD` = true）。

## 1 数据结构

### 1.1 NdDmaLoopInfo — 每维搬运信息

```cpp
template <uint8_t dim>            // dim ∈ [1, 5]
struct NdDmaLoopInfo {
    uint64_t loopSrcStride[dim];  // 源 stride，元素个数，范围 [0, 2^40)
    uint32_t loopDstStride[dim];  // 目的 stride，元素个数，范围 [0, 2^20)
    uint32_t loopSize[dim];       // 每维处理元素数（不含 padding），范围 [0, 2^20)
    uint8_t  loopLpSize[dim];     // 左 padding，元素个数
    uint8_t  loopRpSize[dim];     // 右 padding，元素个数
};
```

> ⚠️ **全部参数单位是元素个数，不是字节**，与 DataCopyPad 相反。数组索引 0 对应最内层维度。

**栈容量 = 5 维**（dim0 ~ dim4），硬件固定约束，不随切分轴变化。切分仅影响入栈轴数：ubAxis 决定 UB 内有哪些轴，这些轴按 ΔinOffset 升序入栈，占满或部分占用 5 层栈空间；超出栈容量的轴用 for 循环驱动。

### 1.2 NdDmaParams — 搬运参数 + 填充值

```cpp
template <typename T, uint8_t dim>
struct NdDmaParams {
    NdDmaLoopInfo<dim> loopInfo;
    T constantValue;  // padding 填充值（未使能 NearestValueMode 时生效），b64 时填 0
};
```

### 1.3 NdDmaConfig — 搬运配置（模板参数，可选）

```cpp
struct NdDmaConfig {
    static constexpr uint16_t unsetPad = 0xffff;
    bool isNearestValueMode = false;   // true: padding 取最近值; false: 用 constantValue
    uint16_t loopLpSize = unsetPad;    // 全局左 padding，!= unsetPad 时覆盖 NdDmaLoopInfo::loopLpSize
    uint16_t loopRpSize = unsetPad;    // 全局右 padding，同上
    bool ascOptimize = false;          // 预留
};
```

> `isNearestValueMode`：b64 时**必须为 false**。`loopLpSize`/`loopRpSize` 设为 `unsetPad` 时，按维度级的 `NdDmaLoopInfo::loopLpSize/RpSize` 生效。

## 2 调用模板

```cpp
// ① 刷新 NDDMA Cache（多核场景必调，单核也建议保留）
NdDmaDci();

// ② 组装参数
NdDmaParams<T, dim> params{loopInfo, constantValue};

// ③ 搬入
DataCopy<T, dim>(ubLocal, xGm_[inOff], params);               // 默认 config
DataCopy<T, dim, myConfig>(ubLocal, xGm_[inOff], params);     // 自定义 config
```

> `DataCopy<T, dim>` 完整签名：`template <typename T, uint8_t dim, const NdDmaConfig& config = kDefaultNdDmaConfig>`。每个变化轴占独立一层，各自填 `loopSrcStride`。

## 3 典型场景

### 3.1 Broadcast — srcStride=0 实现回退重读

```cpp
// [1, K] → [N, K]: 读 ubFactor 个元素，重复 N 次
NdDmaLoopInfo<2> loopInfo{};
loopInfo.loopSrcStride[0] = 1;            // 逐元素前进
loopInfo.loopSrcStride[1] = 0;            // 外层 stride=0 → 回原地址重读
loopInfo.loopDstStride[0] = 1;            // UB 逐元素写
loopInfo.loopDstStride[1] = ubFactor;     // UB 跳过一份
loopInfo.loopSize[0]      = ubFactor;     // 连续读 ubFactor 个
loopInfo.loopSize[1]      = N;            // 重复 N 次
NdDmaParams<T, 2> params{loopInfo, 0};
DataCopy<T, 2>(ubLocal, xGm_[inOff], params);
```

### 3.2 尾轴跳读 — 最内层 stride > 1

```cpp
// stride = 2: 读 c₀, 跳 c₁, 读 c₂, ...
NdDmaLoopInfo<1> loopInfo{};
loopInfo.loopSrcStride[0] = 2;
loopInfo.loopDstStride[0] = 1;
loopInfo.loopSize[0]      = ubFactor;
NdDmaParams<T, 1> params{loopInfo, 0};
DataCopy<T, 1>(ubLocal, xGm_[inOff], params);
```

### 3.3 尾轴转置 — 多维 stride 一步完成

```cpp
// [H, W] → [W, H]: 沿 H 读一列（跳 W），迭代 W 列
NdDmaLoopInfo<2> loopInfo{};
loopInfo.loopSrcStride[0] = W;            // inner: 沿 H 方向跳 W
loopInfo.loopSrcStride[1] = 1;            // outer: 步进 1 到下一列
loopInfo.loopDstStride[0] = 1;            // UB inner: 逐元素写
loopInfo.loopDstStride[1] = H;            // UB outer: 跳过 H 个
loopInfo.loopSize[0]      = H;            // 每列 H 个元素
loopInfo.loopSize[1]      = W;            // W 列
NdDmaParams<T, 2> params{loopInfo, 0};
DataCopy<T, 2>(ubLocal, xGm_[inOff], params);
```

### 3.4 多行 × 重复（3D）

```cpp
// ubFactor 行，每行重复 k 次
NdDmaLoopInfo<3> loopInfo{};
loopInfo.loopSrcStride[0] = 1;            // 逐元素前进
loopInfo.loopSrcStride[1] = 0;            // 回退重读当前行
loopInfo.loopSrcStride[2] = blockLen;     // 前进到下一输入行
loopInfo.loopDstStride[0] = 1;            // UB inner: 逐元素写
loopInfo.loopDstStride[1] = blockLen;     // UB mid: 跳到下一份
loopInfo.loopDstStride[2] = blockLen * k; // UB outer: 跳过 k 份
loopInfo.loopSize[0]      = blockLen;
loopInfo.loopSize[1]      = k;
loopInfo.loopSize[2]      = ubFactor;
NdDmaParams<T, 3> params{loopInfo, 0};
DataCopy<T, 3>(ubLocal, xGm_[inOff], params);
```

## 4 约束

| # | 约束 | 说明 |
|---|------|------|
| 1 | stride / size 单位 = **元素个数** | 不加 `× sizeof(T)`，与 DataCopyPad 相反 |
| 2 | `loopSrcStride` 范围 `[0, 2^40)` | uint64_t，**不支持负 stride**，0 = 回退重读 |
| 3 | `loopDstStride` 范围 `[0, 2^20)` | uint32_t |
| 4 | `loopSize` 范围 `[0, 2^20)` | uint32_t，不含 padding |
| 5 | dim ∈ [1, 5] | 变化轴 > 5 → 手工 for 循环驱动多次 NDDMA |
| 6 | `NdDmaDci()` 必须在 DataCopy 前 | 漏调 → 多核场景读到过期 cache（NDDMA Cache 32KB） |
| 7 | 末 block **必须覆写**外层 loopSize | 忘写 → 内存越界 |
| 8 | dtype 仅支持 b8/b16/b32/b64 | b64 时 `isNearestValueMode=false`, `constantValue=0` |
| 9 | 总地址宽度 ≤ 40 位（1TB） | `Σ (loopLpSize + loopSize + loopRpSize - 1) × srcStride ≤ 2^40` |
| 10 | dstStride 升序时循环间地址不可重叠 | 不同循环的地址空间不能交织 |
| 11 | 数据通路 GM → VECIN | CopyOut 不支持，仍走 DataCopyPad |
