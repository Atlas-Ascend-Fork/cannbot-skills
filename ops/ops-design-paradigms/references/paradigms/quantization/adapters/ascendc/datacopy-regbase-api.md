# LoadAlign / StoreAlign RegBase API 参考

> **来源**：[连续对齐搬入](https://www.hiascend.com/document/detail/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0319.html) | [连续对齐搬出](https://www.hiascend.com/document/detail/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0320.html)
>
> **关联**：LoadAlign / StoreAlign 速查与 UnAlign 配对约束另见 [../../../common/vf-programming-rules.md](../../../common/vf-programming-rules.md) §2。

---

## §1 LoadAlign 函数签名

```cpp
// 单搬入 POST_MODE_NORMAL
template <typename T = DefaultType, LoadDist dist = LoadDist::DIST_NORM, typename U>
__simd_callee__ inline void LoadAlign(U& dstReg, __ubuf__ T* srcAddr);

// 单搬入 POST_MODE_UPDATE
template <typename T = DefaultType, PostLiteral postMode, LoadDist dist = LoadDist::DIST_NORM, typename U>
__simd_callee__ inline void LoadAlign(U& dstReg, __ubuf__ T*& srcAddr, int32_t postUpdateStride);

// 单搬入 使用 AddrReg 偏移
template <typename T = DefaultType, LoadDist dist = LoadDist::DIST_NORM, typename U>
__simd_callee__ inline void LoadAlign(U& dstReg, __ubuf__ T* srcAddr, AddrReg offset);

// 双搬入 POST_MODE_NORMAL
template <typename T = DefaultType, LoadDist dist, typename U>
__simd_callee__ inline void LoadAlign(U& dstReg0, U& dstReg1, __ubuf__ T* srcAddr);

// 双搬入 POST_MODE_UPDATE
template <typename T = DefaultType, PostLiteral postMode, LoadDist dist, typename U>
__simd_callee__ inline void LoadAlign(U& dstReg0, U& dstReg1, __ubuf__ T*& srcAddr, int32_t postUpdateStride);

// 双搬入 使用 AddrReg 偏移
template <typename T = DefaultType, LoadDist dist, typename U>
__simd_callee__ inline void LoadAlign(U& dstReg0, U& dstReg1, __ubuf__ T* srcAddr, AddrReg offset);
```

- `T`：UB 上操作数数据类型（b8/b16/b32/b64）
- `dist`：LoadDist 模板参数，控制搬运模式
- `U`：RegTensor 类型，编译器自动推导

---

## §2 LoadDist 参数（单搬入模式）

| LoadDist | 含义 | 对齐约束(Byte) |
|----------|------|:--------------:|
| `DIST_NORM` | 正常模式，搬运 VL 数据 | 32 |
| `DIST_BRC_B8` | 搬运 1 个 b8 元素，Broadcast 到所有位置 | 1 |
| `DIST_BRC_B16` | 搬运 1 个 b16 元素，Broadcast 到所有位置 | 2 |
| `DIST_BRC_B32` | 搬运 1 个 b32 元素，Broadcast 到所有位置 | 4 |
| `DIST_US_B8` | 2 倍上采样，加载 VL/2 个 b8 数据，每个元素重复两次 | min(32, VL/2) |
| `DIST_US_B16` | 2 倍上采样，加载 VL/2 个 b16 数据，每个元素重复两次 | min(32, VL/2) |
| `DIST_DS_B8` | 2 倍下采样，加载 2×VL 个 b8 数据，每隔一个保留 | 32 |
| `DIST_DS_B16` | 2 倍下采样，加载 2×VL 个 b16 数据，每隔一个保留 | 32 |
| `DIST_UNPACK_B8` | 解压缩：u8 加载 VL/2 → unpack 到 u16 VL，中间补 0 | min(32, VL/2) |
| `DIST_UNPACK_B16` | 解压缩：u16 加载 VL/2 → unpack 到 u32 VL，中间补 0 | min(32, VL/2) |
| `DIST_UNPACK_B32` | 解压缩：u32 加载 VL/2 → unpack 到 u64 VL，中间补 0 | min(32, VL/2) |
| `DIST_UNPACK4_B8` | 解压缩：u8 加载 VL/4 → unpack 到 u32 VL，中间补 0 | min(32, VL/4) |
| `DIST_BLK` | 读取一个 DataBlock（32B），广播到 VL | 32 |
| `DIST_E2B_B16` | 加载 (VL/DataBlock)B，每个 b16 元素广播到一个 DataBlock（32B） | VL/16 |
| `DIST_E2B_B32` | 加载 (VL/DataBlock)B，每个 b32 元素广播到一个 DataBlock（32B） | VL/8 |

---

## §3 LoadDist 参数（双搬入模式）

| LoadDist | 含义 | 对齐约束(Byte) |
|----------|------|:--------------:|
| `DIST_DINTLV_B8` | 交错搬运：2×VL b8 数据，偶数索引→dstReg0，奇数索引→dstReg1 | 32 |
| `DIST_DINTLV_B16` | 交错搬运：2×VL b16 数据，偶数索引→dstReg0，奇数索引→dstReg1 | 32 |
| `DIST_DINTLV_B32` | 交错搬运：2×VL b32 数据，偶数索引→dstReg0，奇数索引→dstReg1 | 32 |

---

## §4 StoreAlign 函数签名

```cpp
// 单搬出 POST_MODE_NORMAL
template <typename T = DefaultType, StoreDist dist = StoreDist::DIST_NORM, typename U>
__simd_callee__ inline void StoreAlign(__ubuf__ T* dstAddr, U& srcReg, MaskReg& mask);

// 单搬出 POST_MODE_UPDATE
template <typename T = DefaultType, PostLiteral postMode, StoreDist dist = StoreDist::DIST_NORM, typename U>
__simd_callee__ inline void StoreAlign(__ubuf__ T*& dstAddr, U& srcReg, int32_t postUpdateStride, MaskReg& mask);

// 单搬出 使用 AddrReg 偏移
template <typename T = DefaultType, StoreDist dist = StoreDist::DIST_NORM, typename U>
__simd_callee__ inline void StoreAlign(__ubuf__ T* dstAddr, U& srcReg, AddrReg offset, MaskReg& mask);

// 双搬出 POST_MODE_NORMAL
template <typename T = DefaultType, StoreDist dist, typename U>
__simd_callee__ inline void StoreAlign(__ubuf__ T* dstAddr, U& srcReg0, U& srcReg1, MaskReg& mask);

// 双搬出 使用 AddrReg 偏移
template <typename T = DefaultType, StoreDist dist, typename U>
__simd_callee__ inline void StoreAlign(__ubuf__ T* dstAddr, U& srcReg0, U& srcReg1, AddrReg offset, MaskReg& mask);
```

- `T`：UB 上操作数数据类型（b8/b16/b32/b64）
- `dist`：StoreDist 模板参数，控制搬运模式
- `U`：RegTensor 类型，编译器自动推导

---

## §5 StoreDist 参数（单搬出模式）

| StoreDist | 含义 | 对齐约束(Byte) |
|-----------|------|:--------------:|
| `DIST_NORM` | 正常模式，搬运 VL 数据，数据类型由模板 T 确定 | 32 |
| `DIST_NORM_B8` | 正常模式，搬运 VL 个 b8 数据 | 32 |
| `DIST_NORM_B16` | 正常模式，搬运 VL 个 b16 数据 | 32 |
| `DIST_NORM_B32` | 正常模式，搬运 VL 个 b32 数据 | 32 |
| `DIST_FIRST_ELEMENT_B8` | 忽略 mask，只搬出 src 第一个 b8 元素 | 1 |
| `DIST_FIRST_ELEMENT_B16` | 忽略 mask，只搬出 src 第一个 b16 元素 | 2 |
| `DIST_FIRST_ELEMENT_B32` | 忽略 mask，只搬出 src 第一个 b32 元素 | 4 |
| `DIST_PACK_B16` | 压缩模式：根据 mask，将有效元素的**低半部分** bit 连续存储 | min(32, VL/2) |
| `DIST_PACK_B32` | 压缩模式：根据 mask，将有效元素的**低半部分** bit 连续存储 | min(32, VL/2) |
| `DIST_PACK_B64` | 压缩模式：根据 mask，将有效元素的**低半部分** bit 连续存储 | min(32, VL/2) |
| `DIST_PACK4_B32` | 压缩模式：根据 mask，将有效元素的**低 8bit**（四分之一）连续存储 | min(32, VL/4) |

---

## §6 StoreDist 参数（双搬出模式）

| StoreDist | 含义 | 对齐约束(Byte) |
|-----------|------|:--------------:|
| `DIST_INTLV_B8` | 交错搬出：src0 和 src1 元素交错写入 dst，dst 长度 = VL×2 | 32 |
| `DIST_INTLV_B16` | 交错搬出：src0 和 src1 元素交错写入 dst，dst 长度 = VL×2 | 32 |
| `DIST_INTLV_B32` | 交错搬出：src0 和 src1 元素交错写入 dst，dst 长度 = VL×2 | 32 |

---

## §7 约束

- b64 数据类型只支持 `DIST_NORM` 模式（LoadDist 和 StoreDist 均如此）

---

## §8 代码示例

### 8.1 单搬入/单搬出 POST_MODE_NORMAL

```cpp
AscendC::Reg::RegTensor<T> dstReg;
AscendC::Reg::MaskReg mask;
for (uint16_t i = 0; i < repeatTimes; ++i) {
    mask = AscendC::Reg::UpdateMask<T>(dstSize);
    AscendC::Reg::LoadAlign(dstReg, srcAddr + i * oneRepeatSize);
    AscendC::Reg::StoreAlign(dstAddr + i * oneRepeatSize, dstReg, mask);
}
```

### 8.2 单搬入/单搬出 POST_MODE_UPDATE

```cpp
AscendC::Reg::RegTensor<T> dstReg;
AscendC::Reg::MaskReg mask;
for (uint16_t i = 0; i < repeatTimes; ++i) {
    mask = AscendC::Reg::UpdateMask<T>(dstSize);
    AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
        dstReg, srcAddr, oneRepeatSize);
    AscendC::Reg::StoreAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
        dstAddr, dstReg, oneRepeatSize, mask);
}
```

### 8.3 使用 AddrReg 偏移

```cpp
AscendC::Reg::RegTensor<T> dstReg;
AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<T>();
AscendC::Reg::AddrReg aReg;
for (uint16_t i = 0; i < repeatTimes; ++i) {
    aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
    AscendC::Reg::LoadAlign(dstReg, srcAddr, aReg);
    AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
}
```

### 8.4 双搬入/双搬出

```cpp
AscendC::Reg::RegTensor<T> srcReg0;
AscendC::Reg::RegTensor<T> srcReg1;
AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
for (uint16_t i = 0; i < repeatTimes; ++i) {
    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_DINTLV_B8>(
        srcReg0, srcReg1, srcAddr + i * oneRepeatSize);
    AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_INTLV_B8>(
        dstAddr + i * oneRepeatSize, srcReg0, srcReg1, mask);
}
```
