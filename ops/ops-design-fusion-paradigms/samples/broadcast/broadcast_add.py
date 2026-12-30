# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Broadcast add (A + B = C): 用 numpy 在 CPU 上模拟 Ascend C 算子的执行结构 (BroadcastAdd IR 形式).

NPU 概念 -> 本模拟的映射:
    GM  (Global Memory, 设备全局内存) -> 输入/输出所在的 numpy 大数组, 生命周期跨 tile
    UB  (Unified Buffer, 片上统一缓冲) -> 按 tiling 切出的 tile 级 numpy 小数组
    DataCopy / DataCopyPad (GM<->UB)  -> data_copy_gm_to_ub / data_copy_ub_to_gm (切片搬运写法
                                          ub = x[tuple(slices)] / y[tuple(slices)] = ub...;
                                          广播搬入在 broadcast_to 视图上切片, 前置 nddma_dci)
    Add (逐元素加)                    -> vf_add(ub_dst, ub_src0, ub_src1): c = a + b, 生效元素数
                                          由切片表达 (count 模式 mask: x[:n] 参与计算);
                                          支持 dst 与 src1 地址重叠 (in-place 加)
    Cast (精度转换)                   -> vf_cast(ub_dst, ub_src): x.astype(dtype), 降精度 RN;
                                          不可 in-place (16bit/32bit 字节量不同)
    UB buffer 声明/申请               -> ub_buffer_spec(dtype) 声明驱动 tiling 预算;
                                          init_buffer (@kernel) 申请 (每核一份, db 第一维槽位)
    @host/@kernel (侧别标记)          -> @host = 预处理/tiling 计算; @kernel = init_buffer/
                                          simulate_kernel (buffer 初始化、搬入/计算/搬出)

IR 结构 (rule.md §1.1, 对照 reduce_sum_ar_group_block_r_ub_a_db.py):
    @host preprocess            # 归一化输入、推导 pattern、补轴/去轴/合轴 (模块级)
    @host broadcast_add(a, b, c)# host 入口: 校验输出 c + 构造 IR + 启动 simulate_kernel
                                  (c 为调用方分配的输出张量, 结果原地写入)
    class BroadcastAdd
    ├─ TilingData                   # 切分参数 (嵌套 dataclass, 只读下发)
    ├─ __init__                 # 构造期: 预处理 + compute_tiling (不碰数据)
    ├─ compute_tiling   @host   # 两级 tiling: 核切 A1 (按核数) + UB 切 A3 (从右往左)
    ├─ init_buffer      @kernel # UB 申请 (InitBuffer, 每核一份)
    ├─ tile_box / tile_range    # kernel 侧地址计算 (tile_box(t, j): block tile + UB 段
                                  二元寻址; 执行期读 TilingData 现算, 不预存)
    └─ simulate_kernel          @kernel # 执行期入口: 合并视图绑定 + 按核派发
         └─ _on_core             # 单核执行体: 每核 UB 申请 + block tile x UB 段双层循环
                                   连续分块 DB 三段流水
                                   (GM 输出由调用方分配, 各核共享写入;
                                   data_copy_gm_to_ub/data_copy_ub_to_gm 搬运 + vf_add/vf_cast 计算)

kernel 三段式 (以 ub tile 为粒度循环, 一条语句 = 一个 API):
    搬入: GM --切片搬运--> UB    (全 'A' 连续 DataCopy; 含 'B' 轴 NDDMA 随路广播)
    计算: UB --Add/Cast--> UB   (fp16 为 cast 升 fp32 -> add -> cast 降 fp16, 平铺)
    搬出: UB --切片搬运--> GM

tiling (两级切分, 在合并坐标系上; 场景约束: 核切分轴在 UB 切分轴左侧或同轴, b <= d):
    核切分轴从左往右判 (轴乘积累乘, 第一根使 前缀 x 轴长 > 核数 的轴; 其左侧各轴
    全量枚举, 左侧乘积 <= 核数, == 不停继续; 整形乘积始终 <= 核数时退化为尾轴),
    优先满足核切分: 目标块数 T = ceil(核数/左侧乘积) (左侧枚举 + T 块凑满核数),
    因子分解核切分轴 = (block_outer-1) x block_inner + block_tail
    (block_inner = ceil(轴长/T), 块宽受 UB 预算封顶, 封顶后每核多块由大小核均衡
    兜底); UB 切分轴从右往左判 (行宽从 block_inner 起逐轴累乘, 放不下的轴即切分
    轴, 在核切分轴右侧搜索, 不固定轴号), 因子分解 = (ub_outer-1) x ub_inner +
    ub_tail; 右侧全放得下 (含合并后 rank=1 的同形/纯逐元素) 时单核处理
    (block_dim = 1, 不再分核): UB 切分轴与核切分轴同轴 (d = b), 核切块内整块
    一段 (ub_inner = block_inner, box = 块 x 右侧全量, 连续段 = 整块); t 枚举 (左侧轴坐标, 核切分轴块, 中间轴坐标) (中间轴 = 两切分
    轴之间的轴, 变化最快, 左侧轴最慢; d = b 时无中间轴), tile = 左侧轴单坐标 x
    核切分轴块 x 中间轴单坐标 x UB 切分轴段 x 内轴全量, kernel 侧 t 循环内嵌
    range(ub_outer) 的 UB 段循环 (DB 三段流水以 ub tile 为粒度).
UB 段对齐优先约束: ub_inner x 内轴乘积 (连续段) 优先 >= 256B (向量 repeat 对齐;
    尾段 ub_tail 兜底不受此约束, 真实硬件短尾块走 DataCopyPad), 不足时提段长逼近
    对齐最小值 (不超过轴长) 并压核切块宽保预算 (d = b 时放大块宽); 整轴仍不足
    256B 时不报错, 尽力而为 (整轴一段, 连续段 = 整轴 x 内轴乘积) 继续处理.
分核: simulate_kernel 内连续分块 + 大小核均衡 —— 每核认领一段连续 block tile 区间
    (TilingData.tile_range, 前若干核各多 1 块, 最大负载差 <= 1), 区间内 tile 在输出上
    相邻, 即每核处理一整段连续数据; block_dim = min(平台核数, tile 数);
    右侧全放得下 (无 UB 切分) 时单核处理, block_dim = 1.
双缓冲 (DB, 对照 ir-ub-buffer-spec.md): 主链路 buffer (ub_a/ub_b/ub_c) 为 db=2 第一维
    槽位数组 (np.empty((2, tile_elems)), 即 RingBuffer(depth=2) 语义), ping = i % db
    轮换 —— 预取写槽 pong = (i+1)%db 与计算读槽 ping = i%db 由 MTE/Vector 两单元并行;
    cast 中间量只在本轮计算内产消, 不开 DB; 代价是每 buffer 峰值翻倍,
    预算 = Σ(db x 元素宽度).
dtype 变体: 支持 fp32/fp16 (A/B dtype 须一致). fp16 按 "搬入(fp16) -> cast 升 fp32
    -> add -> cast 降 fp16(RN) -> 搬出(fp16)" 计算 (cast 链不成 VF 链, 平铺);
    fp16 的 UB 变体 = 主链路 fp16 + 两个 fp32 cast 中间量 (ub_a32/ub_b32, db=1).

支持的 broadcast 模式 (逐轴 pattern, 按操作数分别描述):
    'A' = 轴不变: 操作数该维长度与输出相同, 逐元素对齐;
    'B' = 需 broadcast 的轴: 操作数该维为 1, 相加前扩到输出长度.
    与 numpy 广播语义一致 (允许相互广播); 最高 8 维.
补轴/去轴/合轴 (preprocess, host 归一化): 补轴右对齐补 1; 去轴去掉输出为 1 的轴;
    合轴合并相邻同 class 轴 (class = 双方对齐/A 广播/B 广播, 公共细化), 归一后
    kernel 在单一合并坐标系上工作, GM 张量以合并 shape 视图传入 (零拷贝).

运行: python3 broadcast_add.py   (纯 CPU, 仅依赖 numpy)
"""

from dataclasses import dataclass

import numpy as np

# ============================================================================
# 平台预设参数 (模拟昇腾 Vector Core 的硬件规格)
# ============================================================================
UB_SIZE_BYTES = 64 * 1024  # 预设 UB 容量 (tiling 的切分依据)
UB_RESERVED_BYTES = 2048  # 从 UB 中预留的余量, 不参与切分
UB_ALIGN_BYTES = 256  # UB 段最小对齐字节数: ub_inner x 内轴乘积 (连续段) 须 >= 该值
# (向量 repeat 多径对齐, 256B = 一个完整 repeat)
CORE_NUM = 8  # 模拟平台向量核 (AI Core) 数量, tiling 阶段据此分核
MAX_RANK = 8  # 支持的最高维度: 输出 rank <= 8, pattern 最多 8 个字符
SUPPORTED_DTYPES = (np.float32, np.float16)  # 支持的输入 dtype (A/B 须一致)


# ============================================================================
# host / kernel 侧别标记 (bench_exp 风格, 纯可读性装饰器, 无运行时语义)
# ============================================================================
def host(func):
    """@host: host 侧函数 (预处理、tiling 计算), 纯可读性, 无运行时语义."""
    return func


def kernel(cls_or_func):
    """@kernel: kernel 侧函数 (buffer 初始化、搬入/计算/搬出), 纯可读性, 无运行时语义."""
    return cls_or_func


# ============================================================================
# 逐元素计算与类型转换 (vf_ 前缀 = 后期映射为 VF 向量函数;
# 对照 paradigm API 清单: 一条 IR 语句 = 一个计算 API)
# ============================================================================
@kernel
def vf_add(ub_dst, ub_src0, ub_src1, actual):
    """Add: dst = src0 + src1 (对应 AscendC::Add(dstLocal, src0Local, src1Local, ...)).

    vf_ 前缀: 后期映射为 VF (Vector Function) 向量函数.
    清单 §2.1 写法 c = a + b; 生效元素数由切片表达 —— 即清单 §四 的 count 模式
    mask (SetMaskCount/SetVectorMask, "x[:n] 参与计算"), 尾 tile 只算前 actual 个.
    支持 dst 与 src1 的 100% 地址重叠 (in-place 加, ascendc-inplace-basic-api.md §2.1/2.2).
    """
    ub_dst[:actual] = (
        ub_src0[:actual] + ub_src1[:actual]
    )  # c = a + b (切片即 count mask)


@kernel
def vf_cast(ub_dst, ub_src, actual):
    """Cast: dst = Cast(src) (对应 AscendC::Cast(dstLocal, srcLocal, roundMode, ...)).

    vf_ 前缀: 后期映射为 VF (Vector Function) 向量函数.
    清单 §2.4 写法 x.astype(dtype); 降精度时 numpy astype 默认最近偶舍入 (即 RN).
    本例的升、降精度转换均使用独立 UB buffer。其他别名方案须核目标 Cast 重载及转换方向。
    """
    ub_dst[:actual] = ub_src[:actual].astype(
        ub_dst.dtype
    )  # dst = src.astype(dst.dtype)


# ============================================================================
# UB buffer 声明 (对照 ir-ub-buffer-spec.md): 驱动 tiling 预算, init_buffer 按此申请
# ============================================================================
def ub_buffer_spec(dtype):
    """按输入 dtype 返回 UB buffer 声明变体 (name/db/dtype).

    fp32: 主链路三个 fp32 buffer (db=2) -> 24B/元素;
    fp16: 主链路三个 fp16 buffer (db=2) + 两个 fp32 cast 中间量 (db=1, 轮内产消
          不开 DB) -> 20B/元素; cast 中间量只在本轮计算内产消.
    """
    if dtype == np.float16:
        return [
            {"name": "ub_a", "db": 2, "dtype": np.float16},
            {"name": "ub_b", "db": 2, "dtype": np.float16},
            {"name": "ub_c", "db": 2, "dtype": np.float16},
            {"name": "ub_a32", "db": 1, "dtype": np.float32},
            {"name": "ub_b32", "db": 1, "dtype": np.float32},
        ]
    if dtype == np.float32:
        return [
            {"name": "ub_a", "db": 2, "dtype": np.float32},
            {"name": "ub_b", "db": 2, "dtype": np.float32},
            {"name": "ub_c", "db": 2, "dtype": np.float32},
        ]
    raise ValueError(f"不支持的 dtype: {dtype}, 仅支持 {SUPPORTED_DTYPES}")


@kernel
def nddma_dci():
    """NdDmaDci: NDDMA DataCopy 前刷新 DataCache.

    numpy 无语义, 按 API 对照保留 no-op 调用点; 真实硬件上漏掉会读到 stale 数据.
    """
    pass


@kernel
def data_copy_gm_to_ub(ub_dst, gm_src, box, m, bcast_view=None):
    """DataCopy: GM --> UB (对应 AscendC::DataCopy(dstLocal, srcGlobal, ...), dst 在前).

    gm_src 为合并坐标系的源视图 (host 侧已补轴/去轴/合轴, 见 merged_shapes).
    切片搬运写法 ub = x[tuple(slices)] (清单 §一 "切片搬运/多维子集", 软仿接口):
      * bcast_view=None (pattern 全 'A'): 源与输出同形 (合并后), box 是 C 连续
        整块, 直接切片 (连续 DataCopy; box 非 32B 对齐时真实硬件走 DataCopyPad);
      * bcast_view=(合并源 shape, 合并输出 shape) (含 'B' 轴): NDDMA 随路广播,
        在 broadcast_to 视图上按 box 切片 (播轴 loopSrcStride=0, 目的 UB 是
        广播后尺寸), 用前需 nddma_dci() 刷 DataCache.
    """
    if bcast_view is None:  # 连续搬运: 全 'A' 操作数, box 是 C 连续整块
        ub_dst[:m] = gm_src[box].ravel()  # ub = x[box]
        return
    _, out_shape = bcast_view
    nddma_dci()  # NDDMA DataCopy 前必调 (no-op, 保持 API 对照)
    # NDDMA 随路广播: 广播视图上按 box 切片 (只物化本 tile 的 m 个元素)
    ub_dst[:m] = np.broadcast_to(gm_src, out_shape)[box].ravel()


@kernel
def data_copy_ub_to_gm(gm_dst, ub_src, box, box_shape):
    """DataCopy: UB --> GM (对应 AscendC::DataCopy(dstGlobal, srcLocal, ...), dst 在前).

    切片搬出写法 y[tuple(slices)] = ub[:m].reshape(box_shape).
    """
    m = int(np.prod(box_shape))
    gm_dst[box] = ub_src[:m].reshape(box_shape)  # y[box] = ub


# ============================================================================
# 预处理的 shape 工具 (host 辅助, 不标注)
# ============================================================================
def _right_align(shape, rank):
    """把低维 shape 右对齐补 1 到 rank 维 (numpy 广播的对齐规则)."""
    return (1,) * (rank - len(shape)) + tuple(int(s) for s in shape)


def broadcast_out_shape(a_shape, b_shape):
    """按 numpy 广播规则推导输出形状: 右对齐补 1, 逐轴取二者长度.

    任一轴上两个长度既不相等、又都不为 1 时, 两个形状不可广播, 直接报错.
    """
    rank = max(len(a_shape), len(b_shape))
    padded_a = _right_align(a_shape, rank)
    padded_b = _right_align(b_shape, rank)
    out = []
    for da, db in zip(padded_a, padded_b):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(
                f"shapes {tuple(a_shape)} and {tuple(b_shape)} are not broadcastable"
            )
    return tuple(out)


def axis_pattern(shape, out_shape):
    """计算单个操作数的逐轴 pattern (每个输出轴一个字符, 右对齐补 1).

        'A' = 轴不变: 操作数该维长度与输出相同, 逐元素对齐;
        'B' = 需 broadcast 的轴: 操作数该维为 1 (含右对齐补出来的 1), 相加前扩到输出长度.
    例: out=(100,100) 时 (100,100)->"AA", (100,1)->"AB" (尾轴广播);
        out=(35,300) 时 (1,300)->"BA" (补齐的高维轴广播).
    """
    padded = _right_align(shape, len(out_shape))
    chars = []
    for sd, od in zip(padded, out_shape):
        if sd == od:
            chars.append("A")  # 轴不变
        elif sd == 1:
            chars.append("B")  # 该轴需要 broadcast
        else:  # 不可达: broadcast_out_shape 已保证两形状可广播
            raise ValueError(f"shape {tuple(shape)} 不能广播到 {out_shape}")
    return "".join(chars)


def merged_shapes(a_shape, b_shape, out_shape):
    """补轴/去轴/合轴: 把两个输入与输出归一到公共合并坐标系.

    补轴: 低秩入参右对齐补 1 拉齐到输出 rank;
    去轴: 输出为 1 的轴去掉 (两输入在该轴必也为 1; 全为 1 时保留末轴避免 rank 0);
    合轴: 相邻同 class 轴合并, class 由两操作数的逐轴 pattern 推出 ——
          '0' = 双方对齐 / 'a' = A 广播 / 'b' = B 广播 (同一轴至多一方广播);
          一段可合并 iff 两个操作数各自在该段内字母相同 (即两 pattern run
          边界的公共细化), 合并后源维要么是 1 (整段广播) 要么等于输出维,
          保证单一坐标系对两个操作数都成立.
    返回 (合并输出 shape, 合并 A 源 shape, 合并 B 源 shape): 三者同 rank,
    与原始 shape 的元素 C 序一一对应 (合轴/去轴不改变线性次序).
    """
    rank = len(out_shape)
    pat_a = axis_pattern(a_shape, out_shape)
    pat_b = axis_pattern(b_shape, out_shape)
    # 1) 去轴: 输出为 1 的轴去掉 (全为 1 时保留末轴, 避免 rank 0)
    idx = [i for i in range(rank) if out_shape[i] != 1] or [rank - 1]
    # 2) 每轴 class: 'a'=A 广播 / 'b'=B 广播 / '0'=双方对齐
    cls = ["a" if pat_a[i] == "B" else "b" if pat_b[i] == "B" else "0" for i in idx]
    # 3) 合轴: 相邻同 class 轴合并 (被去掉的 1 维轴不影响乘积, 一并入段)
    pa = _right_align(a_shape, rank)
    pb = _right_align(b_shape, rank)
    merged_out, merged_a, merged_b = [], [], []
    s = 0
    while s < len(idx):
        e = s
        while e < len(idx) and cls[e] == cls[s]:
            e += 1
        lo, hi = idx[s], idx[e - 1] + 1  # 原始轴区间 [lo, hi)
        merged_out.append(int(np.prod(out_shape[lo:hi])))
        merged_a.append(int(np.prod(pa[lo:hi])))
        merged_b.append(int(np.prod(pb[lo:hi])))
        s = e
    return tuple(merged_out), tuple(merged_a), tuple(merged_b)


# ============================================================================
# 预处理 (@host): 归一化输入、推导 pattern、补轴/去轴/合轴
# ============================================================================
@host
def preprocess(a, b):
    """校验 + 推导输出形状/pattern + 归一到公共合并坐标系 (构造期, 不碰数据).

    返回 (out_shape, pat_a, pat_b, merged_out, merged_a, merged_b).
    """
    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("A/B 至少为 1 维 (rank >= 1)")
    if a.size == 0 or b.size == 0:
        raise ValueError("不支持空张量")
    if a.dtype != b.dtype:
        raise ValueError(f"A/B dtype 需一致: {a.dtype} vs {b.dtype}")
    if a.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"不支持的 dtype: {a.dtype}, 仅支持 {SUPPORTED_DTYPES}")

    out_shape = broadcast_out_shape(a.shape, b.shape)  # 输出形状: numpy 广播规则推导
    if len(out_shape) > MAX_RANK:  # 维度上限: 输出 rank <= 8
        raise ValueError(f"输出 rank={len(out_shape)} 超过支持上限 {MAX_RANK} 维")
    pat_a = axis_pattern(a.shape, out_shape)  # A 的逐轴 pattern ('A'=对齐, 'B'=广播)
    pat_b = axis_pattern(b.shape, out_shape)  # B 的逐轴 pattern
    merged_out, merged_a, merged_b = merged_shapes(a.shape, b.shape, out_shape)
    return out_shape, pat_a, pat_b, merged_out, merged_a, merged_b


# ============================================================================
# broadcast add 算子 IR 类
# ============================================================================
class BroadcastAdd:
    """broadcast add 的 numpyIR (AB pattern, 两级核·UB 切分, DB 双缓冲).

    构造期 (host): preprocess 归一化 + compute_tiling 切分, 不碰数据;
    执行期 (kernel): simulate_kernel 多核调度三段流水 (data_copy_gm_to_ub/data_copy_ub_to_gm 搬运 + vf_add/vf_cast 计算).
    """

    @dataclass
    class TilingData:
        """两级切分参数 (核切分 + UB 切分, 构造期填充, simulate_kernel 只读; 纯数据载体).

        核切分轴因子分解: 核切分轴长度 = (block_outer - 1) * block_inner + block_tail
        (block_inner=内因子/每块长, block_outer=外因子/块数, block_tail=尾块);
        UB 切分轴因子分解: = (ub_outer - 1) * ub_inner + ub_tail (同构).
        """

        out_shape: tuple  # 合并坐标系输出 shape
        # 核切分 (多核级)
        block_split_axis: (
            int  # 核切分轴: 从左往右轴乘积累乘, 第一根使 前缀x轴长 > 核数 的轴
        )
        # (左侧各轴全量枚举; 整形乘积始终 <= 核数时退化为尾轴)
        block_inner: int  # 核切分内因子: 每块长度 (= ceil(轴长/目标块数), 目标块数 =
        # ceil(核数/左侧乘积); 受 UB 预算封顶)
        block_outer: int  # 核切分外因子: 块数
        block_tail: int  # 核切分尾块: 末块长度
        # UB 切分 (片上级, 轴在核切分轴右侧或同轴)
        ub_split_axis: (
            int  # UB 切分轴: 从右往左累乘放不下的轴 (右侧全放得下时与核切分轴同轴 d=b)
        )
        ub_inner: (
            int  # UB 切分内因子: 每段沿切轴的长度 (d=b 时 = block_inner, 块内整段)
        )
        ub_outer: int  # UB 切分外因子: 段数 (内层 UB 循环次数; d=b 时 = 1)
        ub_tail: int  # UB 切分尾块: 尾段长度 (不足 ub_inner 时截断)
        ub_inner_prod: int  # 内轴乘积: UB 切分轴右侧各轴长度之积
        # 派生
        tile_elems: (
            int  # 每 ub tile 元素数上界 (UB buffer 尺寸): d>b 时 = block_inner x
        )
        # ub_inner x ub_inner_prod; d=b 时 = ub_inner x ub_inner_prod (无块因子)
        n_tiles: int  # block tile 总数 = 左侧轴乘积 x block_outer x 中间轴乘积
        block_dim: int  # 多核切分份数 = min(平台核数, n_tiles); 右侧全放得下 (无 UB
        # 切分) 时 = 1 (单核处理, 不再分核)

    def __init__(self, a, b, ub_size_bytes=UB_SIZE_BYTES):
        """构造期 (host): 预处理 + tiling; 只取元信息, 不碰数据."""
        (
            self.out_shape,
            self.pat_a,
            self.pat_b,
            self.merged_out,
            self.merged_a,
            self.merged_b,
        ) = preprocess(a, b)
        self.dtype = a.dtype
        self.ub_size_bytes = ub_size_bytes
        # 搬入视图: 含 'B' 轴操作数给 (合并源 shape, 合并输出 shape); 全 'A' -> None 走连续搬运
        self.a_bcast = (self.merged_a, self.merged_out) if "B" in self.pat_a else None
        self.b_bcast = (self.merged_b, self.merged_out) if "B" in self.pat_b else None
        # Tiling 计算 (作为成员包含)
        self.tiling = self.compute_tiling()
        # UB buffer 在 kernel 侧申请 (见 init_buffer, @kernel), 不在此 (host 构造期) 声明

    # ---- Tiling (@host) ----
    @host
    def compute_tiling(self) -> TilingData:
        """构造期两级 tiling: 核切分 (按核数, 优先) + UB 切分 (从右往左), 不碰数据."""
        spec = ub_buffer_spec(self.dtype)
        ub_per_elem = sum(buf["db"] * np.dtype(buf["dtype"]).itemsize for buf in spec)
        budget = (self.ub_size_bytes - UB_RESERVED_BYTES) // ub_per_elem
        out_shape = self.merged_out
        rank = len(out_shape)
        item_bytes = np.dtype(self.dtype).itemsize

        # 核切分轴 (从左往右): 轴乘积累乘, 第一根使 前缀 x 轴长 > 核数 的轴即核切分轴
        # (其左侧各轴全量枚举, 左侧乘积 <= 核数; == 核数不停继续累乘;
        # 整个乘积始终 <= 核数时退化为尾轴, 不再核切分)
        prefix = 1
        block_split_axis = rank - 1
        for i in range(rank):
            if prefix * out_shape[i] > CORE_NUM:
                block_split_axis = i
                break
            prefix *= out_shape[i]
        left_prod = int(np.prod(out_shape[:block_split_axis]))  # 左侧轴乘积 (全量枚举)
        # 核切分 (优先满足核切分): 目标块数 T = ceil(核数/左侧乘积) (左侧枚举 + T 块
        # 凑满核数), 核切分轴 = (block_outer-1) x block_inner + block_tail
        # (block_inner = ceil(轴长/T), 块宽受 UB 预算封顶, 封顶后每核多块由大小核均衡兜底)
        block_target = max(1, -(-CORE_NUM // left_prod))
        block_inner = min(
            max(1, (out_shape[block_split_axis] + block_target - 1) // block_target),
            budget,
        )
        block_outer = (out_shape[block_split_axis] + block_inner - 1) // block_inner
        block_tail = out_shape[block_split_axis] - (block_outer - 1) * block_inner

        # UB 切分轴 (从右往左): 行宽从 block_inner 起逐轴累乘, 放不下的轴即切分轴;
        # 只在核切分轴右侧搜索 (d > b); acc 中途不超预算保证 ub_inner >= 1 时 tile 可放下
        acc = block_inner
        ub_split_axis = -1
        single_core = False
        for k in range(rank - 1, block_split_axis, -1):
            if acc * out_shape[k] > budget:
                ub_split_axis = k
                break
            acc *= out_shape[k]
        after_block = block_split_axis + 1
        if ub_split_axis < 0:
            # 右侧全放得下 (含 rank=1): 单核处理, 不再分核 (block_dim = 1);
            # UB 切分轴与核切分轴同轴 (d = b), 核切块内整块一段
            # (ub_inner = block_inner, box = 块 x 右侧全量, 连续段 = 整块)
            single_core = True
            ub_split_axis = block_split_axis
            ub_inner_prod = int(np.prod(out_shape[after_block:]))
            # 256B 对齐优先: 连续段 (= 整块 = block_inner x 内轴乘积) 不足时放大块宽逼近
            # (不超过轴长); 整轴仍不足 256B 时不报错, 尽力而为 (整轴一块) 继续处理
            align_min = max(1, -(-UB_ALIGN_BYTES // (ub_inner_prod * item_bytes)))
            if block_inner < align_min:
                new_blk = min(align_min, out_shape[block_split_axis])
                if new_blk > block_inner:
                    block_inner = new_blk
                    block_outer = (
                        out_shape[block_split_axis] + block_inner - 1
                    ) // block_inner
                    block_tail = (
                        out_shape[block_split_axis] - (block_outer - 1) * block_inner
                    )
            ub_inner = block_inner
            ub_outer = 1
            ub_tail = ub_inner
        else:
            after_ub = ub_split_axis + 1
            ub_inner_prod = int(np.prod(out_shape[after_ub:]))
            # 256B 对齐优先: ub_inner x 内轴乘积 (连续段) 优先 >= 256B;
            # 整轴不足 256B 时不报错, 尽力而为 (整轴一段) 继续处理
            align_min = max(1, -(-UB_ALIGN_BYTES // (ub_inner_prod * item_bytes)))
            ub_inner = min(out_shape[ub_split_axis], max(1, budget // acc))
            if ub_inner < align_min:
                # 提段长逼近对齐最小值 (不超过轴长), 压核切块宽保预算 (优先满足核切分让位于对齐)
                new_seg = min(align_min, out_shape[ub_split_axis])
                if new_seg > ub_inner:
                    ub_inner = new_seg
                    block_inner = max(1, budget // (ub_inner * ub_inner_prod))
                    block_outer = (
                        out_shape[block_split_axis] + block_inner - 1
                    ) // block_inner
                    block_tail = (
                        out_shape[block_split_axis] - (block_outer - 1) * block_inner
                    )
            ub_outer = (out_shape[ub_split_axis] + ub_inner - 1) // ub_inner
            ub_tail = out_shape[ub_split_axis] - (ub_outer - 1) * ub_inner

        mid_prod = int(
            np.prod(out_shape[after_block:ub_split_axis])
        )  # 中间轴乘积 (t 枚举)
        n_tiles = (
            left_prod * block_outer * mid_prod
        )  # t = 左侧轴坐标 x 核切分轴块 x 中间轴坐标
        # d = b 时 box = 块内段 x 右侧全量 (无块因子); d > b 时 box 含核切块因子
        tile_elems = (
            ub_inner * ub_inner_prod
            if ub_split_axis == block_split_axis
            else block_inner * ub_inner * ub_inner_prod
        )
        return BroadcastAdd.TilingData(
            out_shape=out_shape,
            block_split_axis=block_split_axis,
            block_inner=block_inner,
            block_outer=block_outer,
            block_tail=block_tail,
            ub_split_axis=ub_split_axis,
            ub_inner=ub_inner,
            ub_outer=ub_outer,
            ub_tail=ub_tail,
            ub_inner_prod=ub_inner_prod,
            tile_elems=tile_elems,
            n_tiles=n_tiles,
            block_dim=(1 if single_core else min(CORE_NUM, n_tiles)),
        )

    # ---- buffer 初始化 (@kernel, 对应 InitBuffer) ----
    @kernel
    def init_buffer(self):
        """UB 申请 (@kernel): 对应 InitBuffer, 本核独立一份; 逐条显式展开, 不封装.

        与 ub_buffer_spec(dtype) 声明一致; RingBuffer(depth) 即 buffer 第一维槽位
        (np.empty((depth, tile_elems))), Buffer 即单槽. db 决策: 主链路 buffer
        (ub_a/ub_b/ub_c) 跨 MTE<->Vector,
        db=2 让预取与计算重叠; cast 中间量只在本轮计算内产消, 不开双缓冲 (db=1);
        加法结果复用 ub_b32 (Add 的 dst 与 src1 地址重叠, 省掉独立的 ub_c32);
        本例把 fp16 → fp32 的结果写入独立 fp32 buffer.
        """
        tile_elems = self.tiling.tile_elems
        if self.dtype == np.float16:
            self.ub_a = np.empty(
                (2, tile_elems), np.float16
            )  # 主链路输入 A, db=2 (第一维槽位)
            self.ub_b = np.empty(
                (2, tile_elems), np.float16
            )  # 主链路输入 B, db=2 (第一维槽位)
            self.ub_c = np.empty(
                (2, tile_elems), np.float16
            )  # 主链路输出 C, db=2 (第一维槽位)
            self.ub_a32 = np.empty(tile_elems, np.float32)  # cast 中间量 a32, db=1
            self.ub_b32 = np.empty(tile_elems, np.float32)  # cast 中间量 b32, db=1
        else:
            self.ub_a = np.empty(
                (2, tile_elems), np.float32
            )  # 主链路输入 A, db=2 (第一维槽位)
            self.ub_b = np.empty(
                (2, tile_elems), np.float32
            )  # 主链路输入 B, db=2 (第一维槽位)
            self.ub_c = np.empty(
                (2, tile_elems), np.float32
            )  # 主链路输出 C, db=2 (第一维槽位)

    # ---- kernel 侧地址计算 (执行期, 读 TilingData 参数现场算, 不预存) ----
    @kernel
    def tile_box(self, t, j):
        """tile 寻址: t = (左侧轴坐标, 核切分轴块, 中间轴坐标), j = UB 切分轴段.

        t 三段分解 (中间轴变化最快, 其次核切分轴块, 左侧轴最慢 —— 输出 C 序连续);
        d > b (异轴): box = 左侧轴整数坐标 (核切分轴左侧, 全量枚举) + 核切分轴块
        切片 + 中间轴整数坐标 (两切分轴之间, 可为空) + UB 切分轴段切片 + 内轴
        (切轴右侧) 全量 ':'; 核切尾块 (block_tail) / UB 尾段 (ub_tail) 不足整块
        时截断; d == b (同轴嵌套): UB 段在核切块内 (右侧全放得下时整块一段),
        box = 左侧轴坐标 + 块内段 x 右侧全量.
        """
        tiling = self.tiling
        b, d = tiling.block_split_axis, tiling.ub_split_axis
        left_shape = tiling.out_shape[:b]  # 左侧轴 (核切分轴左侧, 全量枚举)
        after_block = b + 1
        mid_shape = tiling.out_shape[
            after_block:d
        ]  # 中间轴 (两切分轴之间, d<=b+1 时为空)
        mid_prod = int(np.prod(mid_shape))
        left_idx, rest = divmod(
            t, tiling.block_outer * mid_prod
        )  # 左侧坐标扁平序号 / 余量
        block_idx, mid_idx = divmod(rest, mid_prod)  # 核切分轴块号 / 中间轴坐标扁平序号
        left_coords = (
            tuple(int(c) for c in np.unravel_index(left_idx, left_shape))
            if left_shape
            else ()
        )
        blk_len = (
            tiling.block_inner
            if block_idx + 1 < tiling.block_outer
            else tiling.block_tail
        )
        blk_off = block_idx * tiling.block_inner
        if d == b:
            # 同轴嵌套: UB 段落在核切块内, 尾块按块长截断
            seg_len = min(tiling.ub_inner, blk_len - j * tiling.ub_inner)
            seg_off = blk_off + j * tiling.ub_inner
            box = (
                left_coords
                + (slice(seg_off, seg_off + seg_len),)
                + (slice(None),) * (len(tiling.out_shape) - b - 1)
            )
            box_shape = (seg_len,) + tiling.out_shape[after_block:]
            m = seg_len * tiling.ub_inner_prod
            return box, box_shape, m
        seg_len = (
            tiling.ub_inner if j + 1 < tiling.ub_outer else tiling.ub_tail
        )  # 尾段 = 尾块
        seg_off = j * tiling.ub_inner
        coords = (
            tuple(int(c) for c in np.unravel_index(mid_idx, mid_shape))
            if mid_shape
            else ()
        )
        box = (
            left_coords
            + (slice(blk_off, blk_off + blk_len),)
            + coords
            + (slice(seg_off, seg_off + seg_len),)
            + (slice(None),) * (len(tiling.out_shape) - d - 1)
        )
        after_ub = d + 1
        box_shape = (blk_len, seg_len) + tiling.out_shape[after_ub:]
        m = blk_len * seg_len * tiling.ub_inner_prod
        return box, box_shape, m

    @kernel
    def tile_range(self, block_idx):
        """block_idx 的连续 tile 区间 [start, end).

        大小核均衡分段: 前 n_tiles % block_dim 个核各多认领 1 个 tile,
        最大负载差 <= 1; 各核区间互不重叠, 合起来恰好覆盖 [0, n_tiles).
        """
        tiling = self.tiling
        base, rem = divmod(tiling.n_tiles, tiling.block_dim)
        start = block_idx * base + min(block_idx, rem)
        end = start + base + (1 if block_idx < rem else 0)
        return start, end

    # ---- simulate_kernel 入口 (@kernel: 多核派发) ----
    @kernel
    def simulate_kernel(self, gm_a, gm_b, gm_c):
        """执行期 (kernel) 入口: 合并视图绑定 -> 按核派发 _on_core.

        NPU 上各核真正并行; CPU 模拟为按核编号顺序执行各核的任务序列,
        各核认领的 tile 区间互不重叠, 串行执行与并行执行结果一致.
        GM 输出 gm_c 由调用方 (host) 分配, 各核共享写入.
        """
        # GM 视图绑定 (零拷贝): preprocess 已把输入/输出归一到合并坐标系
        # (补轴/去轴/合轴), tiling 的 box 按合并轴切; 合并只是 C 序的重新分轴
        # (元素总数与线性次序不变), reshape 是纯视图、零数据搬运
        # (对应 SetGlobalBuffer 绑定合并视图, IR 零语句)
        gm_a_view = gm_a.reshape(
            self.merged_a
        )  # A 绑定到合并坐标系, 如 (2,3,1,1)->(6,1)
        gm_b_view = gm_b.reshape(
            self.merged_b
        )  # B 绑定到合并坐标系, 如 (2,3,7,9)->(6,63)

        # 多核派发 (block_dim 个核): gm_c (原始 shape) 由 _on_core 内绑定合并视图
        for block_idx in range(self.tiling.block_dim):
            self._on_core(
                block_idx, gm_a_view, gm_b_view, gm_c, self.a_bcast, self.b_bcast
            )
        return gm_c

    # ---- 单核执行体 (kernel 侧: 每核独立 UB + 连续分块 DB 三段流水) ----
    @kernel
    def _on_core(self, block_idx, gm_a, gm_b, gm_c, a_bcast, b_bcast):
        """单个核上的执行体 (block_idx 对应 get_block_idx(), tiling.block_dim 对应 get_block_num()).

        两级切分 + DB 三段流水: 本核认领一段连续 block tile 区间 (tile_range),
        外层 t 遍历 block tile (核切分轴块 x 中间轴坐标), 内层 j 遍历 UB 切分轴
        的段; DB 轮换/预取以 ub tile 为粒度: 预热 -> 预取/计算/搬出.
        """
        tiling = self.tiling

        # GM 输出: 调用方 (host) 分配, 各核共享同一块内存 —— 各核写互不重叠的
        # tile 区间, 视图写即写 gm_c (对应各核拿到同一输出 GM 指针)
        gm_c_view = gm_c.reshape(self.merged_out)  # 合并坐标系视图: 按合并轴写入

        # UB buffer 申请 (@kernel, 对应 InitBuffer; 本核独立一份)
        self.init_buffer()
        ub_a, ub_b, ub_c = self.ub_a, self.ub_b, self.ub_c
        db = ub_a.shape[0]  # DB 槽位深度 (buffer 第一维): ping = i % db 轮换

        tile_start, tile_end = self.tile_range(block_idx)

        # ---- 预热: 本核第 1 个 ub tile (tile_start, 0 段), 先搬入槽 0 ----
        box0, _, m0 = self.tile_box(tile_start, 0)
        data_copy_gm_to_ub(ub_a[0], gm_a, box0, m0, a_bcast)  # 搬入 A: GM -> UB
        data_copy_gm_to_ub(ub_b[0], gm_b, box0, m0, b_bcast)  # 搬入 B: GM -> UB

        # ---- 流水主体: 每轮 "预取下一 ub tile -> 计算当前 ub tile -> 搬出当前" ----
        for k, t in enumerate(
            range(tile_start, tile_end)
        ):  # 本核第 k 个 block tile (全局编号 t)
            for j in range(tiling.ub_outer):  # UB 切分轴的第 j 段
                i = k * tiling.ub_outer + j  # 本核第 i 个 ub tile
                ping = i % db  # DB 轮换: 第 i 个 ub tile 读槽 ping = i % db
                pong = (i + 1) % db  # 预取写槽 pong = (i + 1) % db
                box, box_shape, m = self.tile_box(t, j)
                nxt_t, nxt_j = (t, j + 1) if j + 1 < tiling.ub_outer else (t + 1, 0)
                if (
                    nxt_t < tile_end
                ):  # 预取: 段内递进 (t, j+1), 末段接下一 block tile 首段 (t+1, 0)
                    box_n, _, m_n = self.tile_box(nxt_t, nxt_j)
                    data_copy_gm_to_ub(
                        ub_a[pong], gm_a, box_n, m_n, a_bcast
                    )  # 搬入 A(N+1): GM -> UB
                    data_copy_gm_to_ub(
                        ub_b[pong], gm_b, box_n, m_n, b_bcast
                    )  # 搬入 B(N+1): GM -> UB

                # ---- 计算 (一条语句 = 一个 API): fp32 直加 / fp16 cast 升降链 ----
                # fp16 buffer 复用: Add 的 dst 与 src1 地址重叠 (ub_b32 复用为加法结果,
                # 省掉独立的 ub_c32); 本例把 fp16 → fp32 的结果写入独立 fp32 buffer
                if self.dtype == np.float16:
                    vf_cast(self.ub_a32, ub_a[ping], m)  # [API:Cast] a32 = a 升 fp32
                    vf_cast(self.ub_b32, ub_b[ping], m)  # [API:Cast] b32 = b 升 fp32
                    vf_add(
                        self.ub_b32, self.ub_a32, self.ub_b32, m
                    )  # [API:Add] b32 += a32 (dst 与 src1 重叠)
                    vf_cast(
                        ub_c[ping], self.ub_b32, m
                    )  # [API:Cast] c = b32 降 fp16 (RN)
                else:
                    vf_add(ub_c[ping], ub_a[ping], ub_b[ping], m)  # [API:Add] c = a + b

                data_copy_ub_to_gm(
                    gm_c_view, ub_c[ping], box, box_shape
                )  # 搬出: gm_c[box] = ub[:m].reshape(box_shape)


# ============================================================================
# host 入口: 预处理 -> tiling -> 启动 kernel
# ============================================================================
@host
def broadcast_add(a, b, c, ub_size_bytes=UB_SIZE_BYTES):
    """host 入口: 校验输出 c -> 构造 BroadcastAdd (预处理+tiling) -> 启动 simulate_kernel.

    c 为调用方分配的输出张量 (原地写入), 需满足: C 连续、形状为广播输出形状、
    dtype 与输入一致; 返回 c 本身 (A + B = C, numpy 广播语义).
    """
    a = np.ascontiguousarray(a)  # 输入规整为 GM 上连续张量 (保留原 dtype)
    b = np.ascontiguousarray(b)
    ir = BroadcastAdd(a, b, ub_size_bytes)  # 构造期: preprocess + compute_tiling
    if not c.flags.c_contiguous:  # 非连续 c 经视图写入会脱钩 (写不回调用方数组)
        raise ValueError("输出 c 须为 C 连续张量")
    if tuple(c.shape) != ir.out_shape:
        raise ValueError(f"输出 c 形状不符: {tuple(c.shape)}, 期望 {ir.out_shape}")
    if c.dtype != a.dtype:
        raise ValueError(f"输出 c dtype 不符: {c.dtype}, 期望 {a.dtype}")
    ir.simulate_kernel(a, b, c)  # 执行期: kernel 体 (结果原地写入 c)
    return c


# ============================================================================
# 自测: 与 numpy 广播结果逐位比对 (纯 CPU 可直接执行)
# ============================================================================
def _self_test():
    rng = np.random.default_rng(0)
    print(
        f"platform preset: UB={UB_SIZE_BYTES}B, reserved={UB_RESERVED_BYTES}B, "
        f"core_num={CORE_NUM}, max_rank={MAX_RANK}, dtypes=float32/float16 "
        f"(两级核·UB 切分, UB 段对齐优先>={UB_ALIGN_BYTES}B)"
    )
    for dt in SUPPORTED_DTYPES:
        print(
            f"ub buffers ({np.dtype(dt).name}): "
            + ", ".join(
                f"{b['name']}({np.dtype(b['dtype']).name},db={b['db']})"
                for b in ub_buffer_spec(dt)
            )
        )

    cases = [
        (
            "pattern(ABABAB,AAAAAA): 6维 b=0/d=2 有中间轴+内轴",
            (16, 1, 100, 1, 2, 1),
            (16, 3, 100, 2, 2, 8),
            np.float32,
        ),
        (
            "fp16 pattern(ABABAB,AAAAAA): 6维 b=0/d=2",
            (16, 1, 100, 1, 2, 1),
            (16, 3, 100, 2, 2, 8),
            np.float16,
        ),
        ("pattern(AA,AB): 2维 b=0/d=1 无中间轴", (9, 2624), (9, 1), np.float32),
        (
            "pattern(ABA,AAA): 3维 前缀累乘落 b=2/d=2 同轴单核",
            (4, 1, 10000),
            (4, 2, 10000),
            np.float32,
        ),
        (
            "pattern(AB,AA): 2维 前缀累乘落 b=1/d=1 同轴单核",
            (4, 1),
            (4, 300),
            np.float32,
        ),
        (
            "pattern(ABAB,AAAA): 4维 (2,2,100,400) 前缀累乘落 b=2/d=3",
            (2, 1, 100, 1),
            (2, 2, 100, 400),
            np.float32,
        ),
        (
            "pattern(AA,AA): 同形 1维 d=b 单核 (合并后 rank=1)",
            (10001,),
            (10001,),
            np.float32,
        ),
        (
            "pattern(AB,AA): 2维 块宽封顶+段长256B对齐压缩",
            (30000, 1),
            (30000, 100),
            np.float32,
        ),
        (
            "pattern(AB,AA): 2维 整轴<256B 尽力而为继续 (b=1/d=1 单核)",
            (2, 1),
            (2, 8),
            np.float32,
        ),
        ("标量 (1,)+(1,): d=b 单 tile 尽力而为", (1,), (1,), np.float32),
    ]
    for name, sa, sb, dt in cases:
        a = rng.standard_normal(sa).astype(dt)
        b = rng.standard_normal(sb).astype(dt)
        c = np.empty(np.broadcast_shapes(sa, sb), dt)  # 调用方 (host) 分配输出
        broadcast_add(a, b, c)  # 原地写入
        if (
            dt == np.float16
        ):  # fp16 golden: 升 fp32 相加再 RN 降回 (与 kernel 的 cast 链一致)
            ref = (a.astype(np.float32) + b.astype(np.float32)).astype(np.float16)
        else:
            ref = a + b  # numpy 广播参考实现
        ok = np.array_equal(c, ref)  # 同一计算链, 应逐位一致
        diff = np.max(np.abs(c.astype(np.float32) - ref.astype(np.float32)))
        print(f"  {name}: {'PASS' if ok else 'FAIL'} (max_diff={diff:.3e})")
        assert ok

    # 负向: 形状不可广播 (300 vs 400 既不相等也无 1)
    a = rng.standard_normal((35, 300)).astype(np.float32)
    b = rng.standard_normal((400,)).astype(np.float32)
    try:
        broadcast_add(a, b, np.empty((1,), np.float32))
        raise AssertionError("incompatible shapes should be rejected")
    except ValueError as e:
        print(f"  负向 不可广播: PASS (按预期拒绝: {e})")

    # 负向: 超过最高支持维度 (输出 rank = 9 > 8)
    a = rng.standard_normal((2,) * 9).astype(np.float32)
    b = rng.standard_normal((2,) * 9).astype(np.float32)
    try:
        broadcast_add(a, b, np.empty((1,), np.float32))
        raise AssertionError("rank > 8 should be rejected")
    except ValueError as e:
        print(f"  负向 超维: PASS (按预期拒绝: {e})")

    # 负向: A/B dtype 不一致 (fp32 + fp16)
    a = rng.standard_normal((35, 300)).astype(np.float32)
    b = rng.standard_normal((35, 300)).astype(np.float16)
    try:
        broadcast_add(a, b, np.empty((1,), np.float32))
        raise AssertionError("mixed dtype should be rejected")
    except ValueError as e:
        print(f"  负向 dtype不一致: PASS (按预期拒绝: {e})")

    # 负向: 不支持的 dtype (int32)
    a = rng.standard_normal((35, 300)).astype(np.int32)
    b = rng.standard_normal((35, 300)).astype(np.int32)
    try:
        broadcast_add(a, b, np.empty((35, 300), np.int32))
        raise AssertionError("unsupported dtype should be rejected")
    except ValueError as e:
        print(f"  负向 不支持dtype: PASS (按预期拒绝: {e})")

    # 负向: 输出 c 形状不符 (6 维场景形状, 确保走到 c 校验)
    a = rng.standard_normal((16, 1, 100, 1, 2, 1)).astype(np.float32)
    b = rng.standard_normal((16, 3, 100, 2, 2, 8)).astype(np.float32)
    try:
        broadcast_add(a, b, np.empty((16, 3, 101, 2, 2, 8), np.float32))
        raise AssertionError("wrong c shape should be rejected")
    except ValueError as e:
        print(f"  负向 c形状不符: PASS (按预期拒绝: {e})")

    # 负向: 输出 c dtype 不符
    try:
        broadcast_add(a, b, np.empty((16, 3, 100, 2, 2, 8), np.float16))
        raise AssertionError("wrong c dtype should be rejected")
    except ValueError as e:
        print(f"  负向 cdtype不符: PASS (按预期拒绝: {e})")

    print("ALL CASES PASSED")


if __name__ == "__main__":
    _self_test()
