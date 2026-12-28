# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""CANNBot DSL 实现骨架。大写标记按本算子的 DESIGN 替换，填完后编译。"""

from dataclasses import dataclass

import cannbotdsl as cb
from cannbotdsl.aot import export
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.matmul import matmul


# 按实际接口替换 op_name 和示例形参。先按 DESIGN §3.2 选定首个可核对的生产块。
# 下面示意独占输出块、按 K 累加及 C→V→C 交接。对单段 Vector 路径，
# 任务解码后直接搬入、按有效 lane 计算并写回；仅归约或流水跨块时展开对应循环。
@dataclass(frozen=True)
class Tiling:
    split_k: bool  # 切分策略，在 Host 入口声明为 Constexpr[bool]
    split_parts: int  # 独占输出取 1；沿 K 分片时按设计确定
    groups: int  # 启动的逻辑组数
    task_count: int  # 当前输入产生的逻辑任务总数
    input_slots: int  # 当前输入通道可用的物理槽数
    ahead: int  # 提前搬入的逻辑块数；本例要求 0 <= ahead < input_slots


def make_tiling(input_metadata) -> Tiling:
    # §2 的分派条件与已选公式 → 启动组数、任务数、块形、槽深、预取距离。
    # 运行时值按实际签名传入；需要特化的参数随编译规格保存。
    # 只改变块形且计算流相同的方案共用代码，传入各自的 tile 参数。
    # 改变任务归属或归并结构时在 Kernel 用 const_expr 选路。
    # 仅在设备上可知的长度或元数据留给运行时判断。
    # AVAILABLE_GROUPS 按当前设备、流与核型查询。示例规则名应替换为 §2 的真实谓词。同一规格多路适用时沿用设计优先级。
    if USE_SPLIT_K_FOR(input_metadata):
        parts = SPLIT_COUNT_FROM_DESIGN(input_metadata)
        return Tiling(
            True,
            parts,
            min(SPLIT_GROUPS, AVAILABLE_GROUPS),
            OUTPUT_TILE_COUNT * parts,
            SPLIT_INPUT_SLOTS,
            SPLIT_PREFETCH_DISTANCE,
        )
    return Tiling(
        False,
        1,
        min(DIRECT_GROUPS, AVAILABLE_GROUPS),
        OUTPUT_TILE_COUNT,
        DIRECT_INPUT_SLOTS,
        DIRECT_PREFETCH_DISTANCE,
    )


@cb.kernel
class OpKernel:
    def __init__(self, split_k, split_parts, input_slots, ahead):
        self.split_k = split_k
        self.split_parts = split_parts
        self.input_slots = input_slots
        self.ahead = ahead

    def __call__(self, device_arguments, task_count):
        # §5：每个缓冲池沿用设计的层级、dtype、物理布局和槽深。
        # §6：下列输入通道用于顺序消费 K 块；槽位必须覆盖仍在途的数据。
        inputs = cb.RingBuffer(
            INPUT_MEMLOC, INPUT_DTYPE, INPUT_LAYOUT, depth=self.input_slots
        )
        ALLOCATE_REMAINING_POOLS_AND_LOAD_RESIDENT_INPUTS

        # §3.1：在编译期选择任务映射。两种映射共享分片内的 K 循环。
        for task in range(get_block_idx(), task_count, get_block_num()):
            if cb.const_expr(self.split_k):
                output_tile = task // self.split_parts
                part = task % self.split_parts
                k_begin, k_count = DECODE_PART_K_RANGE(output_tile, part)
            else:
                output_tile = task
                k_begin, k_count = DECODE_FULL_K_RANGE(output_tile)

            acc = ACQUIRE_ACCUMULATOR_FOR_THIS_OUTPUT
            # §3.2/§6：k_count 是本任务有效贡献块数。ahead 是已选提前量。
            # ahead=0 表示本轮搬、本轮算；提前一块要求至少两个可用输入槽。
            for tick in range(k_count + self.ahead):
                if tick < k_count:
                    dst = inputs.next_write()
                    mem_copy(
                        VALID_DST_VIEW(dst, tick),
                        INPUT_TILE_FOR(output_tile, k_begin + tick),
                    )
                current = tick - self.ahead
                if 0 <= current < k_count:
                    src = inputs.next_read()
                    PREPARE_OPERANDS_FROM_VALID_VIEW(
                        src, output_tile, k_begin + current
                    )
                    matmul(acc, LEFT_L0A, RIGHT_L0B, init=(current == 0))
            # 有嵌套 K 循环时，init 只在本输出的首次实际乘加为真。
            # 多输入通道按各自生命周期推进。

            # k_count 可以依赖设备端的有效长度。普通 if 在实际运行时判断。
            if k_count == 0:
                INITIALIZE_EMPTY_CONTRIBUTION_AS_DESIGNED(acc)

            if cb.const_expr(self.split_k):
                # 每个分片有唯一写域；数值链要求的附带状态同时发布。
                STORE_PARTIAL_AND_STATE(output_tile, part, acc)
            else:
                # C → V：沿 M 分区，当前 AIV 消费自己的有效 UB 行块。
                mem_copy(LOCAL_UB, acc.partition(dim=0))
                self.finish_tile(LOCAL_UB, output_tile, OUTPUT_ARGUMENTS)

        if cb.const_expr(self.split_k):
            # 同一 kernel 内归并的示意：同步在任务循环外，遵守设计的参与范围。
            # 跨组普通 GM 工作区须使用目标支持的同步协议，含无任务的参与组。
            SYNCHRONIZE_ALL_REQUIRED_PRODUCERS_AND_CONSUMERS
            for output_tile in OUTPUTS_OWNED_BY_THIS_MERGER:
                # 本例的合并者将本侧有效行归并到 UB；不用假设合并结果仍在 L0C。
                merged_ub = MERGE_PARTS_FOR_THIS_AIV(output_tile, get_subblock_id())
                self.finish_tile(merged_ub, output_tile, OUTPUT_ARGUMENTS)

    @cb.jit
    def finish_tile(self, local_ub, output_tile, output_arguments):
        # §4：两路均已得到最终值的本地有效行，方可共用非线性计算及舍入。
        with cb.vf(mode="simd"):
            COMPUTE_VALID_LANES_AND_PACK_AT_DESIGNED_PRECISION(local_ub, PACKED_UB)
        mem_copy(JOINED_L1.partition(dim=0, part_id=get_subblock_id()), PACKED_UB)
        CONSUME_JOINED_L1_AND_STORE_OWNED_OUTPUT(JOINED_L1, output_tile)


@cb.host
def launch_kernel(
    device_arguments: cb.Tensor,
    task_count,
    split_k: cb.Constexpr[bool],
    split_parts: cb.Constexpr[int],
    input_slots: cb.Constexpr[int],
    ahead: cb.Constexpr[int],
    groups: int,
):
    # 展开 device_arguments 为实际 Tensor 形参。按设备容量和任务量传入运行时启动组数。
    OpKernel(split_k, split_parts, input_slots, ahead)[groups](
        device_arguments, task_count
    )


def build_program(tiling, tensor_specs):
    # 运行与导出共用 Host 签名。只特化改变生成代码的参数。
    return cb.compile(
        launch_kernel,
        *tensor_specs,
        cb.dtypes.int32,  # task_count
        tiling.split_k,
        tiling.split_parts,
        tiling.input_slots,
        tiling.ahead,
        cb.dtypes.int64,  # groups
    )


def op_name(public_arguments):
    # §1–2：在输入设备准备输出与工作空间。make_tiling 根据当前设备可用核数限制 groups。
    VALIDATE_PUBLIC_CONTRACT
    tiling = make_tiling(INPUT_METADATA)
    PREPARE_OUTPUT_WORKSPACE_AND_TENSOR_SPECS
    # 单次调用持有句柄。跨调用复用时由外层持有者在最后一次使用后释放。
    with build_program(tiling, TENSOR_SPECS) as launch:
        launch(*RUNTIME_TENSORS, tiling.task_count, tiling.groups)
    return PUBLIC_RESULT


@export("op_name")
def export_operator():
    # 枚举支持的编译变体，不捕获某次调用的 Tensor、工作空间或设备核数。
    for tiling, tensor_specs in SUPPORTED_COMPILE_VARIANTS:
        with build_program(tiling, tensor_specs):
            pass


# 参考仓文档与样例入口见 references/steps/接入实现输入.md。
