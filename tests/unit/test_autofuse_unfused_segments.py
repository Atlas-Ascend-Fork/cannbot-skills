# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""ge-inductor-autofuse-analysis：find_unfused_segments 的回归测试。

覆盖两类缺陷：漏报（真实边直连的两算子被不连通节点隔开时链断掉）
和假段（把同一算子的操作数报成并行段）。
"""

import hashlib
import importlib.util
import pathlib
import unittest

SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "graph/ge-inductor-autofuse-analysis/scripts/autofuse_analysis.py"
)
SPEC = importlib.util.spec_from_file_location("autofuse_analysis", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class _TextPbtxtParser(MODULE.PbtxtParser):
    """测试辅助：直接从 pbtxt 文本解析（master 的 parse_file 只接受文件路径）。"""

    def parse_text(self, text: str):
        return self._parse_lines(text.splitlines())


class _MasterGraphAnalyzer(MODULE.GraphAnalyzer):
    """内嵌 master（修复前）版本的 find_unfused_segments，作为模糊回归的基线，不依赖 git。

    基线取自 master 提交 b23694df（该文件在 master 上唯一一次变更），算法体原样内嵌；
    对同一实例调用 ``MODULE.GraphAnalyzer.find_unfused_segments`` 即为修复版。
    若 master 侧接口改名导致此处 AttributeError，说明基线已过期，需同步更新。
    """

    def find_unfused_segments(self):
        topo = self._topological_sort()
        compute = [
            (name, self.node_map[name])
            for name in topo
            if name in self.node_map
            and MODULE.is_compute_op(self.node_map[name].op_type, self.trivial_types)
            and self.node_map[name].op_type not in MODULE.CUBE_OP_TYPES
        ]
        adj = self._build_adjacency()
        segments = []
        used = set()
        i = 0
        while i < len(compute):
            if compute[i][0] not in used:
                j = i
                seg_names = [compute[i][0]]
                seg_cats = [
                    MODULE.classify_op_for_fusion(
                        compute[i][1].op_type, compute[i][1].name
                    )
                ]
                while j + 1 < len(compute) and compute[j + 1][0] not in used:
                    candidate = compute[j + 1]
                    cand_name, cand_node = candidate[0], candidate[1]
                    cand_cat = MODULE.classify_op_for_fusion(
                        cand_node.op_type, cand_node.name
                    )
                    connected = any(
                        cand_name in adj.get(sn, set())
                        or sn in adj.get(cand_name, set())
                        for sn in seg_names
                    )
                    if not connected:
                        break
                    can_fuse = any(
                        MODULE.can_vertically_fuse(seg_cats[k], cand_cat)
                        or MODULE.can_vertically_fuse(cand_cat, seg_cats[k])
                        for k in range(len(seg_cats))
                    )
                    if not can_fuse:
                        break
                    seg_names.append(cand_name)
                    seg_cats.append(cand_cat)
                    j += 1
                if len(seg_names) >= 2:
                    has_unfused = any(
                        not self.node_map[sn].is_fused for sn in seg_names
                    )
                    if has_unfused:
                        for sn in seg_names:
                            used.add(sn)
                        self._append_segment(segments, seg_names)
                i = j + 1
            else:
                i += 1

        consumer_groups = MODULE.defaultdict(list)
        for name, _ in compute:
            if name not in used:
                for dst in adj.get(name, set()):
                    consumer_groups[dst].append(name)
        for producers in consumer_groups.values():
            available = [p for p in producers if p not in used]
            if len(available) >= 2:
                cats = [
                    MODULE.classify_op_for_fusion(
                        self.node_map[p].op_type, self.node_map[p].name
                    )
                    for p in available
                ]
                first_cat = cats[0]
                if all(MODULE.can_horizontally_fuse(first_cat, c) for c in cats[1:]):
                    for p in available:
                        used.add(p)
                    self._append_segment(segments, available)

        segments.sort(
            key=lambda x: x["ratio_pct"] if x["ratio_pct"] > 0 else x["total_us"],
            reverse=True,
        )
        return segments

    def transitive_adjacency(self):
        """测试侧只读访问透传邻接表（即 ``_build_adjacency()`` 的无参调用结果）。"""
        return self._build_adjacency()


def _node(op_type: str, name: str, inputs) -> str:
    body = "\n".join(f'    input: "{inp}"' for inp in inputs)
    return f'  node {{\n    op_type: "{op_type}"\n    name: "{name}"\n{body}\n    output: "{name}:0"\n  }}\n'


def _graph(*nodes: str) -> str:
    return 'ir_version: "1"\ngraph {\n' + "".join(nodes) + "}\n"


def _analyzer(pbtxt: str) -> "_MasterGraphAnalyzer":
    """解析 pbtxt 文本并构造 analyzer。"""
    return _MasterGraphAnalyzer(_TextPbtxtParser().parse_text(pbtxt), "pbtxt")


def _segments(pbtxt: str):
    """返回 (analyzer, 修复版 find_unfused_segments 的结果)。"""
    analyzer = _analyzer(pbtxt)
    return analyzer, MODULE.GraphAnalyzer.find_unfused_segments(analyzer)


def _direct_adj(nodes):
    """只按节点 inputs 建的真实直接邻接表（测试侧独立实现，作为校验真值）。"""
    names = {n.name for n in nodes}
    adj = {}
    for n in nodes:
        for inp in n.inputs:
            src = inp.split(":")[0]
            if src in names:
                adj.setdefault(src, set()).add(n.name)
    return adj


class UnfusedSegmentsRealEdgeTest(unittest.TestCase):
    """缺陷 A / B 的定向场景。"""

    def test_real_edge_blocked_in_topo_order_is_not_missed(self):
        """缺陷 A：Gelu→Greater 直连，中间夹着不连通的 Cast 时不应漏掉 Gelu。"""
        data = [_node("Data", name, []) for name in ("x", "y", "z", "w")]
        pbtxt = _graph(
            *data,
            _node("Gelu", "gelu0", ["x:0"]),
            _node("Cast", "castA", ["y:0"]),
            _node("Cast", "castB", ["z:0"]),
            _node("Greater", "greater0", ["gelu0:0"]),
            _node("Mul", "mul0", ["greater0:0", "w:0"]),
        )
        _, segs = _segments(pbtxt)
        chains = [seg["nodes"] for seg in segs]
        self.assertIn(["gelu0", "greater0", "mul0"], chains, chains)

    def test_two_disconnected_subgraphs_both_reported(self):
        """缺陷 A：两条互不相连的子图在拓扑序上交错时，两条都要报出。"""
        data = [_node("Data", name, []) for name in ("a", "b")]
        pbtxt = _graph(
            *data,
            _node("Cast", "castA", ["a:0"]),
            _node("Cast", "castB", ["b:0"]),
            _node("Add", "addA", ["castA:0", "a:0"]),
            _node("Mul", "mulB", ["castB:0", "b:0"]),
        )
        _, segs = _segments(pbtxt)
        chains = [seg["nodes"] for seg in segs]
        self.assertIn(["castA", "addA"], chains, chains)
        self.assertIn(["castB", "mulB"], chains)
        self.assertNotIn(["castA", "castB"], chains, "不连通的 Cast→Cast 不得成段")

    def test_every_reported_segment_is_connected_by_real_edges(self):
        """缺陷 B：报出的每一段，相邻成员之间必须存在真实直接边（不依赖透传）。"""
        data = [_node("Data", name, []) for name in ("x", "y")]
        pbtxt = _graph(
            *data,
            _node("Cast", "castA", ["x:0"]),
            _node("Cast", "castB", ["y:0"]),
            _node("Add", "addA", ["castA:0", "x:0"]),
            # mulA 在 castA 的透传下游里，但真实边不直连
            _node("Mul", "mulA", ["addA:0", "x:0"]),
            _node("Mul", "mulB", ["castB:0", "y:0"]),
        )
        analyzer, segs = _segments(pbtxt)
        direct = _direct_adj(analyzer.flat_nodes)
        self.assertTrue(segs, "应至少报出一段")
        for seg in segs:
            names = seg["nodes"]
            for a, b in zip(names, names[1:]):
                self.assertIn(b, direct.get(a, set()), f"{a}→{b} 不是真实边: {names}")

    def test_chain_through_trivial_node_is_kept(self):
        """穿 trivial 节点（Add→Identity→Relu）的可融链不得丢。"""
        data = [_node("Data", "x", []), _node("Data", "y", [])]
        pbtxt = _graph(
            *data,
            _node("Add", "addA", ["x:0", "y:0"]),
            _node("Identity", "idT", ["addA:0"]),
            _node("Relu", "reluA", ["idT:0"]),
        )
        analyzer, segs = _segments(pbtxt)
        self.assertIn(
            "reluA",
            analyzer.transitive_adjacency().get("addA", set()),
            "邻接表应穿 Identity 连到 reluA",
        )
        self.assertIn(
            ["addA", "reluA"],
            [seg["nodes"] for seg in segs],
            [seg["nodes"] for seg in segs],
        )

    def test_operands_of_same_binop_are_not_a_parallel_group(self):
        """缺陷 B：同一个二元运算的两个操作数不是并行组（旧版报成 gelu∥castX）。"""
        data = [_node("Data", name, []) for name in ("x", "y")]
        pbtxt = _graph(
            *data,
            _node("Gelu", "gelu0", ["x:0"]),
            _node("Identity", "idT", ["gelu0:0"]),  # 透传后 gelu0 也"直达" mul0
            _node("Cast", "castX", ["y:0"]),
            _node("Mul", "mul0", ["idT:0", "castX:0"]),
        )
        analyzer, segs = _segments(pbtxt)
        transitive = analyzer.transitive_adjacency()
        self.assertEqual(
            transitive.get("gelu0", set()) & {"mul0"},
            {"mul0"},
            "前置：透传表确实把 gelu0 连到 mul0",
        )
        pairs = [seg["nodes"] for seg in segs if len(seg["nodes"]) == 2]
        self.assertNotIn(["gelu0", "castX"], pairs, "操作数对不得报成并行段")
        self.assertNotIn(["castX", "gelu0"], pairs)


class ReviewFindingsTest(unittest.TestCase):
    """对应代码评审意见的场景。"""

    def test_chain_head_not_lost_when_binary_op_has_more_data_inputs(self):
        """链头是二元算子（两个 Data 输入）时不得被截断成 [a1, a2]。"""
        data = [_node("Data", name, []) for name in ("x", "y", "z")]
        pbtxt = _graph(
            *data,
            _node("Add", "a0", ["x:0", "y:0"]),
            _node("Relu", "a1", ["a0:0"]),
            _node("Mul", "a2", ["a1:0", "z:0"]),
        )
        _, segs = _segments(pbtxt)
        self.assertIn(
            ["a0", "a1", "a2"],
            [seg["nodes"] for seg in segs],
            [seg["nodes"] for seg in segs],
        )

    def test_parallel_group_with_real_edge_between_members_is_not_reported(self):
        """并行组成员间有真实边（castX 依赖 gelu0）时不得报为并行段。"""
        data = [_node("Data", name, []) for name in ("x", "y")]
        pbtxt = _graph(
            *data,
            _node("Gelu", "gelu0", ["x:0"]),
            _node("Cast", "castX", ["gelu0:0"]),
            _node("MatMul", "mul0", ["gelu0:0", "castX:0"]),
        )
        analyzer, segs = _segments(pbtxt)
        adj = analyzer.transitive_adjacency()
        parallel = []
        for seg in segs:
            names = seg["nodes"]
            is_chain = all(b in adj.get(a, ()) for a, b in zip(names, names[1:]))
            if not is_chain:
                parallel.append(seg)
        self.assertFalse(
            any(sorted(seg["nodes"]) == ["castX", "gelu0"] for seg in parallel),
            [seg["nodes"] for seg in parallel],
        )

    def test_true_parallel_group_still_reported(self):
        """对照：成员间无真实边（各自来自不同 Data）的真并行组仍要报出。"""
        data = [_node("Data", name, []) for name in ("x", "y")]
        pbtxt = _graph(
            *data,
            _node("Gelu", "gelu0", ["x:0"]),
            _node("Cast", "castX", ["y:0"]),
            _node("MatMul", "mul0", ["gelu0:0", "castX:0"]),
        )
        _, segs = _segments(pbtxt)
        self.assertIn(
            ["castX", "gelu0"],
            [sorted(seg["nodes"]) for seg in segs],
            [seg["nodes"] for seg in segs],
        )


class ReviewRound2Test(unittest.TestCase):
    """第二轮评审意见对应的场景。"""

    def test_attached_segment_is_minimal_and_declares_shared_nodes(self):
        """分叉落选的孤儿只报"接点 + 孤儿"，与宿主链共用的接点列在 shared_nodes。"""
        data = [_node("Data", "x", [])]
        fork = _graph(
            *data,
            _node("Cast", "cx", ["x:0"]),
            _node("Add", "a0", ["cx:0"]),
            _node("Cast", "c1", ["a0:0"]),
            _node("Cast", "c2", ["a0:0"]),  # 落选分支：上游 a0 已在链 [cx, a0, c1]
        )
        _, segs = _segments(fork)
        self.assertIn(["cx", "a0", "c1"], [seg["nodes"] for seg in segs])
        self.assertIn(["a0", "c2"], [seg["nodes"] for seg in segs])
        self.assertNotIn(["cx", "a0", "c2"], [seg["nodes"] for seg in segs])
        by_nodes = {tuple(seg["nodes"]): seg["shared_nodes"] for seg in segs}
        self.assertEqual(by_nodes[("cx", "a0", "c1")], ["a0"])
        self.assertEqual(by_nodes[("a0", "c2")], ["a0"])
        # 汇入点：报 [a1, m0]，共用 m0
        join = _graph(
            _node("Data", "x", []),
            _node("Data", "y", []),
            _node("Cast", "c0", ["x:0"]),
            _node("Add", "a0", ["c0:0"]),
            _node("Add", "a1", ["y:0"]),
            _node("Mul", "m0", ["a0:0", "a1:0"]),
        )
        _, segs = _segments(join)
        by_nodes = {tuple(seg["nodes"]): seg["shared_nodes"] for seg in segs}
        self.assertEqual(by_nodes.get(("c0", "a0", "m0")), ["m0"])
        self.assertEqual(by_nodes.get(("a1", "m0")), ["m0"])

    def test_trivial_consumer_does_not_form_parallel_group(self):
        """只共同喂给 trivial 中间节点（NoOp）的两个生产者不算并行组。"""
        pbtxt = _graph(
            _node("Data", "x", []),
            _node("Data", "y", []),
            _node("Gelu", "g0", ["x:0"]),
            _node("Cast", "c0", ["y:0"]),
            _node("NoOp", "n0", ["g0:0", "c0:0"]),
        )
        _, segs = _segments(pbtxt)
        pairs = [sorted(seg["nodes"]) for seg in segs if len(seg["nodes"]) == 2]
        self.assertNotIn(["c0", "g0"], pairs, [seg["nodes"] for seg in segs])
        # 对照：同一对生产者喂给 compute 消费者时仍是并行组
        real = _graph(
            _node("Data", "x", []),
            _node("Data", "y", []),
            _node("Gelu", "g0", ["x:0"]),
            _node("Cast", "c0", ["y:0"]),
            _node("MatMul", "m0", ["g0:0", "c0:0"]),
        )
        _, segs = _segments(real)
        self.assertIn(["c0", "g0"], [sorted(seg["nodes"]) for seg in segs])

    def test_reported_size_stays_linear_on_diamond_chain(self):
        """n 个菱形串联时输出规模保持线性（1 条主链 + n 个两节点接段）。"""
        count = 300
        parts = [_node("Data", "x", [])]
        cur = "x:0"
        for i in range(count):
            parts.append(_node("Add", f"l{i}", [cur]))
            parts.append(_node("Mul", f"r{i}", [cur]))
            parts.append(_node("Add", f"s{i}", [f"l{i}:0", f"r{i}:0"]))
            cur = f"s{i}:0"
        _, segs = _segments(_graph(*parts))
        slots = sum(len(seg["nodes"]) for seg in segs)
        self.assertLessEqual(slots, 4 * count, [seg["nodes"] for seg in segs][:10])


class ReviewRound3Test(unittest.TestCase):
    """第三轮评审意见对应的场景。"""

    def test_used_best_successor_falls_back_to_other_branch(self):
        """最优后继已被其它链占用时不能就此停住：x0→b0 的 b0 已在链 [a0, b0, b1] 里，
        x0 已融合但 y0 未融合，[x0, y0] 仍须报出。
        """
        pbtxt = _graph(
            _node("Data", "d0", []),
            _node("Data", "d1", []),
            _node("Add", "a0", ["d0:0"]),
            _node("autofused_add", "x0", ["d1:0"]),
            _node("autofused_add", "b0", ["a0:0", "x0:0"]),
            _node("autofused_add", "b1", ["b0:0"]),
            _node("Relu", "y0", ["x0:0"]),
        )
        _, segs = _segments(pbtxt)
        self.assertIn(["x0", "y0"], [seg["nodes"] for seg in segs])

    def test_chain_not_split_when_best_successor_is_used(self):
        """全未融合：x0→b0→b1→b2 与 x0→y0→z0，b0 被主链占用后应沿 y0 继续取整条
        [x0, y0, z0]，而不是拆成 [y0, z0] + [x0, b0]。
        """
        pbtxt = _graph(
            _node("Data", "d0", []),
            _node("Data", "d1", []),
            _node("Add", "a0", ["d0:0"]),
            _node("Add", "x0", ["d1:0"]),
            _node("Mul", "b0", ["a0:0", "x0:0"]),
            _node("Mul", "b1", ["b0:0"]),
            _node("Mul", "b2", ["b1:0"]),
            _node("Relu", "y0", ["x0:0"]),
            _node("Relu", "z0", ["y0:0"]),
        )
        _, segs = _segments(pbtxt)
        self.assertIn(["x0", "y0", "z0"], [seg["nodes"] for seg in segs])


class _DeterministicRng:
    """测试用的确定性伪随机源（sha256 计数器模式），只为固定模糊回归的图集。"""

    def __init__(self, seed: int):
        self._seed = seed
        self._counter = 0

    def _below(self, bound: int) -> int:
        """返回 [0, bound) 内的整数（bound 须大于 0）。"""
        if bound <= 0:
            raise ValueError("bound must be positive")
        digest = hashlib.sha256(f"{self._seed}:{self._counter}".encode()).digest()
        self._counter += 1
        return int.from_bytes(digest[:8], "big") % bound

    def randint(self, low: int, high: int) -> int:
        return low + self._below(high - low + 1)

    def randrange(self, stop: int) -> int:
        return self._below(stop)

    def choice(self, seq):
        return seq[self._below(len(seq))]


_FUZZ_OPS = [
    "Cast",
    "Mul",
    "Add",
    "Sub",
    "Gelu",
    "Greater",
    "ReduceSum",
    "Rsqrt",
    "RealDiv",
    "Cast",
    "Mul",
    "Add",
    "Mul",
    "Cast",
    "MatMul",
    "Const",
    "Sigmoid",
]
_FUZZ_SEED = 20261222
_FUZZ_GRAPHS = 80


def _random_graph(rng: _DeterministicRng) -> str:
    """生成一张随机图：算子类型随机，输入随机指向更早的节点。"""
    parts = []
    for k in range(rng.randint(3, 20)):
        op = rng.choice(_FUZZ_OPS)
        inputs = []
        if op != "Const":
            for _ in range(rng.choice([1, 1, 2, 2, 3])):
                if k and rng.randrange(100) < 85:
                    inputs.append(f"n{rng.randrange(k)}:0")
        parts.append(_node(op, f"n{k}", inputs))
    return _graph(*parts)


def _covered_and_false(segs, direct):
    """返回 (真实直接边连通的有效段所覆盖的节点集合, 不连通的段数)。"""
    covered = set()
    false_count = 0
    for seg in segs:
        names = seg["nodes"]
        is_valid = all(b in direct.get(a, ()) for a, b in zip(names, names[1:]))
        if is_valid:
            covered.update(names)
        else:
            false_count += 1
    return covered, false_count


def _shared_nodes_violations(segs) -> list:
    """返回 shared_nodes 声明与实际共用节点不一致的段。"""
    bad = []
    for idx, seg in enumerate(segs):
        declared = set(seg.get("shared_nodes", []))
        others = set()
        for j, other in enumerate(segs):
            if j != idx:
                others.update(other["nodes"])
        actual = {name for name in seg["nodes"] if name in others}
        if declared != actual:
            bad.append((seg["nodes"], sorted(declared), sorted(actual)))
    return bad


class UnfusedSegmentsRegressionTest(unittest.TestCase):
    """随机图模糊回归：修复后有效段覆盖的节点是修复前的超集，且零假段；
    基线为内嵌的 master 版本算法。
    """

    def test_fix_is_superset_of_master_and_has_no_false_segments(self):
        rng = _DeterministicRng(_FUZZ_SEED)
        lost_total = 0
        false_before = 0
        false_after = 0
        shared_bad = []
        for _ in range(_FUZZ_GRAPHS):
            analyzer = _analyzer(_random_graph(rng))
            direct = _direct_adj(analyzer.flat_nodes)
            before, false_cnt = _covered_and_false(
                analyzer.find_unfused_segments(), direct
            )
            after_segs = MODULE.GraphAnalyzer.find_unfused_segments(analyzer)
            after, false_cnt_after = _covered_and_false(after_segs, direct)
            lost_total += len(before - after)
            false_before += false_cnt
            false_after += false_cnt_after
            shared_bad.extend(_shared_nodes_violations(after_segs))
        self.assertEqual(lost_total, 0, "修复前有效段覆盖的节点在修复后不得丢失")
        self.assertEqual(false_after, 0, "修复后不得有真实边不连通的段")
        self.assertGreater(
            false_before, 0, "随机图应能在 master 基线上复现假段（否则测试集无区分度）"
        )
        self.assertEqual(shared_bad, [], "shared_nodes 声明必须与实际共用节点一致")
