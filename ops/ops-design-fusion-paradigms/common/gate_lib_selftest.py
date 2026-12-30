#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""gate_lib 的自测套件。

谁检查检查器
------------
核心用例是**故意写坏，库必须拒绝**，而不只是"好闸门能通过"：
  T05 恒过测试、T06 空操作变异、T20 断言太弱 vs T21 变异未触及（v2 的关键区分）、
  T25 误报、T30 偷读未声明部件。

跑法：  python3 gate_lib_selftest.py       （退出码 0 = 全过）

⚠️ 本文件用裸 assert 是**故意**的：它是测试宿主，不是 check 脚本。
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_lib import (  # noqa: E402
    Count,
    Domain,
    GateLibError,
    GateSet,
    Mut,
    Parts,
    Source,
    Verdict,
    bare_assert_count,
    count_matches,
    fixed_decisions_from_agent_def,
    knowledge_path,
    read_line,
    same_code,
    same_code_lines,
)

_results: list[tuple[str, bool, str]] = []


def case(name):
    def deco(fn):
        try:
            fn()
            _results.append((name, True, ""))
        except AssertionError as e:
            _results.append((name, False, f"断言失败: {e}"))
        except Exception as e:  # noqa: BLE001
            _results.append((name, False, f"{type(e).__name__}: {e}"))
        return fn

    return deco


def raises(exc, fn, *, contains: str = ""):
    try:
        fn()
    except exc as e:
        if contains and contains not in str(e):
            raise AssertionError(f"抛了 {exc.__name__} 但消息不含 {contains!r}：{e}")
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"期望 {exc.__name__}，实际抛 {type(e).__name__}: {e}")
    raise AssertionError(f"期望抛 {exc.__name__}，但没抛")


def run_quiet(gates: GateSet, **kw) -> tuple[bool, str]:
    buf = io.StringIO()
    ok = gates.run(exit_on_finish=False, stream=buf, **kw)
    return ok, buf.getvalue()


IR = Source("a = 1\nsync()\nb = 2\nsync()\nc = 3\n", "ir.py")
BASE = Source("x = 0\nsync()\n", "base.py")


def make_parts(**over) -> Parts:
    d = {"ir": IR, "base": BASE}
    d.update(over)
    return Parts(**d)


def drop_sync(s: Source) -> Source:
    return s.with_text(s.text.replace("sync()", "", 1))


# ══════════════════════════════════════════════════════════════════════════
# 一、注册期强制
# ══════════════════════════════════════════════════════════════════════════


@case("T01 · 不给 must_catch ⇒ 注册失败")
def t01():
    gates = GateSet("t01", make_parts())
    raises(GateLibError, lambda: gates.gate("X", inputs=("ir",)), contains="must_catch")


@case("T02 · must_catch=[] ⇒ 注册失败")
def t02():
    gates = GateSet("t02", make_parts())
    raises(
        GateLibError,
        lambda: gates.gate("X", inputs=("ir",), must_catch=[]),
        contains="空列表",
    )


@case("T03 · **不给 inputs ⇒ 注册失败**（v2 新增）")
def t03():
    gates = GateSet("t03", make_parts())
    raises(
        GateLibError,
        lambda: gates.gate("X", inputs=(), must_catch=[("m", lambda p: p)]),
        contains="inputs",
    )


@case("T04 · inputs 含未知部件 / 闸门重名 / 非法 kind ⇒ 注册失败")
def t04():
    gates = GateSet("t04", make_parts())
    raises(
        GateLibError,
        lambda: gates.gate("X", inputs=("nope",), must_catch=[("m", lambda p: p)]),
        contains="未知部件",
    )
    gates.gate(
        "X", inputs=("ir",), must_catch=[("m", lambda p: p.mutate("ir", drop_sync))]
    )(lambda p: Verdict(True))
    raises(
        GateLibError,
        lambda: gates.gate("X", inputs=("ir",), must_catch=[("m", lambda p: p)]),
        contains="重复",
    )
    raises(
        GateLibError,
        lambda: gates.gate(
            "Y", inputs=("ir",), kind="bogus", must_catch=[("m", lambda p: p)]
        ),
        contains="kind",
    )


@case("T05 · 反例格式错 / 缺说明 / 非法 expect ⇒ 注册失败")
def t05():
    gates = GateSet("t05", make_parts())
    raises(
        GateLibError,
        lambda: gates.gate("A", inputs=("ir",), must_catch=[lambda p: p]),
        contains="Mut",
    )
    raises(
        GateLibError,
        lambda: gates.gate("B", inputs=("ir",), must_catch=[("", lambda p: p)]),
        contains="说明",
    )
    raises(
        GateLibError,
        lambda: gates.gate(
            "C", inputs=("ir",), must_catch=[("m", lambda p: p, "boom")]
        ),
        contains="expect",
    )


# ══════════════════════════════════════════════════════════════════════════
# 二、坏闸门必须被逮到
# ══════════════════════════════════════════════════════════════════════════


@case("T10 · 恒过测试 ⇒ 自测失败、不计入验收、整体不通过")
def t10():
    gates = GateSet("t10", make_parts())

    @gates.gate(
        "ALWAYS",
        "恒真（故意写坏）",
        inputs=("ir",),
        must_catch=[("删一个 sync()", lambda p: p.mutate("ir", drop_sync))],
    )
    def _(p):
        return Verdict(True, evidence="const")  # evidence 也恒定

    ok, txt = run_quiet(gates)
    assert ok is False
    assert "不计入验收" in txt, txt


@case("T11 · 空操作变异（各部件取值未变）⇒ 被识别")
def t11():
    gates = GateSet("t11", make_parts())

    @gates.gate(
        "N",
        "d",
        inputs=("ir",),
        must_catch=[("假装改了点什么", lambda p: p.mutate("ir", lambda s: s))],
    )
    def _(p):
        return Verdict(
            p.ir.text.count("sync()") == 2, evidence=p.ir.text.count("sync()")
        )

    ok, txt = run_quiet(gates)
    assert ok is False
    assert "空操作" in txt, txt


@case("T10b · ★ 正例已 FAIL 时，反例自测**不得**显示为通过（平凡通过没有证据力）")
def t10b():
    gates = GateSet("t10b", make_parts())

    @gates.gate(
        "F",
        "正例就不成立",
        inputs=("ir",),
        must_catch=[("删一个 sync()", lambda p: p.mutate("ir", drop_sync))],
    )
    def _(p):
        n = p.ir.text.count("sync()")
        return Verdict(n == 99, evidence=n)

    ok, txt = run_quiet(gates)
    assert ok is False
    assert "不构成证据" in txt, f"未标注自测无效：{txt}"
    assert "✓ 自测" not in txt, "★ 正例 FAIL 时不得给自测打勾"


@case("T12 · 闸门返回非 Verdict ⇒ 报错")
def t12():
    gates = GateSet("t12", make_parts())
    gates.gate(
        "NB",
        "d",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: True)
    raises(GateLibError, lambda: run_quiet(gates), contains="必须返回 Verdict")


@case("T13 · Verdict.ok 非 bool ⇒ 报错")
def t13():
    raises(GateLibError, lambda: Verdict(1), contains="必须是 bool")


@case("T14 · 变异函数抛错 / 不返回 Parts ⇒ 记为自测失败")
def t14():
    def boom(_p):
        raise ValueError("变异写坏了")

    gates = GateSet("t14", make_parts())
    gates.gate(
        "A",
        "d",
        inputs=("ir",),
        must_catch=[("会炸", boom), ("返回错类型", lambda p: "not-parts")],
    )(lambda p: Verdict(True, evidence=1))
    ok, txt = run_quiet(gates)
    assert ok is False
    assert "变异函数自身抛错" in txt and "必须返回 Parts" in txt, txt


# ══════════════════════════════════════════════════════════════════════════
# 三、★ v2 核心：evidence 区分「断言太弱」与「变异未触及」
# ══════════════════════════════════════════════════════════════════════════


@case("T20 · evidence 变了但仍 PASS ⇒ 判**断言太弱**")
def t20():
    gates = GateSet("t20", make_parts())

    @gates.gate(
        "W",
        "只看长度>0（太弱）",
        inputs=("ir",),
        must_catch=[("删一个 sync()", lambda p: p.mutate("ir", drop_sync))],
    )
    def _(p):
        return Verdict(len(p.ir.text) > 0, evidence=len(p.ir.text))  # evidence 会变

    ok, txt = run_quiet(gates)
    assert ok is False
    assert "该断言太弱" in txt, txt
    assert "变异未触及" not in txt, "不该报成'未触及'"


@case("T21 · ★ evidence 未变 ⇒ 判**变异未触及**，⛔ 不指控断言（v1 会在此诬告）")
def t21():
    gates = GateSet("t21", make_parts())

    # 闸门只读 ir；反例却去改 base ⇒ 该闸门根本看不到
    @gates.gate(
        "A1t",
        "只读 ir",
        inputs=("ir",),
        must_catch=[("改 base（本闸门不读它）", lambda p: p.mutate("base", drop_sync))],
    )
    def _(p):
        n = p.ir.text.count("sync()")
        return Verdict(n == 2, evidence=n)

    ok, txt = run_quiet(gates)
    assert ok is False, "无效反例仍应导致不计入验收"
    assert "变异未触及该闸门" in txt, txt
    assert "无效反例" in txt, txt
    assert "该断言太弱" not in txt, "★ 不得指控断言 —— 这正是 v1 的诬告行为"
    assert "'base'" in txt, "应指出变异动的是哪个部件"


@case(
    "T21b · ★ evidence 未变但变异动了**声明读取**的部件 ⇒ 判「不自洽」，⛔ 不得判「未触及」"
)
def t21b():
    gates = GateSet("t21b", make_parts())

    # 闸门声明读 ir+base，但 evidence 只放了 ir 的量（取粗）⇒ 改 base 时 evidence 不变
    @gates.gate(
        "COARSE",
        "evidence 取粗（漏掉 base 的量）",
        inputs=("ir", "base"),
        must_catch=[
            ("改 base（本闸门**声明**要读它）", lambda p: p.mutate("base", drop_sync))
        ],
    )
    def _(p):
        a, b = p.ir.text.count("sync()"), p.base.text.count("sync()")
        return Verdict(a >= b, evidence=a)  # ← evidence 里没有 b

    ok, txt = run_quiet(gates)
    assert ok is False
    assert "不自洽" in txt, txt
    assert "变异未触及" not in txt, "★ 不得洗成'未触及' —— 那会放过真·弱断言"
    assert "'base'" in txt, txt


@case("T41b · ★ requires 看 counted 而非 passed —— 前置恒过时后继必须被挡")
def t41b():
    gates = GateSet("t41b", make_parts())
    gates.gate(
        "PRE",
        "恒真（正例 PASS 但自测必失败）",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: Verdict(True, evidence="const"))
    gates.gate(
        "POST",
        "依赖 PRE",
        inputs=("ir",),
        requires=("PRE",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: Verdict(True, evidence=1))
    ok, txt = run_quiet(gates)
    assert ok is False
    assert "[SKIP] POST" in txt, f"前置自测未过时后继应被挡：{txt}"
    raises(GateLibError, lambda: gates.claim("POST"), contains="跳过")


@case(
    "T21c · ★ evidence 含 NaN / 大数组 / 自定义 repr 时必须精确比较（三个真实坑的回归）"
)
def t21c():
    import numpy as np
    from gate_lib import _safe_eq

    nan = float("nan")
    # 坑① NaN：`nan == nan` 为 False ⇒ 会被判「evidence 变了」⇒ 诬告断言太弱
    assert _safe_eq((nan, 1.0), (nan, 1.0)) is True
    assert _safe_eq((nan,), (1.0,)) is False
    # 坑② numpy repr 截断：中间差一个值的大数组 repr 相同 ⇒ 真·弱断言被洗成「未触及」
    a = np.arange(10000.0)
    b = a.copy()
    b[5000] = -999.0
    assert repr(a) == repr(b), "本用例失去意义：该 numpy 版本 repr 未截断"
    assert _safe_eq((a,), (b,)) is False, "★ 大数组差异必须被识别"
    assert _safe_eq((np.array([nan, 1.0]),), (np.array([nan, 1.0]),)) is True
    # 坑③ 自定义 repr：Source 的 repr 只印 origin+长度 ⇒ 同长不同内容会被判相等
    assert _safe_eq(Source("aaa", "x"), Source("bbb", "x")) is False


@case("T21d · evidence 含 repr 被截断的不可比较对象 ⇒ 报错而非静默误判")
def t21d():
    from gate_lib import _safe_eq

    class Opaque:
        def __repr__(self):
            return "<Opaque a, b, ...>"

    raises(GateLibError, lambda: _safe_eq(Opaque(), Opaque()), contains="截断")


@case("T63 · results() 是公开只读入口；PASS 的闸门 evidence 也印出来（验收要求可对账）")
def t63():
    gates = GateSet("t63", make_parts())
    gates.gate(
        "OK",
        "d",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: Verdict(p.ir.text.count("sync()") == 2, evidence=("n", 2)))
    ok, txt = run_quiet(gates)
    assert ok is True, txt
    assert "闸门证据" in txt and "('n', 2)" in txt, f"PASS 的 evidence 未印出：{txt}"
    r = gates.results()
    assert r["OK"]["evidence"] == ("n", 2) and r["OK"]["counted"] is True, r


@case("T64 · 多条闸门倒在**同一条异常**上 ⇒ 单独诊断「是被检对象/脚本坏了」")
def t64():
    gates = GateSet("t64", make_parts())

    def boom(p):
        raise AttributeError("Grid 没有 zero_probe 字段")

    for n in ("A", "B", "C", "D"):
        gates.gate(
            n,
            "d",
            inputs=("ir",),
            must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
        )(boom)
    ok, txt = run_quiet(gates)
    assert ok is False
    assert "倒在同一条异常上" in txt and "被检对象或本脚本自身坏了" in txt, txt


@case("T65 · ★ 不可达类断言：反例动了输入域却没触发 ⇒ 必须同时给出「域取窄了」这一读法")
def t65():
    parts = Parts(dom=(1, 10))
    gates = GateSet("t65", parts, domain_parts=("dom",))

    @gates.gate(
        "U",
        "域内无负数",
        inputs=("dom",),
        kind="unreachability",
        must_catch=[
            (
                "放大域，但**放的方向不对**（仍无负数）",
                lambda p: p.mutate("dom", lambda d: (1, 40)),
            )
        ],
    )
    def _(p):
        lo, hi = p.dom
        return Verdict(sum(1 for i in range(lo, hi) if i < 0) == 0, evidence=0)

    ok, txt = run_quiet(gates)
    assert ok is False
    assert "两种可能，库分不开" in txt, txt
    assert "域取窄了" in txt and "不得据此写「已证明不可达」" in txt, txt


@case("T22 · 有效闸门 + 有效反例 ⇒ 整体通过")
def t22():
    gates = GateSet("t22", make_parts())

    @gates.gate(
        "S16",
        "sync() 恰 2 处",
        inputs=("ir",),
        must_catch=[
            ("删一个", lambda p: p.mutate("ir", drop_sync)),
            (
                "多加一个",
                lambda p: p.mutate("ir", lambda s: s.with_text(s.text + "sync()\n")),
            ),
        ],
    )
    def _(p):
        n = p.ir.text.count("sync()")
        return Verdict(n == 2, evidence=n)

    ok, txt = run_quiet(gates)
    assert ok is True, txt
    assert "计入验收 1/1" in txt, txt


# ══════════════════════════════════════════════════════════════════════════
# 四、must_not_catch（防误报）与 expect
# ══════════════════════════════════════════════════════════════════════════


@case("T25 · must_not_catch 被误报 ⇒ 判**该断言误报**")
def t25():
    gates = GateSet("t25", make_parts())

    # 朴素扫描：注释里写 sync() 也算 —— 范式明许注释里写，属误报
    @gates.gate(
        "SCAN",
        "全文最多 2 处 sync()",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
        must_not_catch=[
            (
                "在**注释**里写 sync()（范式明许）",
                lambda p: p.mutate(
                    "ir", lambda s: s.with_text(s.text + "# sync() 只是注释\n")
                ),
            )
        ],
    )
    def _(p):
        n = p.ir.text.count("sync()")
        return Verdict(n == 2, evidence=n)

    ok, txt = run_quiet(gates)
    assert ok is False
    assert "该断言误报" in txt, txt


@case("T26 · must_not_catch 正常（不被抓）⇒ 通过")
def t26():
    gates = GateSet("t26", make_parts())

    @gates.gate(
        "SCAN2",
        "代码域最多 2 处 sync()",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
        must_not_catch=[
            (
                "注释里写 sync()",
                lambda p: p.mutate(
                    "ir", lambda s: s.with_text(s.text + "# sync() 只是注释\n")
                ),
            )
        ],
    )
    def _(p):
        code = [line for line in p.ir.lines() if not line.lstrip().startswith("#")]
        n = sum(line.count("sync()") for line in code)
        return Verdict(n == 2, evidence=n)

    ok, txt = run_quiet(gates)
    assert ok is True, txt
    assert "[不该抓]" in txt and "仍 PASS ✓" in txt, txt


@case("T27 · expect='assert' 却靠崩溃逮到 ⇒ 自测失败；声明 expect='raise' 后放行")
def t27():
    def crashy(p):
        n = p.ir.text.count("sync()")
        if n != 2:
            raise RuntimeError("崩了而不是断言")
        return Verdict(True, evidence=n)

    gates = GateSet("t27a", make_parts())
    gates.gate(
        "E",
        "d",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(crashy)
    ok, txt = run_quiet(gates)
    assert ok is False, txt
    assert "由**异常**给出而非断言" in txt, txt

    other_gates = GateSet("t27b", make_parts())
    other_gates.gate(
        "E",
        "d",
        inputs=("ir",),
        must_catch=[Mut("删一个", lambda p: p.mutate("ir", drop_sync), "raise")],
    )(crashy)
    ok2, txt2 = run_quiet(other_gates)
    assert ok2 is True, txt2


# ══════════════════════════════════════════════════════════════════════════
# 五、读取审计
# ══════════════════════════════════════════════════════════════════════════


@case("T30 · 闸门偷读未声明的部件 ⇒ 报错（堵住诬告的根因）")
def t30():
    gates = GateSet("t30", make_parts())

    @gates.gate(
        "SNEAK",
        "声明只读 ir，实际也读 base",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )
    def _(p):
        _ = p.base.text  # ← 未声明
        return Verdict(True, evidence=1)

    raises(GateLibError, lambda: run_quiet(gates), contains="未声明")


@case("T31 · Parts 不可变；mutate 未知 key 报错；mutated_key 可查")
def t31():
    p = make_parts()
    raises(GateLibError, lambda: setattr(p, "ir", None), contains="不可变")
    raises(GateLibError, lambda: p.mutate("nope", lambda x: x), contains="没有部件")
    q = p.mutate("base", drop_sync)
    assert q.mutated_key == "base"
    assert p.mutated_key is None
    assert q.ir is p.ir


# ══════════════════════════════════════════════════════════════════════════
# 六、kind 提示（不可达 / 存在性）
# ══════════════════════════════════════════════════════════════════════════


@case("T35 · kind='unreachability' 但未声明 domain_parts ⇒ 告警")
def t35():
    gates = GateSet("t35", make_parts())

    @gates.gate(
        "U",
        "X 不可达",
        inputs=("ir",),
        kind="unreachability",
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )
    def _(p):
        return Verdict(p.ir.text.count("zzz") == 0, evidence=p.ir.text.count("zzz"))

    _ok, txt = run_quiet(gates)
    assert "未声明 domain_parts" in txt, txt


@case("T36 · kind='unreachability' 的反例没动输入域 ⇒ 告警（移植 B 的实证形态）")
def t36():
    parts = Parts(ir=IR, dom=(1, 10))
    gates = GateSet("t36", parts, domain_parts=("dom",))

    @gates.gate(
        "U",
        "在域内 X 不可达",
        inputs=("ir", "dom"),
        kind="unreachability",
        must_catch=[("只动算术（不动域）", lambda p: p.mutate("ir", drop_sync))],
    )
    def _(p):
        lo, hi = p.dom
        bad = sum(1 for i in range(lo, hi) if i < 0)
        return Verdict(bad == 0, evidence=(bad, p.ir.text.count("sync()")))

    _ok, txt = run_quiet(gates)
    assert "未触及 domain_parts" in txt, txt


@case("T37 · 反例作用在输入域上 ⇒ 无告警")
def t37():
    parts = Parts(dom=(1, 10))
    gates = GateSet("t37", parts, domain_parts=("dom",))

    @gates.gate(
        "U",
        "域内无负数",
        inputs=("dom",),
        kind="unreachability",
        must_catch=[
            ("★ 把域放大到含负数", lambda p: p.mutate("dom", lambda d: (-5, 10)))
        ],
    )
    def _(p):
        lo, hi = p.dom
        bad = sum(1 for i in range(lo, hi) if i < 0)
        return Verdict(bad == 0, evidence=bad)

    ok, txt = run_quiet(gates)
    assert ok is True, txt
    assert "未触及 domain_parts" not in txt, txt


# ══════════════════════════════════════════════════════════════════════════
# 七、derive / requires / Domain
# ══════════════════════════════════════════════════════════════════════════


@case("T40 · derive 按 parts 实例缓存，只算一次")
def t40():
    calls = []
    gates = GateSet("t40", make_parts())

    @gates.derive
    def parsed(p):
        calls.append(1)
        return p.ir.text.count("sync()")

    @gates.gate(
        "A",
        "d",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )
    def _a(p):
        return Verdict(gates.get("parsed", p) == 2, evidence=gates.get("parsed", p))

    @gates.gate(
        "B",
        "d",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )
    def _b(p):
        return Verdict(gates.get("parsed", p) >= 1, evidence=gates.get("parsed", p))

    run_quiet(gates)
    # 同一 parts 实例被 A、B 各读两次（正例+反例各一），但每个实例只算一次
    assert len(calls) <= 4, f"derive 未缓存，算了 {len(calls)} 次"


@case("T40b · ★ derive 缓存不得按 id(parts) —— GC 后 id 复用会串味（真实 bug 的回归）")
def t40b():
    import gc

    gates = GateSet("t40b", make_parts())

    @gates.derive
    def val(p):
        return p.ir.text

    bad = 0
    for tag in "ABCDEFGHIJKLMNOP":
        q = Parts(ir=Source(tag, "ir.py"), base=BASE)
        if gates.get("val", q) != tag:
            bad += 1
        del q
        gc.collect()
    assert bad == 0, f"{bad}/16 次取到了别的 Parts 的缓存值 ⇒ id 复用串味"


@case("T41 · requires：前置闸门 FAIL ⇒ 后继 SKIP，且 claim 拒绝")
def t41():
    gates = GateSet("t41", make_parts())
    gates.gate(
        "A",
        "会 FAIL",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: Verdict(False, evidence=0))
    gates.gate(
        "B",
        "依赖 A",
        inputs=("ir",),
        requires=("A",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: Verdict(True, evidence=1))
    ok, txt = run_quiet(gates)
    assert ok is False
    assert "[SKIP] B" in txt and "被前置闸门 A 挡住" in txt, txt
    raises(GateLibError, lambda: gates.claim("B"), contains="跳过")


@case("T42 · Domain 多级过滤；describe 打印各级源码")
def t42():
    d = Domain(
        "三级域",
        stages=[
            lambda xs: [x.strip() for x in xs],
            lambda xs: [x for x in xs if x],
            lambda xs: [x for x in xs if "=" in x],
        ],
    )
    assert d.select(["  a=1 ", "  ", "b"]) == ["a=1"]
    t = d.describe()
    assert "第 1 级" in t and "第 3 级" in t, t


@case("T43 · Domain.describe 打印**闭包实际取值**（v1 看不出阈值）")
def t43():
    thr = 18

    def is_formula(line):
        return "=" in line and len(line.strip()) >= thr

    d = Domain("公式主体", is_formula)
    t = d.describe()
    assert "闭包/全局实际取值" in t and "thr=18" in t, t


@case("T44 · 声明了 domain 却没调用 select ⇒ 告警")
def t44():
    d = Domain("D", lambda x: True)
    gates = GateSet("t44", make_parts())

    @gates.gate(
        "A",
        "d",
        inputs=("ir",),
        domain=d,
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )
    def _(p):
        n = p.ir.text.count("sync()")
        return Verdict(n == 2, evidence=n)  # 没用 d.select

    _ok, txt = run_quiet(gates)
    assert "没调用 .select()" in txt, txt


@case("T45 · Domain 参数非法 ⇒ 报错")
def t45():
    raises(GateLibError, lambda: Domain("x"), contains="只能给")
    raises(
        GateLibError,
        lambda: Domain("x", predicate=lambda a: True, stages=[lambda xs: xs]),
        contains="只能给",
    )
    raises(GateLibError, lambda: Domain("x", stages=[]), contains="不能为空")


# ══════════════════════════════════════════════════════════════════════════
# 八、Source / 口径函数
# ══════════════════════════════════════════════════════════════════════════


@case("T50 · same_code：「1 个空格 vs 0 个空格」判为相同")
def t50():
    a = "const int64_t x = f(a, b);        // BKT:545"
    b = "const int64_t x = f(a, b);// BKT:545"
    assert same_code(a, b) is True
    import re as _re

    assert (_re.sub(r" +", " ", a) == _re.sub(r" +", " ", b)) is False, "本用例失去意义"
    assert same_code_lines("a=1\nb=2", "a = 1\n  b = 2") is True
    assert same_code_lines("a=1", "a=1\nb=2") is False


@case("T51 · read_line 吃 Source（**内存**）；空行/栅栏/越界报错；拒收路径")
def t51():
    s = Source("first\n\n```python\nlast\n", "x.md")
    assert read_line(s, 1) == "first"
    raises(GateLibError, lambda: read_line(s, 2), contains="空行")
    raises(GateLibError, lambda: read_line(s, 3), contains="代码栅栏")
    raises(GateLibError, lambda: read_line(s, 99), contains="取不到")
    assert read_line(s, 2, allow_blank=True) == ""
    raises(GateLibError, lambda: read_line("x.md", 1), contains="只接受 Source")


@case("T52 · ★ 变异在内存 ⇒ 口径函数看得到（v1 的路径版会失真）")
def t52():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.py"
        p.write_text("x = 1\n", encoding="utf-8")
        src = Source.from_path(p)
        mutated = src.with_text(src.text + "Divs(a, b)\n")
        assert int(count_matches(r"\bDivs\b", [mutated], control=r"\bx\b")) == 1
        # 磁盘上仍然没有 —— 证明 v1 的路径口径在反例阶段会数到 0
        assert p.read_text(encoding="utf-8").count("Divs") == 0


@case("T53 · count_matches：0 命中且无哑查对照 ⇒ 报错；对照也 0 ⇒ 判方法不可信")
def t53():
    s = Source("import os\nx = 1\n", "a.py")
    raises(GateLibError, lambda: count_matches(r"\bDivs\b", [s]), contains="control")
    raises(
        GateLibError,
        lambda: count_matches(r"\bDivs\b", [s], control=r"\bNope\b"),
        contains="不可信",
    )
    c = count_matches(r"\bDivs\b", [s], control=r"\bimport\b")
    assert int(c) == 0 and "哑查对照" in c.recipe


@case("T54 · Count 语义修正：bool(Count(0)) 为 False、可哈希、Count==Count")
def t54():
    s = Source("x=1\nx=2\ny=3\n", "a.py")
    c = count_matches(r"^x=", [s])
    assert int(c) == 2 and c == 2
    assert bool(count_matches(r"\bzz\b", [s], control=r"^x=")) is False  # v1 为 True
    assert isinstance(hash(c), int)  # v1 不可哈希
    assert (c == count_matches(r"^x=", [s])) is True  # v1 恒 False
    assert "口径" in str(c)


@case("T55 · bare_assert_count 吃 Source；只数真的 assert 语句")
def t55():
    s = Source(
        "# 提到 assert\ns = 'assert x'\nassert 1 == 1\nassert 2 == 2, 'm'\n", "c.py"
    )
    assert int(bare_assert_count(s)) == 2
    raises(GateLibError, lambda: bare_assert_count("c.py"), contains="只接受 Source")


# ══════════════════════════════════════════════════════════════════════════
# 九、manifest / claim / 只跑正例
# ══════════════════════════════════════════════════════════════════════════


@case("T60 · claim 不存在的闸门 ⇒ 报错；未 run 就 claim/manifest ⇒ 报错")
def t60():
    gates = GateSet("t60", make_parts())
    gates.gate(
        "S1",
        "d",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: Verdict(p.ir.text.count("sync()") == 2, evidence=2))
    raises(GateLibError, lambda: gates.claim("S1"), contains="run()")
    raises(GateLibError, lambda: gates.manifest(), contains="run()")
    run_quiet(gates)
    raises(GateLibError, lambda: gates.claim("Gate B8"), contains="没有这个闸门")
    assert "S1" in gates.claim("S1")


@case("T61 · manifest 由注册表渲染，含 inputs 与自测计数")
def t61():
    gates = GateSet("t61", make_parts())
    gates.gate(
        "OK",
        "好闸门",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(
        lambda p: Verdict(
            p.ir.text.count("sync()") == 2, evidence=p.ir.text.count("sync()")
        )
    )
    gates.gate(
        "BAD",
        "恒真",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: Verdict(True, evidence="const"))
    run_quiet(gates)
    m = gates.manifest()
    assert "OK：好闸门 —— 已机检（inputs=['ir']" in m, m
    assert "BAD：恒真 —— 自测未过·不计入" in m, m


@case("T62 · selftests=False 只跑正例（改代码时快速回归）")
def t62():
    gates = GateSet("t62", make_parts())
    gates.gate(
        "A",
        "恒真",
        inputs=("ir",),
        must_catch=[("删一个", lambda p: p.mutate("ir", drop_sync))],
    )(lambda p: Verdict(True, evidence="const"))
    ok, txt = run_quiet(gates, selftests=False)
    assert ok is True, "只跑正例时恒真闸门会通过（这是预期）"
    assert "未跑反例自测" in txt, txt


# ══════════════════════════════════════════════════════════════════════════
# 十、端到端：复刻移植 A 的 D-4（v1 会诬告，v2 必须正确归因）
# ══════════════════════════════════════════════════════════════════════════


@case("T70 · 端到端：改 base 时 D7 逮到、A1t 未触及 —— 两者归因必须不同")
def t70():
    # base 与 ir 的 sync 数相同 ⇒ D7 的"一致性"断言在 pristine 上成立
    parts = Parts(ir=IR, base=Source("x = 0\nsync()\nsync()\n", "base.py"))
    gates = GateSet("t70", parts)

    mut_base = ("改 base 的内容", lambda p: p.mutate("base", drop_sync))

    @gates.gate(
        "D7",
        "ir 与 base 的 sync 数**相等**（差分纪律）",
        inputs=("ir", "base"),
        must_catch=[mut_base],
    )
    def _d7(p):
        a, b = p.ir.text.count("sync()"), p.base.text.count("sync()")
        return Verdict(a == b, evidence=(a, b))

    @gates.gate(
        "A1t",
        "ir 自身 sync 恰 2 处（不读 base）",
        inputs=("ir",),
        must_catch=[mut_base],
    )  # ← 故意配一个够不着的反例
    def _a1t(p):
        n = p.ir.text.count("sync()")
        return Verdict(n == 2, evidence=n)

    ok, txt = run_quiet(gates)
    assert ok is False
    d7_part = txt.split("A1t")[0]
    assert "由断言给出" in d7_part, f"D7 应逮到：{d7_part}"
    a1t_part = txt.split("A1t")[1]
    assert "变异未触及该闸门" in a1t_part, f"A1t 应判'未触及'：{a1t_part}"
    assert "该断言太弱" not in a1t_part, "★ v1 在此诬告 A1t —— v2 不得重蹈"


# ══════════════════════════════════════════════════════════════════════════
# 八、结构/存活类闸门必须真读被检 artifact（v2 新增：治 S1b「手供表哑闸门」）
# ══════════════════════════════════════════════════════════════════════════


def _tblparts(**over) -> Parts:
    d = {"ir": IR, "tbl": Source("rows: ok\n", "hand_table.md")}
    d.update(over)
    return Parts(**d)


@case("T71 · 结构/存活类闸门 inputs 不含 artifact ⇒ 注册失败（④.5 手供表哑闸门）")
def t71():
    # 闸门只读手供表 tbl、不读 ir(artifact) ⇒ 注册期就该挡下（这正是 ④.5 r1 的失败形态）
    gates = GateSet("t71", _tblparts(), artifact_parts=("ir",))
    raises(
        GateLibError,
        lambda: gates.gate(
            "LIVE",
            kind="liveness",
            inputs=("tbl",),
            must_catch=[
                (
                    "改表",
                    lambda p: p.mutate("tbl", lambda s: s.with_text("rows: bad\n")),
                )
            ],
        ),
        contains="artifact",
    )
    # 未声明 artifact_parts 时同样挡下（inputs∩artifact 恒空）
    other_gates = GateSet("t71b", _tblparts())
    raises(
        GateLibError,
        lambda: other_gates.gate(
            "S",
            kind="structural",
            inputs=("tbl",),
            must_catch=[("m", lambda p: p.mutate("tbl", lambda s: s.with_text("x\n")))],
        ),
        contains="artifact",
    )


@case("T72 · 结构类闸门读了 artifact 但无反例变异它 ⇒ 自测失败、不计入")
def t72():
    gates = GateSet("t72", _tblparts(), artifact_parts=("ir",))

    @gates.gate(
        "S",
        "ir 有 2 个 sync 且表说 ok",
        kind="structural",
        inputs=("ir", "tbl"),
        must_catch=[
            (
                "改表让它 FAIL（只动手供表、不动 artifact）",
                lambda p: p.mutate("tbl", lambda s: s.with_text("rows: bad\n")),
            )
        ],
    )
    def _s(p):
        return Verdict(
            p["ir"].text.count("sync()") == 2 and "ok" in p["tbl"].text,
            evidence=(p["ir"].text.count("sync()"), "ok" in p["tbl"].text),
        )

    ok, txt = run_quiet(gates)
    assert ok is False, "全部反例只动手供表、无一动 artifact ⇒ 不该计入"
    assert "artifact 变异检查" in txt, f"应报 artifact 变异检查失败：{txt}"
    assert "不计入验收" in txt, f"应标不计入验收：{txt}"


@case("T73 · 结构类闸门有反例变异 artifact ⇒ 计入")
def t73():
    gates = GateSet("t73", _tblparts(), artifact_parts=("ir",))

    @gates.gate(
        "S",
        "ir 有 2 个 sync",
        kind="structural",
        inputs=("ir",),
        must_catch=[
            ("删一个 sync（动 artifact）", lambda p: p.mutate("ir", drop_sync))
        ],
    )
    def _s(p):
        return Verdict(
            p["ir"].text.count("sync()") == 2, evidence=p["ir"].text.count("sync()")
        )

    ok, txt = run_quiet(gates)
    assert ok is True, f"artifact 被反例变异、闸门正常 ⇒ 应计入：{txt}"


@case("T74 · require_coverage：决策无闸门覆盖 ⇒ 报错（④ group N_REDUCES 缺闸门）")
def t74():
    gates = GateSet("t74", make_parts())
    gates.gate(
        "NUM",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("sync 计数",),
    )(lambda p: Verdict(True, p["ir"].text.count("sync()")))
    # 决策「N_REDUCES」无任何闸门 covers ⇒ 对账报错
    raises(
        GateLibError,
        lambda: gates.require_coverage(["sync 计数", "N_REDUCES"]),
        contains="N_REDUCES",
    )


@case("T75 · require_coverage：决策都被覆盖 ⇒ 通过")
def t75():
    gates = GateSet("t75", make_parts())
    gates.gate(
        "A",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("d1",),
    )(lambda p: Verdict(True, 1))
    gates.gate(
        "B",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("d2",),
    )(lambda p: Verdict(True, 2))
    gates.require_coverage(["d1", "d2"])  # 不抛即通过


# ══════════════════════════════════════════════════════════════════════════
# 十一、require_coverage 的 authority 机检（bn3d 实证缺陷 #20/#21 的机械拦截）
# ══════════════════════════════════════════════════════════════════════════

_AGENT_DEF = """## 固定决策清单

### 步固有决策（与范式无关，任何算子本步都查）

| 决策ID | 决策 | 权威源 | 入 check 的形式 |
|---|---|---|---|
| D_STRUCT | 结构决策甲 | 某 spec | structural |
| D_LIVE | 存活决策乙 | 某 rule | liveness |
| D_ANY | 数值决策丙 | 某 spec | GOLDEN |
| D_REVIEW | 人工决策丁 | 某 rule | reviewer 独立重推 |
| D_NONE | 不入检决策戊 | 某 rule | — |

### 范式相关决策
（本文不枚举）
"""

_AGENT_DEF_OLD_FMT = """## 固定决策清单

### 步固有决策（与范式无关，任何算子本步都查）

| 决策 | 权威源 | 入 check 的形式 |
|---|---|---|
| D_STRUCT | 结构决策甲 | 某 spec | structural |
"""


def _tmp_agent_def(text: str) -> Path:
    f = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8")
    f.write(text)
    f.close()
    return Path(f.name)


@case("T76 · authority 超集：清单漏抄机检必需决策 ⇒ 报错")
def t76():
    auth = _tmp_agent_def(_AGENT_DEF)
    gates = GateSet("t76", make_parts(), artifact_parts=("ir",))
    gates.gate(
        "LIVE",
        inputs=("ir",),
        kind="liveness",
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_LIVE",),
    )(lambda p: Verdict(True, 1))
    gates.gate(
        "NUM",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_ANY",),
    )(lambda p: Verdict(True, 2))
    # 漏抄 D_STRUCT（form=structural 机检必需）⇒ 超集报错
    raises(
        GateLibError,
        lambda: gates.require_coverage(["D_LIVE", "D_ANY"], authority=auth),
        contains="D_STRUCT",
    )


@case("T77 · token 闭合：合并 token / 自造 token ⇒ 报错")
def t77():
    # (a) 合并 token 不在清单 ⇒ 闭合报错（authority 无关）
    gates = GateSet("t77", make_parts())
    gates.gate(
        "NUM",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_STRUCT+D_LIVE",),
    )(lambda p: Verdict(True, 1))
    raises(
        GateLibError,
        lambda: gates.require_coverage(["D_STRUCT"]),
        contains="D_STRUCT+D_LIVE",
    )
    # (b) 合并 token 混进清单顶替原子决策（原子被挤掉）⇒ 超集报错
    auth = _tmp_agent_def(_AGENT_DEF)
    other_gates = GateSet("t77b", make_parts())
    other_gates.gate(
        "NUM",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_STRUCT+D_LIVE", "D_ANY"),
    )(lambda p: Verdict(True, 1))
    raises(
        GateLibError,
        lambda: other_gates.require_coverage(
            ["D_STRUCT+D_LIVE", "D_ANY"], authority=auth
        ),
        contains="D_STRUCT",
    )


@case("T78 · kind 匹配：structural/liveness 决策只被数字·文本闸门覆盖 ⇒ 报错")
def t78():
    auth = _tmp_agent_def(_AGENT_DEF)
    # (a) D_STRUCT（form=structural）只被 invariant 数字闸门覆盖
    gates = GateSet("t78", make_parts(), artifact_parts=("ir",))
    gates.gate(
        "NUM",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_STRUCT", "D_ANY"),
    )(lambda p: Verdict(True, 1))
    gates.gate(
        "LIVE",
        inputs=("ir",),
        kind="liveness",
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_LIVE",),
    )(lambda p: Verdict(True, 2))
    raises(
        GateLibError,
        lambda: gates.require_coverage(["D_STRUCT", "D_LIVE", "D_ANY"], authority=auth),
        contains="structural/liveness 类闸门",
    )
    # (b) D_LIVE（form=liveness）只被 invariant 闸门覆盖
    other_gates = GateSet("t78b", make_parts(), artifact_parts=("ir",))
    other_gates.gate(
        "ST",
        inputs=("ir",),
        kind="structural",
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_STRUCT",),
    )(lambda p: Verdict(True, 1))
    other_gates.gate(
        "NUM",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_LIVE", "D_ANY"),
    )(lambda p: Verdict(True, 2))
    raises(
        GateLibError,
        lambda: other_gates.require_coverage(
            ["D_STRUCT", "D_LIVE", "D_ANY"], authority=auth
        ),
        contains="liveness 类闸门",
    )


@case("T79 · authority 正例：清单齐全 + kind 对口 ⇒ 通过")
def t79():
    auth = _tmp_agent_def(_AGENT_DEF)
    gates = GateSet("t79", make_parts(), artifact_parts=("ir",))
    gates.gate(
        "ST",
        inputs=("ir",),
        kind="structural",
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_STRUCT",),
    )(lambda p: Verdict(True, 1))
    gates.gate(
        "LIVE",
        inputs=("ir",),
        kind="liveness",
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_LIVE",),
    )(lambda p: Verdict(True, 2))
    gates.gate(
        "NUM",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_ANY",),
    )(lambda p: Verdict(True, 3))
    # D_REVIEW / D_NONE 豁免（不在清单、不覆盖，均不报错）
    gates.require_coverage(
        ["D_STRUCT", "D_LIVE", "D_ANY"], authority=auth
    )  # 不抛即通过


@case("T80 · reviewer-only 决策自愿覆盖 ⇒ 合法（豁免不禁止）")
def t80():
    auth = _tmp_agent_def(_AGENT_DEF)
    gates = GateSet("t80", make_parts(), artifact_parts=("ir",))
    gates.gate(
        "ST",
        inputs=("ir",),
        kind="structural",
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_STRUCT",),
    )(lambda p: Verdict(True, 1))
    gates.gate(
        "LIVE",
        inputs=("ir",),
        kind="liveness",
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_LIVE",),
    )(lambda p: Verdict(True, 2))
    gates.gate(
        "NUM",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("D_ANY", "D_REVIEW"),
    )(lambda p: Verdict(True, 3))  # D_REVIEW 自愿覆盖
    gates.require_coverage(["D_STRUCT", "D_LIVE", "D_ANY", "D_REVIEW"], authority=auth)


@case("T81 · agent 定义无〈步固有决策〉节 ⇒ 空清单合法（②③④.5⑧ 形态）")
def t81():
    auth = _tmp_agent_def("## 某节\n\n无清单的 agent 定义。\n")
    assert fixed_decisions_from_agent_def(auth) == []
    gates = GateSet("t81", make_parts())
    gates.gate(
        "A",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("d1",),
    )(lambda p: Verdict(True, 1))
    gates.require_coverage(["d1"], authority=auth)  # 空 authority + 手加决策 ⇒ 通过


@case("T82 · 旧 3 列表头（无决策ID 列）⇒ 报错要求升级（fail-closed）")
def t82():
    auth = _tmp_agent_def(_AGENT_DEF_OLD_FMT)
    gates = GateSet("t82", make_parts())
    gates.gate(
        "A",
        inputs=("ir",),
        must_catch=[("m", lambda p: p.mutate("ir", drop_sync))],
        covers=("d1",),
    )(lambda p: Verdict(True, 1))
    raises(
        GateLibError,
        lambda: gates.require_coverage(["d1"], authority=auth),
        contains="决策ID",
    )


@case("T83 · knowledge_path：环境变量优先 + 树内查找 + 找不到 fail-closed")
def t83():
    import os

    # (a) REGBASE_KNOWLEDGE_ROOT 优先：临时根 + 假白名单文件
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "fake" / "kb.md").parent.mkdir(parents=True, exist_ok=True)
        (Path(td) / "fake" / "kb.md").write_text("x")
        os.environ["REGBASE_KNOWLEDGE_ROOT"] = td
        try:
            assert knowledge_path("fake/kb.md") == Path(td) / "fake" / "kb.md"
        finally:
            del os.environ["REGBASE_KNOWLEDGE_ROOT"]
    # (b) 树内查找：真实 VF-safe 白名单（本自测运行于 skills 树内）
    wl = knowledge_path("references/knowledge/api/regbase_api_whitelist.md")
    expected = (
        Path(__file__).resolve().parents[2]
        / "ops-design-paradigms/references/knowledge/api/regbase_api_whitelist.md"
    )
    assert wl.samefile(expected), wl
    # (c) 找不到 ⇒ GateLibError（fail-closed，禁静默）
    raises(
        GateLibError,
        lambda: knowledge_path("references/no/such/file.md"),
        contains="REGBASE_KNOWLEDGE_ROOT",
    )


@case("T84 · 自测证据复用既有执行，保留正反例方向且兼容旧结果")
def t84():
    import json

    calls = []
    gates = GateSet("t84", Parts(value=2))

    @gates.gate(
        "VALUE",
        inputs=("value",),
        must_catch=[("bad", lambda p: p.mutate("value", lambda _: 0))],
        must_not_catch=[("safe", lambda p: p.mutate("value", lambda _: 3))],
    )
    def check(p):
        value = p.value
        calls.append(value)
        return Verdict(value >= 2, {"observed": [value]})

    assert run_quiet(gates)[0]
    row = gates.results()["VALUE"]
    assert row["selftests"] == [
        ("bad", True, "由断言给出"),
        ("[不该抓] safe", True, "仍 PASS ✓"),
    ]
    records = json.loads(json.dumps(row["selftest_evidence"]))
    assert [(r["label"], r["type"], r["verdict_ok"]) for r in records] == [
        ("bad", "must_catch", False),
        ("safe", "must_not_catch", True),
    ]
    assert [r["evidence"] for r in records] == [{"observed": [0]}, {"observed": [3]}]
    assert all(r["executed"] and r["mutated_parts"] == ["value"] for r in records)
    gates.results()
    assert calls == [2, 0, 3], calls


@case("T85 · 未抓到反例时保留实际PASS证据，仍不计入验收")
def t85():
    gates = GateSet("t85", Parts(value=1))
    gates.gate(
        "WEAK",
        inputs=("value",),
        must_catch=[("changes", lambda p: p.mutate("value", lambda _: 2))],
    )(lambda p: Verdict(True, {"value": p.value}))
    assert not run_quiet(gates)[0]
    row = gates.results()["WEAK"]
    assert not row["counted"]
    assert row["selftest_evidence"][0]["verdict_ok"] is True
    assert row["selftest_evidence"][0]["evidence"] == {"value": 2}


@case("T86 · 异常与断言失败分开保留，expect判定不变")
def t86():
    for expectation, passed in (("assert", False), ("raise", True)):
        gates = GateSet("t86", Parts(value=1))

        @gates.gate(
            "ERROR",
            inputs=("value",),
            must_catch=[
                ("raises", lambda p: p.mutate("value", lambda _: 0), expectation)
            ],
        )
        def check(p):
            if p.value == 0:
                raise ValueError("mutation failure")
            return Verdict(True, p.value)

        assert run_quiet(gates)[0] is passed
        row = gates.results()["ERROR"]["selftest_evidence"][0]
        assert row["executed"] and row["by_exception"]
        assert row["verdict_ok"] is None and row["evidence"] is None
        assert row["error"] == "ValueError: mutation failure"


@case("T87 · 变异构造失败、错误类型和空操作不伪造执行证据")
def t87():
    calls = []

    def broken(_):
        raise RuntimeError("cannot mutate")

    gates = GateSet("t87", Parts(value=1))

    @gates.gate(
        "VALUE",
        inputs=("value",),
        must_catch=[
            ("broken", broken),
            ("wrong type", lambda _: 2),
            ("no-op", lambda p: p),
        ],
        must_not_catch=[("safe broken", broken)],
    )
    def check(p):
        calls.append(p.value)
        return Verdict(True, p.value)

    assert not run_quiet(gates)[0]
    records = gates.results()["VALUE"]["selftest_evidence"]
    assert len(records) == 4 and calls == [1]
    assert all(
        not r["executed"]
        and r["verdict_ok"] is None
        and r["evidence"] is None
        and r["error"]
        for r in records
    )


@case("T88 · 正例失败仍保留变异观测，不将平凡失败变为有效自测")
def t88():
    gates = GateSet("t88", Parts(value=0))
    gates.gate(
        "VALUE",
        inputs=("value",),
        must_catch=[("negative", lambda p: p.mutate("value", lambda _: -1))],
    )(lambda p: Verdict(p.value > 0, {"value": p.value}))
    assert not run_quiet(gates)[0]
    row = gates.results()["VALUE"]
    assert not row["counted"] and not row["selftests"][0][1]
    assert row["selftest_evidence"][0]["evidence"] == {"value": -1}


@case("T89 · 只跑正例时无变异证据，也不增加执行")
def t89():
    calls = []
    gates = GateSet("t89", Parts(value=1))

    @gates.gate(
        "VALUE",
        inputs=("value",),
        must_catch=[("zero", lambda p: p.mutate("value", lambda _: 0))],
    )
    def check(p):
        calls.append(p.value)
        return Verdict(p.value > 0, p.value)

    assert run_quiet(gates, selftests=False)[0]
    assert gates.results()["VALUE"]["selftest_evidence"] == []
    assert calls == [1]


@case("T90 · 依赖阻断的闸门不产生自测执行记录")
def t90():
    gates = GateSet("t90", Parts(value=1))
    gates.gate(
        "PRE",
        inputs=("value",),
        must_catch=[("zero", lambda p: p.mutate("value", lambda _: 0))],
    )(lambda p: Verdict(True, p.value))
    gates.gate(
        "POST",
        inputs=("value",),
        requires=("PRE",),
        must_catch=[("zero", lambda p: p.mutate("value", lambda _: 0))],
    )(lambda p: Verdict(p.value > 0, p.value))
    assert not run_quiet(gates)[0]
    row = gates.results()["POST"]
    assert row["skipped"] and row["selftest_evidence"] == []


@case("T91 · 变异证据按观测时快照保存，不被后续执行共用字典覆盖")
def t91():
    shared = {"nested": []}
    gates = GateSet("t91", Parts(value=1))

    @gates.gate(
        "VALUE",
        inputs=("value",),
        must_catch=[
            ("negative", lambda p: p.mutate("value", lambda _: -1)),
            ("negative", lambda p: p.mutate("value", lambda _: -2)),
        ],
        must_not_catch=[("positive", lambda p: p.mutate("value", lambda _: 3))],
    )
    def check(p):
        shared["nested"][:] = [p.value]
        return Verdict(p.value > 0, shared)

    assert run_quiet(gates)[0]
    shared["nested"][:] = [99]
    records = gates.results()["VALUE"]["selftest_evidence"]
    assert [r["evidence"]["nested"] for r in records] == [[-1], [-2], [3]]


@case("T92 · 无法快照的证据显式报缺口，不改变原有闸门判定")
def t92():
    class NoCopy:
        def __deepcopy__(self, memo):
            raise TypeError("cannot copy diagnostic")

    gates = GateSet("t92", Parts(value=1))
    gates.gate(
        "VALUE",
        inputs=("value",),
        must_catch=[("zero", lambda p: p.mutate("value", lambda _: 0))],
    )(lambda p: Verdict(p.value > 0, NoCopy()))
    assert run_quiet(gates)[0]
    result = gates.results()["VALUE"]
    assert result["evidence"] is None and "cannot copy" in result["evidence_error"]
    record = result["selftest_evidence"][0]
    assert record["verdict_ok"] is False and record["evidence"] is None
    assert record["evidence_error"] == "TypeError: cannot copy diagnostic"


# ══════════════════════════════════════════════════════════════════════════


def main() -> int:
    for name, ok, info in _results:
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name}"
            + (f"\n         └ {info}" if info else "")
        )
    n_ok = sum(1 for _, ok, _ in _results if ok)
    n = len(_results)
    print(f"\n{'=' * 74}\ngate_lib 自测：{n_ok}/{n} 通过")
    bad = [nm for nm, ok, _ in _results if not ok]
    print(f"❌ 失败：{', '.join(bad)}" if bad else "✅ 全部通过")
    print("=" * 74)
    return 0 if n_ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
