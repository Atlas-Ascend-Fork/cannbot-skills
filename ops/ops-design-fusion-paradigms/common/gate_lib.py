# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""gate_lib —— 机检闸门的载体库。

当前公开接口、参数和判定规则见 gate_lib_spec.md。
闸门接收当前 Parts，返回 Verdict，并声明实际输入、适用反例及覆盖决策。
Source 保留被测文本，变异后检查继续消费当前文本；派生量缓存绑定 Parts 实例。

库能核对注册、声明、覆盖和所给反例，不能保证契约、期望或反例集合充分。
经 Parts 之外的文件或模块读取不受读取审计追踪。
机检通过不替代从权威输入独立审核，也不证明源代码与译文全域等价。
"""

from __future__ import annotations

__all__ = [
    "GateSet",
    "Parts",
    "Source",
    "Domain",
    "Verdict",
    "Mut",
    "Count",
    "GateLibError",
    "same_code",
    "same_code_lines",
    "read_line",
    "count_matches",
    "bare_assert_count",
    "fixed_decisions_from_agent_def",
    "knowledge_path",
]

import ast
import inspect
import os
import re
import sys
import textwrap
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


class GateLibError(Exception):
    """**用错了库**（注册非法、口径缺失、读了未声明的部件…）。与闸门 FAIL 严格区分。"""


# ════════════════════════════════════════════════════════════════════════════
# 一、Source —— 文本 + 出处，解决路径/内存二元性（规格 §三）
# ════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Source:
    """一份被检文本。origin 用于定位，比较与计数使用 text；文件仅由 from_path 读取。"""

    text: str
    origin: str = "<memory>"

    @classmethod
    def from_path(cls, p: str | Path) -> "Source":
        fp = Path(p)
        if not fp.exists():
            raise GateLibError(f"Source.from_path: 文件不存在 {fp}")
        # 样例按原始字节校验；保留换行符，变异后仍按当前文本计算摘要。
        return cls(text=fp.read_bytes().decode("utf-8"), origin=str(fp))

    def with_text(self, new_text: str) -> "Source":
        return Source(text=new_text, origin=self.origin)

    def lines(self) -> list[str]:
        return self.text.splitlines()

    def __repr__(self) -> str:
        return f"Source({self.origin!r}, {len(self.text)}B)"


# ════════════════════════════════════════════════════════════════════════════
# 二、Parts —— 具名多部件 subject + 读取审计（规格 §二）
# ════════════════════════════════════════════════════════════════════════════


class Parts:
    """具名部件集合。通过 mutate 返回新实例并累计变异部件名。

    闸门执行时记录经 Parts 读取的部件，实际读取须包含在 inputs 声明中。
    """

    __slots__ = ("_d", "_mutated", "_accessed", "_auditing", "_dcache")

    def __init__(self, **parts: Any):
        if not parts:
            raise GateLibError("Parts 不能为空")
        object.__setattr__(self, "_d", dict(parts))
        object.__setattr__(self, "_mutated", frozenset())
        object.__setattr__(self, "_accessed", set())
        object.__setattr__(self, "_auditing", False)
        object.__setattr__(self, "_dcache", {})

    # ---- 访问 -------------------------------------------------------------
    def __getattr__(self, k: str) -> Any:
        d = object.__getattribute__(self, "_d")
        if k not in d:
            raise AttributeError(
                f"Parts 里没有部件 {k!r}；现有：{', '.join(sorted(d)) or '(空)'}"
            )
        if object.__getattribute__(self, "_auditing"):
            object.__getattribute__(self, "_accessed").add(k)
        return d[k]

    def __getitem__(self, k: str) -> Any:
        return self.__getattr__(k)

    def __contains__(self, k: str) -> bool:
        return k in object.__getattribute__(self, "_d")

    def __setattr__(self, *_a):  # noqa: D105
        raise GateLibError("Parts 不可变；用 .mutate(key, fn) 生成新实例")

    def __repr__(self) -> str:
        return f"Parts({', '.join(sorted(object.__getattribute__(self, '_d')))})"

    @property
    def mutated_keys(self) -> frozenset:
        """本实例相对原始 parts **累计**动过的部件名。"""
        return object.__getattribute__(self, "_mutated")

    @property
    def mutated_key(self) -> str | None:
        """最后动的那个（仅用于报错信息；判定一律用 mutated_keys）。"""
        m = object.__getattribute__(self, "_mutated")
        return sorted(m)[-1] if m else None

    def keys(self) -> Iterable[str]:
        return object.__getattribute__(self, "_d").keys()

    # ---- 变异 -------------------------------------------------------------
    def mutate(self, key: str, fn: Callable[[Any], Any]) -> "Parts":
        """返回新 Parts，其中 `key` 被 `fn(旧值)` 替换。记录 `_mutated = key`。"""
        d = dict(object.__getattribute__(self, "_d"))
        if key not in d:
            raise GateLibError(
                f"mutate: 没有部件 {key!r}；现有：{', '.join(sorted(d))}"
            )
        new = Parts(**{**d, key: fn(d[key])})
        # ⚠️ **累积**而非覆盖 —— 链式 `.mutate(a,…).mutate(b,…)` 必须记住两个都动过。
        #    （实测踩过：只记最后一个，导致 unreachability 的输入域告警误报。）
        prev = object.__getattribute__(self, "_mutated")
        object.__setattr__(new, "_mutated", frozenset(prev) | {key})
        return new

    def changed_keys(self, original: "Parts") -> set[str]:
        """比较实际取值，Source 只比较被测文本。"""

        def content(value):
            return value.text if isinstance(value, Source) else value

        return {
            key
            for key in self.keys() & original.keys()
            if not _safe_eq(content(self[key]), content(original[key]))
        }

    # ---- 审计（库内部用）---------------------------------------------------
    def _begin_audit(self) -> None:
        object.__getattribute__(self, "_accessed").clear()
        object.__setattr__(self, "_auditing", True)

    def _end_audit(self) -> set:
        object.__setattr__(self, "_auditing", False)
        return set(object.__getattribute__(self, "_accessed"))

    def _derived(self, fn: Callable) -> Any:
        # 派生量的依赖单独收集，嵌套调用与缓存命中都回放到外层审计。
        if fn in self._dcache:
            value, reads = self._dcache[fn]
            if self._auditing:
                self._accessed.update(reads)
            return value
        parent, auditing = self._accessed, self._auditing
        reads = set()
        object.__setattr__(self, "_accessed", reads)
        object.__setattr__(self, "_auditing", True)
        try:
            value = fn(self)
            self._dcache[fn] = (value, reads)
            return value
        finally:
            object.__setattr__(self, "_accessed", parent)
            object.__setattr__(self, "_auditing", auditing)
            if auditing:
                parent.update(reads)


def _digest(x: Any, _d: int = 0) -> str:
    """把 evidence 规范化成**可精确比较**的串。

    ⚠️ 不能直接用 `==` 或 `repr`，两者各有一个会毁掉证据机制的坑（均实测复现）：
      · **NaN**：`nan == nan` 为 False ⇒ 两次都是 NaN 时被判「evidence 变了」
        ⇒ 闸门若仍 PASS 就被诬告成「断言太弱」（正是 v2 要消灭的 v1 行为）。
      · **repr 截断**：numpy 大数组的 repr 带 `...`，**中间差一个值的两个数组 repr 相同**
        ⇒ 被判「未触及」⇒ **真·弱断言被当成无效反例洗白**（最坏的方向）。
    """
    if _d > 12:
        raise GateLibError("evidence 嵌套过深（>12 层），无法可靠比较；请简化 evidence")
    if x is None or isinstance(x, (bool, int, str, bytes)):
        return f"{type(x).__name__}:{x!r}"
    if isinstance(x, float):
        return "float:nan" if x != x else f"float:{x!r}"  # NaN 归一
    if isinstance(x, type):
        # ⚠️ 类型对象（如 `np.float32` 本身）也带 shape/dtype/tobytes **描述符**，
        #    会被下面的鸭子类型判断误认成数组 ⇒ 必须先拦掉。（实测踩过：用例集里
        #    存的就是 dtype 类型对象。）
        return f"type:{x.__module__}.{x.__qualname__}"
    # numpy / 任何带 tobytes+shape+dtype 的数组实例：走**字节**，不走 repr
    if hasattr(x, "tobytes") and hasattr(x, "shape") and hasattr(x, "dtype"):
        try:
            shape = tuple(x.shape)
            raw = x.tobytes()
        except Exception:  # noqa: BLE001 —— 不是真数组，退回后续分支
            shape = raw = None
        if raw is not None:
            import hashlib

            return f"nd:{x.dtype}:{shape}:{hashlib.sha256(raw).hexdigest()}"
    if isinstance(x, (list, tuple)):
        return "[" + ",".join(_digest(i, _d + 1) for i in x) + "]"
    if isinstance(x, (set, frozenset)):
        return "{" + ",".join(sorted(_digest(i, _d + 1) for i in x)) + "}"
    if isinstance(x, dict):
        return (
            "{"
            + ",".join(
                sorted(
                    f"{_digest(k, _d + 1)}={_digest(v, _d + 1)}" for k, v in x.items()
                )
            )
            + "}"
        )
    if is_dataclass(x) and not isinstance(x, type):
        return (
            f"{type(x).__name__}("
            + ",".join(
                f"{f.name}={_digest(getattr(x, f.name), _d + 1)}" for f in fields(x)
            )
            + ")"
        )
    r = repr(x)
    if "..." in r:
        raise GateLibError(
            f"evidence 里的 {type(x).__name__} 只能用 repr 比较，而它的 repr 含 `...`（被截断）"
            f"⇒ 不同的值可能被判为相同，证据机制失效。\n"
            f"  请把该项换成可精确比较的形式（数组走 bytes、容器走元素、或自己摘要成字符串）。"
        )
    return f"{type(x).__name__}:{r}"


def _safe_eq(a: Any, b: Any) -> bool:
    """evidence / 部件取值的**精确**比较。见 `_digest` 的两个坑。"""
    return _digest(a) == _digest(b)


# ════════════════════════════════════════════════════════════════════════════
# 三、Verdict —— 判定与证据（接口说明 §一）
# ════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Verdict:
    """闸门的返回值。`evidence` 是这次判定**实际观测到的东西**（命中集/计数/口径串…）。

    库比对变异前后的 evidence：
      · 变了 + 仍 PASS ⇒ **断言太弱**
      · **没变**       ⇒ **变异未触及该闸门**（无效反例，⛔ 不指控断言）
    """

    ok: bool
    evidence: Any = None

    def __post_init__(self):
        if not isinstance(self.ok, bool):
            raise GateLibError(
                f"Verdict.ok 必须是 bool，给的是 {type(self.ok).__name__}"
                f"（返回真值容易把 0/空串/空列表误判成 FAIL）"
            )


# ════════════════════════════════════════════════════════════════════════════
# 四、Domain —— 筛选与范围声明
# ════════════════════════════════════════════════════════════════════════════


class Domain:
    """检测域。predicate 或 stages 执行筛选，describe 根据实际函数及闭包值生成范围说明。"""

    def __init__(
        self,
        name: str,
        predicate: Callable[[Any], bool] | None = None,
        stages: Sequence[Callable[[list], list]] | None = None,
        note: str = "",
    ):
        if (predicate is None) == (stages is None):
            raise GateLibError(
                f"Domain({name!r}) 必须且只能给 predicate 或 stages 之一"
            )
        if predicate is not None and not callable(predicate):
            raise GateLibError(f"Domain({name!r}) 的 predicate 必须可调用")
        if stages is not None:
            if not stages:
                raise GateLibError(f"Domain({name!r}) 的 stages 不能为空")
            for i, s in enumerate(stages):
                if not callable(s):
                    raise GateLibError(f"Domain({name!r}) stages[{i}] 必须可调用")
        self.name = name
        self.predicate = predicate
        self.stages = list(stages) if stages else None
        self.note = note
        self._uses = 0

    def select(self, items: Iterable[Any]) -> list:
        self._uses += 1
        if self.predicate is not None:
            return [x for x in items if self.predicate(x)]
        out = list(items)
        for st in self.stages:  # type: ignore[union-attr]
            out = list(st(out))
        return out

    # ---- 声明文本 ---------------------------------------------------------
    @staticmethod
    def _fn_text(fn: Callable) -> str:
        try:
            src = textwrap.dedent(inspect.getsource(fn)).strip()
        except (OSError, TypeError):
            src = f"<无法取源码: {fn!r}>"
        try:
            cv = inspect.getclosurevars(fn)
            free = {
                **cv.nonlocals,
                **{
                    k: v
                    for k, v in cv.globals.items()
                    if not callable(v) and not k.startswith("__")
                },
            }
        except Exception:  # noqa: BLE001
            free = {}
        if free:
            src += "\n  # 闭包/全局实际取值：" + ", ".join(
                f"{k}={v!r}" for k, v in sorted(free.items())
            )
        return src

    def describe(self) -> str:
        head = f"域「{self.name}」= "
        if self.predicate is not None:
            body = "满足以下谓词的元素：\n" + textwrap.indent(
                self._fn_text(self.predicate), "    "
            )
        else:
            body = f"依次经过 {len(self.stages)} 级过滤：\n"  # type: ignore[arg-type]
            for i, st in enumerate(self.stages, 1):  # type: ignore[union-attr]
                body += (
                    textwrap.indent(f"[第 {i} 级]\n" + self._fn_text(st), "    ") + "\n"
                )
        out = head + body.rstrip()
        if self.note:
            out += f"\n  备注：{self.note}"
        return out

    def _take_uses(self) -> int:
        n, self._uses = self._uses, 0
        return n

    def __repr__(self) -> str:
        return f"Domain({self.name!r})"


# ════════════════════════════════════════════════════════════════════════════
# 五、规范化比对 / 取证口径
# ════════════════════════════════════════════════════════════════════════════

_WS = re.compile(r"\s+")
_FENCE = re.compile(r"^\s*(```|~~~)")


def same_code(a: str, b: str) -> bool:
    """删除全部空白后比较文本；不能用于证明缩进或字符串空白的语义保持。"""
    return _WS.sub("", a) == _WS.sub("", b)


def same_code_lines(a: str, b: str) -> bool:
    la, lb = a.splitlines(), b.splitlines()
    return len(la) == len(lb) and all(same_code(x, y) for x, y in zip(la, lb))


def read_line(
    src: Source, n: int, *, allow_blank: bool = False, allow_fence: bool = False
) -> str:
    """实读第 n 行（1-based），断言**不是**空行 / 代码栅栏。⚠️ 从 `src.text` 读，不碰磁盘。"""
    if not isinstance(src, Source):
        raise GateLibError(
            "read_line 只接受 Source（v2 改动）；用 Source.from_path(...) 构造"
        )
    if n < 1:
        raise GateLibError(f"read_line: 行号必须 >= 1，给的是 {n}")
    lines = src.lines()
    if n > len(lines):
        raise GateLibError(
            f"read_line: {src.origin} 只有 {len(lines)} 行，取不到第 {n} 行"
        )
    line = lines[n - 1]
    if not allow_blank and not line.strip():
        raise GateLibError(f"read_line: {src.origin}:{n} 是**空行** —— 出处不实")
    if not allow_fence and _FENCE.match(line):
        raise GateLibError(
            f"read_line: {src.origin}:{n} 是**代码栅栏** —— 出处不实：{line!r}"
        )
    return line


@dataclass(frozen=True)
class Count:
    """计数结果，字符串表示包含口径；布尔值表示数量非零。"""

    n: int
    recipe: str
    hits: tuple = ()

    def __int__(self) -> int:
        return self.n

    def __bool__(self) -> bool:
        return self.n != 0  # v1: bool(Count(0)) 为 True

    def __hash__(self) -> int:
        return hash((self.n, self.recipe))

    def __eq__(self, other) -> bool:
        if isinstance(other, Count):
            return self.n == other.n and self.recipe == other.recipe
        if isinstance(other, int):
            return self.n == other
        return NotImplemented

    def __str__(self) -> str:
        return f"{self.n}（口径：{self.recipe}）"


def count_matches(
    pattern: str,
    srcs: Sequence[Source],
    *,
    fixed: bool = False,
    dedup_lines: bool = True,
    scope: str = "",
    control: str | None = None,
) -> Count:
    """带口径的计数。**0 命中时强制要求哑查对照**（同族已知必存的样本）。

    若 0 命中且没给 control ⇒ 报错；给了但 control 自己也 0 命中 ⇒ 检索方法不可信。
    """
    for s in srcs:
        if not isinstance(s, Source):
            raise GateLibError("count_matches 只接受 Source 序列（v2 改动）")

    def matches(expression):
        rx = re.compile(re.escape(expression) if fixed else expression)
        return [
            (s.origin, i, line)
            for s in srcs
            for i, line in enumerate(s.lines(), 1)
            if rx.search(line)
        ]

    def total(rows):
        return len({(f, i) for f, i, _ in rows}) if dedup_lines else len(rows)

    hits = matches(pattern)
    n = total(hits)
    recipe = (
        f"pattern={pattern!r} fixed={fixed} 去重={'行' if dedup_lines else '否'} "
        f"来源数={len(srcs)}" + (f" 范围={scope}" if scope else "")
    )
    if n == 0:
        if not control or not control.strip():
            raise GateLibError(
                f"count_matches 得 0 命中，但未给 `control`（哑查对照）。\n"
                f"  0 命中可能是「真的没有」，也可能是「检索方法坏了」。\n"
                f"  请传 control=<同族已知必存的样本> 证明检索链路是通的。\n  {recipe}"
            )
        count = total(matches(control))
        if not count:
            raise GateLibError(
                f"哑查对照 {control!r} 自己也 0 命中 ⇒ **检索方法不可信**。{recipe}"
            )
        recipe += f"；0 命中已由哑查对照 {control!r}({count} 命中) 复核"
    return Count(n=n, recipe=recipe, hits=tuple(hits))


def bare_assert_count(src: Source) -> Count:
    """统计**库外的裸 `assert`**。闸门应经 `GateSet.gate` 注册，这个数应当为 0。"""
    if not isinstance(src, Source):
        raise GateLibError("bare_assert_count 只接受 Source（v2 改动）")
    tree = ast.parse(src.text)
    ns = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    return Count(
        n=len(ns),
        recipe=f"AST 计 ast.Assert 节点 于 {src.origin}（不含注释/字符串里的字样）",
        hits=tuple((src.origin, n.lineno, "assert") for n in ns),
    )


# ════════════════════════════════════════════════════════════════════════════
# 六、GateSet
# ════════════════════════════════════════════════════════════════════════════

KINDS = ("invariant", "unreachability", "existence", "structural", "liveness")

# 「结构/存活」类闸门（校验产物的结构决策：N_REDUCES/入口分发/P₀·P₁ 存活等）必须
# 真读被检 artifact，禁止只读作者手抄的「结论表」自证（见 gate_lib_spec §六）。
_ARTIFACT_REQUIRING_KINDS = ("structural", "liveness")


@dataclass(frozen=True)
class Mut:
    """一个反例。`expect="assert"`（默认）要求闸门以**断言**给出 FAIL，靠崩溃不算。"""

    label: str
    fn: Callable[[Parts], Parts]
    expect: str = "assert"

    def __post_init__(self):
        if not self.label.strip():
            raise GateLibError("反例缺少说明")
        if not callable(self.fn):
            raise GateLibError(f"反例 {self.label!r} 的变异函数不可调用")
        if self.expect not in ("assert", "raise"):
            raise GateLibError(
                f"反例 {self.label!r} 的 expect 只能是 'assert' / 'raise'"
            )


def _as_mut(x: Any) -> Mut:
    if isinstance(x, Mut):
        return x
    if isinstance(x, tuple) and len(x) in (2, 3):
        return Mut(x[0], x[1], x[2] if len(x) == 3 else "assert")
    raise GateLibError(f"反例须为 Mut 或 (说明, 变异函数[, expect])，给的是 {x!r}")


@dataclass
class _Gate:
    name: str
    desc: str
    fn: Callable[[Parts], Verdict]
    inputs: tuple[str, ...]
    must_catch: list[Mut]
    must_not_catch: list[Mut]
    kind: str
    domain: Domain | None
    requires: tuple[str, ...]
    covers: tuple[
        str, ...
    ] = ()  # 本闸门覆盖的「本步固定决策」名（供 require_coverage 对账）


@dataclass
class _Res:
    name: str
    passed: bool = False
    detail: str = ""
    skipped: str = ""  # 非空 = 被 requires 挡住
    evidence: Any = None
    selftests: list[tuple[str, bool, str]] = field(default_factory=list)
    selftest_evidence: list[dict[str, Any]] = field(default_factory=list)
    warns: list[str] = field(default_factory=list)

    @property
    def selftest_ok(self) -> bool:
        return all(ok for _, ok, _ in self.selftests)

    @property
    def counted(self) -> bool:
        return self.passed and self.selftest_ok and not self.skipped


def fixed_decisions_from_agent_def(source: "str | Path | Source") -> list:
    """从 Agent 的步固有决策表提取 (决策ID, 形式) 列表。

    规范表为四列，首列为决策ID。无对应章节时返回空清单；存在表格但缺少决策ID或数据列不足时报错。
    决策范围及 require_coverage 的 authority 要求见 gate_lib_spec.md §五。
    """
    if isinstance(source, Source):
        text, origin = source.text, source.origin
    else:
        fp = Path(source)
        if not fp.exists():
            raise GateLibError(f"fixed_decisions_from_agent_def: 文件不存在 {fp}")
        text, origin = fp.read_text(encoding="utf-8", errors="replace"), str(fp)
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith("### 步固有决策"):
            start = i + 1
            break
    if start is None:
        return []
    out: list = []
    header_seen = False
    for ln in lines[start:]:
        if ln.startswith("#"):  # 下一节（##/###）⇒ 表格结束
            break
        if not ln.lstrip().startswith("|"):
            continue
        cells = [c.strip() for c in ln.split("|")[1:-1]]
        if cells and all(set(c) <= {"-", ":", " "} for c in cells):  # 分隔行
            continue
        if not header_seen:
            if not cells or "决策ID" not in cells[0]:
                raise GateLibError(
                    f"{origin}: 〈步固有决策〉表头须为 4 列且首列为「决策ID」（当前 {cells}）。"
                    f"决策ID 列是 require_coverage authority 机检的前提，须升级表头。"
                )
            header_seen = True
            continue
        if len(cells) < 4:
            raise GateLibError(
                f"{origin}: 〈步固有决策〉行须 4 列（决策ID|决策|权威源|入 check 的形式）: {ln[:80]}"
            )
        out.append((cells[0], cells[-1]))
    return out


def knowledge_path(rel: str) -> Path:
    """定位指定的 RegBase 工具资料；环境变量可指定已核实的知识根。"""
    relative = Path(rel)
    if relative.is_absolute() or ".." in relative.parts:
        raise GateLibError(f"knowledge_path: 需要知识目录内的相对路径，实际为 {rel!r}")
    configured = os.environ.get("REGBASE_KNOWLEDGE_ROOT")
    if configured is not None:
        if not Path(configured).is_absolute():
            raise GateLibError("REGBASE_KNOWLEDGE_ROOT 必须是绝对路径")
        roots = [Path(configured)]
    else:
        siblings = Path(__file__).resolve().parents[2]
        roots = [
            siblings / skill
            for skill in ("ops-design-paradigms", "ascendc-regbase-best-practice")
        ]
    for root in roots:
        root = root.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise GateLibError(f"knowledge_path: {rel!r} 超出知识目录 {root}")
        if path.is_file():
            return path
    raise GateLibError(
        f"knowledge_path: 找不到 {rel!r}；请核实 REGBASE_KNOWLEDGE_ROOT 和相对路径。"
    )


def _form_kind_requirement(form: str) -> "str | None":
    """form 首词 → 机检要求。

    None=豁免（「—」/「reviewer…」开头——不强求机检覆盖）；'liveness'/'structural'=kind
    要求；'any'=须被覆盖但 kind 不限（GOLDEN/NO_CHAIN/EXPLICIT_BCAST/NO_INPLACE/FORBIDDEN/vf_safe…）。
    """
    head = form.strip().split()[0] if form.strip() else "—"
    head = head.strip("*_` ")  # 剥 markdown 强调（**reviewer…** 的首词须判为 reviewer）
    if head in ("—", "reviewer") or head.startswith("reviewer"):
        return None
    if head.startswith("liveness"):
        return "liveness"
    if head.startswith(("structural", "矩阵闸门", "RANK")):
        return "structural"
    return "any"


class GateSet:
    def __init__(
        self,
        name: str,
        parts: Parts,
        *,
        domain_parts: Sequence[str] = (),
        artifact_parts: Sequence[str] = (),
    ):
        """构造闸门集合。

        parts 为 Parts 实例；domain_parts 标识输入域部件，artifact_parts 标识被检产物。
        结构/存活闸门的 inputs 须含产物，且至少一个反例变异产物；具体规则见 gate_lib_spec.md。"""
        if not isinstance(parts, Parts):
            raise GateLibError("GateSet 的 parts 必须是 Parts 实例（v2 改动）")
        for k in domain_parts:
            if k not in parts:
                raise GateLibError(f"domain_parts 里的 {k!r} 不在 parts 中")
        for k in artifact_parts:
            if k not in parts:
                raise GateLibError(f"artifact_parts 里的 {k!r} 不在 parts 中")
        self.name = name
        self.parts = parts
        self.domain_parts = frozenset(domain_parts)
        self.artifact_parts = frozenset(artifact_parts)
        self._gates: dict[str, _Gate] = {}
        self._res: dict[str, _Res] = {}
        self._derives: dict[str, Callable] = {}
        self._ran = False

    # ---- derive（多闸门共享的中间量，按 parts 实例缓存）---------------------
    def derive(self, fn: Callable[[Parts], Any]):
        """注册派生量；通过 G.get(函数名, parts) 取得，缓存生命周期绑定该 Parts 实例。"""
        self._derives[fn.__name__] = fn
        return fn

    def get(self, name: str, parts: Parts) -> Any:
        if name not in self._derives:
            raise GateLibError(f"未注册的 derive：{name!r}")
        return parts._derived(self._derives[name])

    # ---- 注册 -------------------------------------------------------------
    def gate(
        self,
        name: str,
        desc: str = "",
        *,
        inputs: Sequence[str],
        must_catch: Sequence[Any] | None = None,
        must_not_catch: Sequence[Any] = (),
        kind: str = "invariant",
        domain: Domain | None = None,
        requires: Sequence[str] = (),
        covers: Sequence[str] = (),
    ):
        if name in self._gates:
            raise GateLibError(f"闸门名重复：{name!r}")
        if kind not in KINDS:
            raise GateLibError(f"kind 只能是 {KINDS}，给的是 {kind!r}")
        if not inputs:
            raise GateLibError(
                f"闸门 {name!r} 未声明 `inputs=` —— v2 要求逐条声明读哪些部件，"
                f"否则库无法区分「断言太弱」与「变异未触及」。"
            )
        for k in inputs:
            if k not in self.parts:
                raise GateLibError(f"闸门 {name!r} 的 inputs 含未知部件 {k!r}")
        if kind in _ARTIFACT_REQUIRING_KINDS and not (
            set(inputs) & self.artifact_parts
        ):
            raise GateLibError(
                f"闸门 {name!r} 的 kind={kind!r} 属结构/存活类，其 inputs={list(inputs)} "
                f"却不含任何 artifact_parts={sorted(self.artifact_parts)}。\n"
                f"  结构/存活类闸门必须**真读被检产物**（如 ir 源文本），否则只是在 confirm "
                f"作者手抄的结论表（手供表哑闸门：闸门可能全 PASS 却放行错误结论）。\n"
                f"  修法：把被检 artifact 加进 GateSet 的 artifact_parts 与本闸门 inputs，"
                f"并让 ≥1 条 must_catch 变异它。"
            )
        if must_catch is None:
            raise GateLibError(
                f"闸门 {name!r} 未提供 `must_catch`。\n"
                f"  每个注册闸门必须附至少一个能被目标判据检出的代表性反例。"
            )
        if not must_catch:
            raise GateLibError(
                f"闸门 {name!r} 的 `must_catch` 为空列表 —— 等同于没有自测"
            )
        mc = [_as_mut(x) for x in must_catch]
        mnc = [_as_mut(x) for x in must_not_catch]
        for r in requires:
            if r not in self._gates:
                raise GateLibError(
                    f"闸门 {name!r} 的 requires 引用了尚未注册的 {r!r}"
                    f"（依赖必须先注册）"
                )

        def deco(fn: Callable[[Parts], Verdict]):
            self._gates[name] = _Gate(
                name,
                desc,
                fn,
                tuple(inputs),
                mc,
                mnc,
                kind,
                domain,
                tuple(requires),
                tuple(covers),
            )
            return fn

        return deco

    # ---- 决策→闸门覆盖对账（治「缺闸门」：结构决策无对应闸门）--------------
    def require_coverage(
        self,
        decisions: Sequence[str],
        *,
        authority: "str | Path | Source | None" = None,
    ) -> None:
        """断言「本步固定决策」每条都被 ≥1 个闸门 `covers=` 覆盖；否则报错。

        决策清单应抄自**本步 agent 定义**的「固定的决策」（外部权威源），不是 check 作者
        临时想的——否则又落进作者盲区。缺任一决策的闸门即报错（某结构决策若无对应闸门，
        其缺陷会带病全绿通过）。
        在所有 `@G.gate` 注册之后、`G.run()` 之前调用。

        authority（本步 Agent 定义路径）追加三道机检：
        - 超集：〈步固有决策〉中机检必需项 ⊆ decisions——作者漏抄决策 ⇒ 报错；
        - token 闭合：所有 covers token ∈ decisions（精确匹配）——合并 token（"A+B"）、
          自造 token ⇒ 报错（此查不依赖 authority、无条件生效）；
        - kind 匹配：form 为 structural/矩阵闸门/RANK 的决策须有
          kind∈{structural,liveness} 的覆盖闸门、form 为 liveness 的须有 kind=liveness 的
          覆盖闸门——structural/liveness 决策只被 golden/文本闸门覆盖 ⇒ 报错。
        form 为「—」或「reviewer…」开头的决策豁免（不强求机检覆盖，可自愿覆盖）。
        """
        covered: set = set()
        covering: dict = {}
        for g in self._gates.values():
            for c in g.covers:
                covered.add(c)
                covering.setdefault(c, []).append(g.kind)
        missing = [d for d in decisions if d not in covered]
        if missing:
            raise GateLibError(
                f"以下『本步固定决策』无任何闸门覆盖：{missing}。\n"
                f"  每条决策须有 ≥1 个闸门用 `covers=` 声明覆盖它（决策清单抄自本步 agent "
                f"定义的「固定的决策」）。已覆盖：{sorted(covered)}。\n"
                f"  ——这是「缺闸门」的机械拦截：结构决策无闸门 ⇒ 缺陷会带病全绿通过。"
            )
        unknown = sorted(covered - set(decisions))
        if unknown:
            raise GateLibError(
                f"以下 covers token 不在决策清单里（⛔ 禁合并 token / 自造 token）：{unknown}。\n"
                f"  决策清单={list(decisions)}。两条独立决策并成一个 token、或闸门 covers 了"
                f"清单外的名字，都会让覆盖对账失真。"
            )
        if authority is not None:
            for dec_id, form in fixed_decisions_from_agent_def(authority):
                req = _form_kind_requirement(form)
                if req is None:
                    continue
                if dec_id not in decisions:
                    raise GateLibError(
                        f"agent 定义〈步固有决策〉的 {dec_id!r} 未出现在决策清单（⛔ 禁漏抄）。\n"
                        f"  form={form!r}。决策清单应 ⊇ 〈步固有决策〉机检必需项 + 范式相关项。"
                    )
                kinds = set(covering.get(dec_id, []))
                if req == "liveness" and "liveness" not in kinds:
                    raise GateLibError(
                        f"决策 {dec_id!r}（form={form!r}）要求 liveness 类闸门覆盖，"
                        f"实际覆盖闸门 kind={sorted(kinds)}——⛔ 挂非 liveness 闸门糊弄。"
                    )
                if req == "structural" and not (kinds & {"structural", "liveness"}):
                    raise GateLibError(
                        f"决策 {dec_id!r}（form={form!r}）要求 structural/liveness 类闸门覆盖，"
                        f"实际覆盖闸门 kind={sorted(kinds)}——⛔ structural 决策只挂数字/文本"
                        f"对账闸门时，覆盖对账会失真。"
                    )

    # ---- 调用（带读取审计）------------------------------------------------
    def _invoke(self, g: _Gate, parts: Parts) -> tuple[Verdict | None, str, bool]:
        """返回 (Verdict|None, 说明, 是否由异常给出)。"""
        if g.domain is not None:
            g.domain._take_uses()
        parts._begin_audit()
        try:
            v = g.fn(parts)
        except GateLibError:
            parts._end_audit()
            raise
        except Exception as e:  # noqa: BLE001
            parts._end_audit()
            return None, f"{type(e).__name__}: {e}", True
        accessed = parts._end_audit()
        if not isinstance(v, Verdict):
            raise GateLibError(
                f"闸门 {g.name!r} 必须返回 Verdict(ok, evidence)，实际返回 "
                f"{type(v).__name__}（v2 改动：证据通道是必须的）"
            )
        undeclared = accessed - set(g.inputs)
        if undeclared:
            raise GateLibError(
                f"闸门 {g.name!r} 读了**未声明**的部件 {sorted(undeclared)}；"
                f"inputs= 声明的是 {list(g.inputs)}。\n"
                f"  未声明的读取会让库把「变异未触及」误判成「断言太弱」（诬告）。"
            )
        return v, "", False

    # ---- 执行 -------------------------------------------------------------
    def run(
        self, *, selftests: bool = True, exit_on_finish: bool = True, stream=None
    ) -> bool:
        if not self._gates:
            raise GateLibError("GateSet 未注册闸门")
        out = stream or sys.stdout
        self._ran = True
        for g in self._gates.values():
            res = _Res(name=g.name)
            # ⚠️ 看 `counted` 而非 `passed`：前置若"正例 PASS 但自测未过"（恒过测试），
            #    它并未真正成立，后继不得据其结论放行。
            blocked = []
            for dependency in g.requires:
                if dependency in self._res and not self._res[dependency].counted:
                    blocked.append(dependency)
            if blocked:
                res.skipped = (
                    f"被前置闸门 {', '.join(blocked)} 挡住（未通过或自测未过），未执行"
                )
                self._res[g.name] = res
                continue

            v, detail, by_exc = self._invoke(g, self.parts)
            res.passed = bool(v and v.ok)
            res.detail = detail
            res.evidence = v.evidence if v else None

            if g.domain is not None and g.domain._take_uses() == 0:
                res.warns.append(
                    f"声明了 domain={g.domain.name!r} 却没调用 .select() "
                    f"⇒ 声明与实现脱节"
                )

            if selftests:
                self._run_selftests(g, res)
                self._kind_hints(g, res)
            self._res[g.name] = res
        return self._report(out, exit_on_finish, selftests)

    @staticmethod
    def _new_selftest_evidence(res: _Res, mutation: Mut, kind: str) -> dict:
        record = {
            "label": mutation.label,
            "type": kind,
            "expect": mutation.expect,
            "executed": False,
            "mutated_parts": [],
            "verdict_ok": None,
            "evidence": None,
            "by_exception": False,
            "error": None,
        }
        res.selftest_evidence.append(record)
        return record

    @staticmethod
    def _save_selftest_verdict(
        record: dict, verdict: Verdict | None, detail: str, by_exception: bool
    ) -> None:
        record.update(
            executed=True,
            verdict_ok=None if verdict is None else verdict.ok,
            by_exception=by_exception,
            error=detail or None,
        )
        if verdict is not None:
            try:
                record["evidence"] = deepcopy(verdict.evidence)
            except Exception as error:  # noqa: BLE001
                record["evidence_error"] = f"{type(error).__name__}: {error}"

    def _mutation(self, m: Mut, res: _Res, record: dict, label: str) -> Parts | None:
        try:
            mp = m.fn(self.parts)
        except Exception as exc:  # noqa: BLE001
            error = f"变异函数自身抛错：{type(exc).__name__}: {exc}"
        else:
            if not isinstance(mp, Parts):
                error = f"变异必须返回 Parts，实际 {type(mp).__name__}"
            else:
                record["mutated_parts"] = sorted(mp.changed_keys(self.parts))
                if record["mutated_parts"]:
                    return mp
                error = "变异是空操作（各部件取值未变）"
        record["error"] = error
        res.selftests.append((label, False, error))
        return None

    def _run_selftests(self, g: _Gate, res: _Res) -> None:
        base_ev = res.evidence
        if not res.passed:
            # ⚠️ 正例已 FAIL ⇒ 任何反例都会"照样 FAIL"，自测**平凡通过、什么都没证明**。
            #    仍然跑（信息有用），但逐条标注不构成证据，⛔ 不得显示成通过。
            res.warns.append(
                "正例已 FAIL ⇒ 下列自测**不构成证据**"
                "（闸门本就在 FAIL，反例照样 FAIL 是平凡的）"
            )
        for m in g.must_catch:
            record = self._new_selftest_evidence(res, m, "must_catch")
            mp = self._mutation(m, res, record, m.label)
            if mp is None:
                continue
            v, detail, by_exc = self._invoke(g, mp)
            self._save_selftest_verdict(record, v, detail, by_exc)
            if v is not None and v.ok:
                # ★ v2 核心：用 evidence 区分「断言太弱」与「变异未触及」
                if _safe_eq(v.evidence, base_ev):
                    touched = set(record["mutated_parts"])
                    overlap = sorted(touched & set(g.inputs))
                    if g.kind == "unreachability" and (touched & self.domain_parts):
                        # ⚠️ 不可达类断言 + 反例动的是输入域 + evidence 没变 ⇒ **两个因，库分不开**：
                        #    (a) 断言太弱；(b) **该路径在当前网格根本到不了**（域取窄了）。
                        #    ⛔ (b) 极易被误读成"已证明不可达" —— 假结论就是这么写出来的。
                        res.selftests.append(
                            (
                                m.label,
                                False,
                                f"⚠ 反例未能触发（evidence 未变，变异动的是 {sorted(overlap)}）。"
                                f"**两种可能，库分不开**：(a) 该断言太弱；"
                                f"(b) **该路径在当前网格根本不可达 —— 域取窄了**。"
                                f"⛔ **不得据此写「已证明不可达」**：先把域朝该路径的方向放大，"
                                f"直到反例能触发，再回收结论。",
                            )
                        )
                        continue
                    if overlap:
                        # ⚠️ evidence 未变，但变异动的部件**本闸门确实声明要读** ⇒ 两者矛盾。
                        #    此时**不得**判「未触及」—— 那会把真·弱断言洗白（v1 是冤枉好断言，
                        #    这里则是放过坏断言，方向相反、同样有害）。
                        res.selftests.append(
                            (
                                m.label,
                                False,
                                f"⚠ **不自洽**：变异动了本闸门声明读取的部件 {overlap}，"
                                f"evidence 却**未变**。⇒ 要么 evidence 取得太粗（漏掉了参与判定的量），"
                                f"要么 inputs 声明宽于实际读取。⛔ 不据此判「未触及」，"
                                f"请细化 evidence 或修正 inputs 后重跑",
                            )
                        )
                    else:
                        res.selftests.append(
                            (
                                m.label,
                                False,
                                f"⚠ **变异未触及该闸门**（evidence 未变；变异动的是 "
                                f"{sorted(touched)}，而本闸门 inputs={list(g.inputs)}）⇒ **无效反例**，"
                                f"⛔ 不据此指控断言",
                            )
                        )
                else:
                    res.selftests.append(
                        (
                            m.label,
                            False,
                            "变异后 evidence 变了但仍 PASS ⇒ **该断言太弱**",
                        )
                    )
                continue
            # 被逮到了；核对 expect
            if by_exc and m.expect == "assert":
                res.selftests.append(
                    (
                        m.label,
                        False,
                        f"由**异常**给出而非断言（{detail}）⇒ 违反「FAIL 须由断言给出」；"
                        f"要么加防御，要么显式声明 expect='raise'",
                    )
                )
            else:
                tag = "由异常给出" if by_exc else "由断言给出"
                if not res.passed:
                    res.selftests.append(
                        (m.label, False, f"{tag}，但**正例已 FAIL ⇒ 不构成证据**")
                    )
                else:
                    res.selftests.append((m.label, True, tag))

        for m in g.must_not_catch:
            record = self._new_selftest_evidence(res, m, "must_not_catch")
            mp = self._mutation(m, res, record, f"[不该抓] {m.label}")
            if mp is None:
                continue
            v, detail, by_exc = self._invoke(g, mp)
            self._save_selftest_verdict(record, v, detail, by_exc)
            if v is not None and v.ok:
                res.selftests.append((f"[不该抓] {m.label}", True, "仍 PASS ✓"))
            else:
                res.selftests.append(
                    (
                        f"[不该抓] {m.label}",
                        False,
                        f"**该断言误报** —— 范式明许的写法被判 FAIL（{detail}）",
                    )
                )

    def _kind_hints(self, g: _Gate, res: _Res) -> None:
        touched = set()
        for record in res.selftest_evidence:
            if record["type"] == "must_catch" and record["executed"]:
                touched.update(record["mutated_parts"])
        if g.kind == "unreachability":
            if not self.domain_parts:
                res.warns.append(
                    "kind='unreachability' 但 GateSet 未声明 domain_parts ⇒ "
                    "无法区分「真不可达」与「输入域取窄了」"
                )
                return
            if not (touched & self.domain_parts):
                res.warns.append(
                    f"kind='unreachability' 的有效反例应作用在**输入域**上，但全部反例只动了 "
                    f"{sorted(x for x in touched if x)}，未触及 domain_parts="
                    f"{sorted(self.domain_parts)} ⇒ 无法区分「真不可达」与「域取窄了」"
                )
        elif g.kind == "existence" and not g.must_catch:
            res.warns.append("kind='existence' 至少需要一个作用在统计口径上的反例")
        elif g.kind in _ARTIFACT_REQUIRING_KINDS:
            # 结构/存活类：注册期已保证 inputs 含 artifact；此处再证「至少有一条反例
            # 真去扰动了 artifact」——否则闸门虽读了产物、却从不测试对它的读取（仍是哑的）。
            # 记为**自测失败**（非仅告警）⇒ 拉低 counted、不计入验收，形成机械强制。
            if not (touched & self.artifact_parts.intersection(g.inputs)):
                res.selftests.append(
                    (
                        f"[{g.kind}] artifact 变异检查",
                        False,
                        f"kind={g.kind!r} 的闸门须有 ≥1 反例变异被检 artifact"
                        f"（artifact_parts={sorted(self.artifact_parts)}），但全部反例只动了 "
                        f"{sorted(x for x in touched if x)} ⇒ 闸门未真正测试对产物的读取、"
                        f"疑似只 confirm 手供结论。⛔ 本断言不计入验收。",
                    )
                )

    # ---- 报告 -------------------------------------------------------------
    def _report(self, out, exit_on_finish: bool, selftests: bool) -> bool:
        gates = list(self._gates.values())
        results = self._res
        n_pass = sum(1 for g in gates if results[g.name].passed)
        n_counted = sum(1 for g in gates if results[g.name].counted)
        bad_self = [g.name for g in gates if not results[g.name].selftest_ok]
        failed = [
            g.name
            for g in gates
            if not results[g.name].passed and not results[g.name].skipped
        ]
        skipped = [g.name for g in gates if results[g.name].skipped]

        print(
            f"\n{'=' * 74}\n{self.name}：闸门 {len(gates)} 项"
            f"{'（仅正例，未跑反例自测）' if not selftests else ''}\n{'=' * 74}",
            file=out,
        )
        for g in gates:
            r = results[g.name]
            mark = "SKIP" if r.skipped else ("PASS" if r.passed else "FAIL")
            note = (
                ""
                if (r.counted or r.skipped or not selftests)
                else "  ⚠️ 自测未通过 ⇒ **本断言不计入验收**"
            )
            kind = "" if g.kind == "invariant" else f" [{g.kind}]"
            print(f"  [{mark}] {g.name:<10}{kind} {g.desc}{note}", file=out)
            if r.skipped:
                print(f"         └ {r.skipped}", file=out)
            if r.detail:
                print(f"         └ {r.detail}", file=out)
            # ⚠️ FAIL / 自测未过时把 evidence 打出来 —— 否则库存了证据却不给人看，
            #    诊断可读性反而不如手搓的 detail（试跑实测 A1）。
            if (not r.passed or not r.selftest_ok) and r.evidence is not None:
                ev = repr(r.evidence)
                print(
                    f"         └ evidence = {ev[:400]}{'…' if len(ev) > 400 else ''}",
                    file=out,
                )
            for lbl, ok, info in r.selftests:
                print(f"         {'✓' if ok else '✗'} 自测「{lbl}」：{info}", file=out)
            for w in r.warns:
                print(f"         ⚠ {w}", file=out)

        doms = {id(g.domain): g for g in gates if g.domain}
        if doms:
            print(
                f"\n{'-' * 74}\n检测域声明（由 predicate/stages 源码生成，不可手写）\n{'-' * 74}",
                file=out,
            )
            for g in doms.values():
                print(f"[{g.name}] " + g.domain.describe(), file=out)  # type: ignore[union-attr]

        print(f"\n{'-' * 74}", file=out)
        print(
            f"闸门通过 {n_pass}/{len(gates)}；计入验收 {n_counted}/{len(gates)}"
            + (f"；跳过 {len(skipped)}" if skipped else ""),
            file=out,
        )
        if bad_self:
            # ⚠️ 区分两类：**断言太弱/误报** 是产物问题；**无效反例/不自洽** 是 check 写法问题。
            #    二者都不计入验收，但**该改的东西不同** —— 只给一个合并列表会让人改错地方。
            weak, invalid = [], []
            for g in gates:
                for _l, ok, info in results[g.name].selftests:
                    if ok:
                        continue
                    (weak if ("太弱" in info or "误报" in info) else invalid).append(
                        g.name
                    )
            if weak:
                print(
                    f"⚠️ **断言太弱 / 误报**（改**断言**）：{', '.join(sorted(set(weak)))}",
                    file=out,
                )
            if invalid:
                print(
                    f"⚠️ **反例无效 / 不自洽 / 空操作**（改**反例或 evidence**，⛔ 不是断言的错）："
                    f"{', '.join(sorted(set(invalid)))}",
                    file=out,
                )
            print(f"⚠️ 合计不计入验收：{', '.join(bad_self)}", file=out)
        if failed:
            print(f"❌ FAIL：{', '.join(failed)}", file=out)
        # ⚠️ 若多数闸门都因**同一条异常**倒下，几乎必然是**被检对象/脚本自身坏了**，
        #    而不是每条断言各自有问题。⛔ 不能让 110 行"由异常给出"的建议把根因淹掉。
        excs = [
            results[g.name].detail
            for g in gates
            if not results[g.name].passed and results[g.name].detail
        ]
        if len(excs) >= 3 and len(set(excs)) == 1:
            print(
                f"\n{'!' * 74}\n⚠️ **{len(excs)} 条闸门倒在同一条异常上** —— 几乎可以断定是"
                f"**被检对象或本脚本自身坏了**，不是每条断言各自的问题：\n"
                f"     {excs[0]}\n"
                f"   ⇒ 先修这个，再看下面的逐条结论（它们此刻不具参考价值）。\n{'!' * 74}",
                file=out,
            )

        ok_all = not failed and not bad_self and not skipped
        print(
            "✅ 全部通过，且每条断言都证明了自己能失败" if ok_all else "❌ 未通过",
            file=out,
        )
        print("=" * 74, file=out)
        # ⚠️ 摊开全部闸门的 evidence —— 产物里"每个数字都能在 check 输出里找到"这条
        #    验收要求它（原先只在 FAIL 时印，与该要求直接冲突）。
        evs = [
            (g.name, results[g.name].evidence)
            for g in gates
            if results[g.name].evidence is not None
        ]
        if evs:
            print(
                f"\n{'-' * 74}\n闸门证据（evidence；产物里的数字应可在此逐个对上）\n{'-' * 74}",
                file=out,
            )
            for n, e in evs:
                t = repr(e)
                print(
                    f"  [{n}] {t[:600]}{'…（完整值用 G.results() 取）' if len(t) > 600 else ''}",
                    file=out,
                )

        # ⚠️ 由 run() 直接印出机检清单：`manifest()` 只能在 run() 之后调用，而 run() 默认
        #    `sys.exit` ⇒ 写在 run() 后面的 manifest() **永不执行且不报错**（试跑实测 B3）。
        #    产物里的「已机检」字样从这段输出里取，⛔ 不手写。
        print("\n" + self.manifest(), file=out)
        print("=" * 74, file=out)
        if exit_on_finish:
            sys.exit(0 if ok_all else 1)
        return ok_all

    # ---- 公开只读结果入口（⛔ 不要去读 `_res` 私有属性）----------------------
    def results(self) -> dict:
        """`{闸门名: {passed, counted, evidence, selftests, selftest_evidence, skipped}}`。

        产物里要求"每个数字都能在 check 输出里找到"时，从这里取 evidence；
        `run()` 也会把它整段印出来（见 `_report` 的「闸门证据」节）。
        """
        if not self._ran:
            raise GateLibError("results() 必须在 run() 之后调用")
        results = {}
        for name, res in self._res.items():
            record = {
                "passed": res.passed,
                "counted": res.counted,
                "skipped": res.skipped,
                "selftests": list(res.selftests),
                "selftest_evidence": deepcopy(res.selftest_evidence),
            }
            try:
                record["evidence"] = deepcopy(res.evidence)
            except Exception as error:  # noqa: BLE001
                record["evidence"] = None
                record["evidence_error"] = f"{type(error).__name__}: {error}"
            results[name] = record
        return results

    # ---- 注册表渲染 --------------------------------------------------------
    def manifest(self) -> str:
        if not self._ran:
            raise GateLibError(
                "manifest() 必须在 run() 之后 —— 未跑过的闸门不能声称已机检"
            )
        out = [
            f"本步机检清单（由 {self.name} 的注册表生成，共 {len(self._gates)} 项）："
        ]
        for g in self._gates.values():
            r = self._res[g.name]
            state = (
                "跳过"
                if r.skipped
                else "已机检"
                if r.counted
                else "未通过"
                if not r.passed
                else "自测未过·不计入"
            )
            n_ok = sum(1 for _, ok, _ in r.selftests if ok)
            out.append(
                f"  - {g.name}：{g.desc or '(无描述)'} —— {state}"
                f"（inputs={list(g.inputs)}，自测 {n_ok}/{len(r.selftests)}）"
            )
        return "\n".join(out)

    def claim(self, name: str) -> str:
        """声称某项已机检。不存在 / 未通过 / 自测未过 ⇒ 抛错，编不出来。"""
        if not self._ran:
            raise GateLibError("claim() 必须在 run() 之后调用")
        if name not in self._gates:
            raise GateLibError(
                f"声称「{name} 已机检」，但注册表里**没有这个闸门**。"
                f"现有：{', '.join(self._gates) or '(空)'}"
            )
        r = self._res[name]
        if r.skipped:
            raise GateLibError(f"声称「{name} 已机检」，但它被跳过了：{r.skipped}")
        if not r.passed:
            raise GateLibError(f"声称「{name} 已机检」，但它 FAIL 了")
        if not r.counted:
            raise GateLibError(f"声称「{name} 已机检」，但它的自测未通过 ⇒ 不计入验收")
        return f"{name}（{self._gates[name].desc}）已机检通过"


if __name__ == "__main__":  # pragma: no cover
    print(__doc__)
