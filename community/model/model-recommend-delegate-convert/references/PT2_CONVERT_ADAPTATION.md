# 为 torchair 补写 ge_converter —— 以 `aten.item` 为完整案例

> 适用场景：`convert_pt2_to_epair.py`（即 `torch_delegate.export_to_epair` → torchair `_optimize_and_convert`）
> 在某个 aten 算子上崩溃，报 `... ge_converter is not implemented!`、`NotImplementedError`、
> `'>=' not supported between instances of 'ValuePack' and 'int'`、`Cannot convert ...` 等。
>
> 本文记录一次真实适配： `目标模型.pt2` 含 8 个 `aten.item`，torchair 无可用 converter，
> 从「补一个 item converter」一路挖到「data-dependent 动态 shape + 导出守卫链」的完整适配，直到 epair
> 能被 C++ 加载器**全图 offload + 编译加载**（并记录「透传省 IR」为何反而把加载器搞挂）。
> 所有路径以目标机器上的 torchair 安装目录 `$TN` 为基准，动态获取（勿硬编码绝对路径）：
>
> ```bash
> TN=$(python3 -c "import torch_npu, os; print(os.path.join(os.path.dirname(torch_npu.__file__),'dynamo','torchair'))")
> ```

---

## 0. 先建立心智模型：torchair 怎么把一个 fx 节点变成 GE 算子

转换主流程在 `$TN/ge/ge_graph_ascend.py::_optimize_and_convert`：

```text
ep.run_decompositions(npu_decomps)      # ① 复合算子先分解: to.dtype→_to_copy, linear→bmm, narrow→slice ...
  → _optimize_fx(...)                   # ② 图优化 pass (view→reshape, noop 消除, 符号输入优化 ...)
  → _create_shape_env / _rebuild_inputs # ③ 重建符号输入 (backed symint → 新 shape_env)
  → _NpuGraphConverter.run(...)         # ④ 逐节点解释执行, 调 converter 建 GE 图
```

第 ④ 步每个 `call_function` 节点走 `$TN/npu_fx_compiler.py::_NpuGraphConverter._wrap`：

```text
meta_outputs = 基类 Interpreter 在 FakeTensorMode 下跑一遍 target(args_meta)   # 求「元信息」(shape/dtype/SymInt)
args_npu     = _unpack_npu(args)                                              # 取每个 ValuePack 的 .npu (GE 张量)
npu_outputs  = graph.parse_node(target, args_npu, kwargs_npu, meta_outputs)   # 调 ge_converter 建 GE 算子
return ValuePack(meta_outputs, npu_outputs)                                   # 打包「元信息 + GE 张量」
```

**核心数据结构 `ValuePack`**（`$TN/core/_concrete_graph.py`）：每个节点的结果是 `ValuePack(meta, npu)` 双流——
`meta` 是 FakeTensor / SymInt（符号语义），`npu` 是 GE 张量（实际构图）。二者一路并行传递。

**converter 的查找顺序**（`$TN/_ge_concrete_graph/fx2ge_converter.py::parse_node` → `get_or_auto_gen_converter`）：

| 顺序 | 来源 | 说明 |
|---|---|---|
| 1 | 分解 | `run_decompositions` 已把复合算子拆成有 converter 的核心算子 |
| 2 | 显式 converter | `$TN/_ge_concrete_graph/ge_converter/aten/<op>.py` 里 `@register_fx_node_ge_converter(...)` |
| 3 | 自动生成 | `get_or_auto_gen_converter` 按算子名映射 GE 原生算子（softmax/linear/__and__ 等靠它，**离线探测不可靠**）|
| 4 | mock 节点 | 都没有 → `_create_mock_node_for_op`，打 warning，运行期可能 fallback/报错 |

> ⚠ **关键认知**：「某算子没有显式 converter」**不等于**一定失败——它可能被分解、被自动生成、或 mock。
> 真正的**硬阻塞**只有两类：
>
> - **A. STUB**：显式 converter 存在，但函数体就是 `raise NotImplementedError`（适配前的 `aten.item`/`narrow`/`_local_scalar_dense`）。
> - **B. GUARD**：`operator.ge/le/gt/lt` 作用在 unbacked SymInt 上、以及 `_assert_scalar`/`sym_constrain_range_for_size`。
>
>   它们是 **builtin / 无 GE 语义**，绕过 converter 机制，是 torch.export 为「数据依赖动态 shape」插的死守卫。

注册机制细节：`@register_fx_node_ge_converter(op)` 把（`functools.wraps` 包装后的）函数挂到 `op._ge_converter`
（挂不上才退回 `_CONVERTERS` 字典）。`aten/__init__.py` 用 `pkgutil.iter_modules` **自动导入目录下所有 .py**，
所以**新增 converter 只需在 `ge_converter/aten/` 下建文件**，无需改 `__init__`。

---

## 1. 诊断：一次性找出全图阻塞点（别一个个试错）

大图上千节点，转换只抛「第一个」阻塞，修一个再跑非常费时。先用预检脚本扫全图：

```bash
python3 scripts/diagnose_missing_converter.py model_norm.pt2
```

它复现转换的分解步骤后分类输出：

- **[A] STUB 算子**：用 AST 精确判定「去掉 docstring 后函数体只剩一条 raise」——避免把 `embedding`

  这种「主体是真实现、只在 `if scale_grad_by_freq:` 里条件性 raise」误判为阻塞。

- **[B] 守卫节点**：builtin 比较 / `_assert_scalar` / `sym_constrain_*` / item 来源 / unbacked 符号，

  并检查**适配状态**（no-op converter 是否就位、`ValuePack` 是否有比较 dunder）。

- **[C] 无显式 converter**：仅提示（多数会被分解/自动生成），不是定论。

`目标模型` 的实测报告（适配后）：`[A] 0`、`[B] 24 builtin比较 + 28 sink + 8 item，全部✓已适配`、
`[C] softmax×36 / linear×28 / __and__×12`（转换时自动生成，最终 GE 图里是 Softmax/BatchMatMul/BitwiseAnd）。

---

## 2. 案例主线：`aten.item` 从「补一个 converter」到「适配整条动态 shape 链」

### 2.1 现象与第一个坑

`aten.item.py` 原本是纯桩：

```python
@register_fx_node_ge_converter(torch.ops.aten.item.default)
def conveter_aten_item_default(self: Tensor, meta_outputs: TensorSpec = None):
    """NB: aten::item(Tensor self) -> Scalar"""
    raise NotImplementedError("torch.ops.aten.item.default ge_converter is not implemented!")
```

`item` 语义：从**单元素** tensor 取出标量。GE 里标量就是 **rank-0 张量**，所以最直接的等价是
`Reshape(self, [])`（值与 dtype 不变，只把 shape 塌成标量）。先写这个版本，并用**最小端到端编译**验证：

```python
# tiny 验证: item 喂给 mul, 编译后与 eager 逐位对拍
class M(torch.nn.Module):
    def forward(self, x, s): return x * s.item()
ep = torch.export.export(M().npu(), (x, s))         # 图里出现 aten.item.default → aten.mul
backend = torchair.get_npu_backend(compiler_config=torchair.CompilerConfig())
out = torch.compile(ep.module(), backend=backend, dynamic=False)(x, s)
assert torch.allclose(out, M().npu()(x, s))          # float / int / 多维单元素 [1,1,1] 均 PASS
```

> 经验：**任何新 converter 都先用几行的 tiny 模型端到端验证**（export→torchair.compile→对拍 eager），
> 比直接在大图上跑省几十倍时间。

### 2.2 真实模型的意外：item 不是「取值」，是「产生动态维度」

tiny 模型里 `item` 的结果被当**数值**用（`x * s.item()`）。但 `目标模型` 里源码是
`o = offset.reshape(()).to(torch.int64).item()`，`o` 被当成 **narrow/slice/expand 的动态维度**。
导出后 `item` 的 `meta['val']` 是 **unbacked SymInt**（`u0..u7`），并牵出一整条守卫链：

```text
item ──> u6 (unbacked SymInt)
  ├─ operator.ge(u6, 0) ─┐
  ├─ operator.le(u6, C) ─┼─> aten._assert_scalar(...)        # 24 个死守卫, 无计算语义
  ├─ operator.gt(u6, 0) ─┘
  ├─ aten.sym_constrain_range_for_size(u6)                   # 4 个, 无 users
  ├─ operator.add(u6, u7) ─> aten.slice.Tensor(动态 start/end)
  └─ aten.narrow/expand(动态 shape)  ──(分解后)──> slice.Tensor / expand
```

转换在 `operator.ge(%item, 0)` 处崩：`'>=' not supported between instances of 'ValuePack' and 'int'`。
根因：`operator.ge` 是 **builtin 且非二元算子**，`_wrap` 直接走 `基类Interpreter(target, args)`，
对 **ValuePack** 求 `ValuePack >= 0`，而 `ValuePack` 没有比较 dunder。

### 2.3 完整适配集（全部在 torch_npu 侧，**不动模型**）

要让这条链跑通，需要 4 处适配。前 3 个是新增/改写 converter 文件（放 `ge_converter/aten/` 下即自动注册），
第 4 个是给 `ValuePack` 补比较 dunder。

**(1) `ge_converter/aten/item.py`** —— 产出 rank-0 标量 GE 张量：`return ge.Reshape(self, dtype_promote([], target_dtype=DataType.DT_INT64))`。
⚠ **不能**为了省节点而「输入已 rank-0 就 `return self`」透传——那样 epair C++ 加载器会挂，详见 §3.2。

**(2) `ge_converter/aten/_assert_scalar.py`** —— 死守卫，no-op：

```python
from torchair._ge_concrete_graph.ge_converter.converter_utils import *

@register_fx_node_ge_converter(torch.ops.aten._assert_scalar.default)
def conveter_aten__assert_scalar_default(self: Any, assert_msg: str, meta_outputs: TensorSpec = None):
    """NB: aten::_assert_scalar(Scalar self, str assert_msg) -> ()"""
    return None      # 无计算、无输出 → GE 图里不建任何节点
```

**(3) `ge_converter/aten/sym_constrain_range_for_size.py`** —— 同理 no-op：

```python
from torchair._ge_concrete_graph.ge_converter.converter_utils import *

@register_fx_node_ge_converter(torch.ops.aten.sym_constrain_range_for_size.default)
def conveter_aten_sym_constrain_range_for_size_default(
    size: Any, *, min: Optional[int] = None, max: Optional[int] = None, meta_outputs: TensorSpec = None,
):
    """NB: aten::sym_constrain_range_for_size(Scalar size, *, int? min=None, int? max=None) -> ()"""
    return None
```

> converter 返回 `None` 时，`parse_node` 的 `_record_ascend_ir` 记成 `ops=[]`，该 fx 节点在 GE 图里**没有对应算子**——
> 这对**无输出**的断言/约束（`_assert_scalar`/`sym_constrain`）成立。但**别**把这套用到「有输出、被下游消费」的
> 算子上（如 item 透传 `return self`）：导出侧看着 IR 没了，C++ 加载器却会 `PlanNoOpPassthrough` 报错，详见 §3.2。

**(4) `$TN/core/_concrete_graph.py` 的 `ValuePack`** —— 补比较 dunder，让 builtin 守卫在**符号 meta** 上求值：

```python
class ValuePack:
    ...
    def _cmp_meta(self, other):
        # operator.ge/le/gt/lt 在导出图里只作为 unbacked SymInt 的守卫表达式 (喂给 _assert_scalar),
        # 在符号 meta 上求值即可; npu 侧无意义。
        lhs = self._meta
        rhs = other._meta if isinstance(other, ValuePack) else other
        return lhs, rhs

    def __ge__(self, other):
        lhs, rhs = self._cmp_meta(other); return lhs >= rhs
    def __le__(self, other):
        lhs, rhs = self._cmp_meta(other); return lhs <= rhs
    def __gt__(self, other):
        lhs, rhs = self._cmp_meta(other); return lhs > rhs
    def __lt__(self, other):
        lhs, rhs = self._cmp_meta(other); return lhs < rhs
```

> 为什么不在 `_is_binary_operator` 里加 `operator.ge` 走 converter 路径？因为那样 `meta_outputs` 会是 SymBool
> （非 TensorSpec），后续 `set_ge_outputs`/`_get_value_pack` 按张量处理会别扭；而守卫结果只喂 no-op 的
> `_assert_scalar`，npu 侧根本不需要 GE 张量。让 `ValuePack` 直接在符号 meta 上比较是最小且最贴合语义的改法。
> 注意**只加 `ge/le/gt/lt`，不要加 `__eq__/__ne__`**（会破坏 ValuePack 作为字典键/集合元素的默认身份语义）。

适配后整条链在**转换阶段**跑通：item 产出 rank-0 GE 标量张量（运行时偏移值）→ 作为动态 begin/end/shape
流入 `StridedSliceV2`/`BroadcastTo`；`_assert_scalar`/`sym_constrain` 经 no-op converter 消失。
`目标模型.epair` 得以导出（`export_to_epair` 不报错）。

> ⚠ 但「导出成功」≠「能加载运行」。此时 manifest 是 `1503/1527`，差的 24 个正是 `operator.ge/le/gt`
> 死守卫——它们是 builtin、绕过 `parse_node`，**拿不到 ascend_ir**。epair C++ 加载器要求**全图 offload**
> （`converted_nodes == total_nodes`），否则报 `Build skipped: model is not fully offloaded`。
> 而且分解会**重新生成**这些守卫，光在 pt2 里删（normalize 阶段）删不干净。正解见 §3。

---

## 3. 让 epair 真正可加载/可运行（导出成功 ≠ 能用）

`export_to_epair` 不报错只代表「转换阶段」过了。要能被 C++ `EpairModelLoader` 加载并运行，还有两道坎，
都是本次 `aten.item` 实战踩出来的（血泪教训，务必照做）。

### 3.1 坎一：全图 offload —— 死守卫必须在「分解后」删掉

epair 加载器要求 `converted_nodes == total_nodes`（全图 offload），否则：

```text
Build skipped: model is not fully offloaded   (ge_graph_builder.cc)
```

`operator.ge/le/gt`（unbacked SymInt 守卫）是 **builtin**，在 `_wrap` 里走
`is_builtin_callable and not _is_binary_operator` 分支，**绕过 `parse_node`**，因此永远拿不到 ascend_ir
→ 计入「未 offload」。给它们注入空 ascend_ir 也没用：它们**有输出**（SymBool，喂给 `_assert_scalar`），
加载器对「有输出却空 IR」的节点走 `PlanNoOpPassthrough` 并报
`NoOp converter passthrough unsupported for this operator`。

而且 `run_decompositions` 会**重新生成**这些守卫——在 pt2（normalize 阶段）里删了也白删。
**唯一干净的办法：在分解之后、序列化之前，从 `optimized` 图里删掉死守卫链。**
torch_delegate 的 `convert_graph` 已有 `_strip_assert_tensor_metadata(optimized)` 的先例，加一个同类即可：

```python
# torch_delegate/converter/torchair_converter.py
import operator
_GUARD_SINK_TARGETS = frozenset({
    torch.ops.aten._assert_scalar.default,
    torch.ops.aten.sym_constrain_range_for_size.default,
    torch.ops.aten.sym_constrain_range.default,
})
_GUARD_CMP_TARGETS = frozenset({operator.ge, operator.le, operator.gt, operator.lt})

def _strip_unbacked_sym_guards(ep) -> int:
    """删 operator.ge/le/gt/lt → _assert_scalar / sym_constrain_* 死守卫链 (无计算语义)。
    只删死守卫: 比较节点全部 user 都是 sink 才删; 迭代删除处理 sink→cmp 依赖序。item 及其真实
    消费分支 (add/slice/expand) 完全保留。"""
    g = ep.graph
    for n in g.nodes:                      # 安全校验: 比较若喂非守卫, 拒绝删 (可能参与真实计算)
        if n.op == "call_function" and n.target in _GUARD_CMP_TARGETS:
            for u in n.users:
                if u.target not in _GUARD_SINK_TARGETS:
                    raise RuntimeError(f"guard {n.name} feeds non-guard {u.target}; refuse to strip")
    removed, changed = 0, True
    while changed:
        changed = False
        for n in list(g.nodes):
            if n.op == "call_function" and (n.target in _GUARD_SINK_TARGETS or n.target in _GUARD_CMP_TARGETS) and not n.users:
                g.erase_node(n); removed += 1; changed = True
    if removed:
        g.lint(); ep.graph_module.recompile()
    return removed

# convert_graph 内, 紧跟已有的 _strip_assert_tensor_metadata(self._ge_graph_ascend.optimized):
_strip_unbacked_sym_guards(self._ge_graph_ascend.optimized)
```

删完后 `目标模型.epair` 变成 **1475/1475 全 offload**，`CompileAndLoad` 通过（`[OK] 编译加载完成`）。

> 为什么不在 pt2/normalize 阶段删？因为分解会重新生成（实测：pt2 里删掉 52 个，分解后仍冒出 20 个 ge/le）。
> 必须卡在「分解后、序列化前」这个点，即 `convert_graph` 里对 `optimized` 动手。

### 3.2 坎二：item 必须产出**真实 GE 节点**，不能透传

曾试过「输入已是 rank-0 就 `return self`」把 item 的 IR 省掉（少 8 个恒等 Reshape）。**导出侧指标全绿**
（Reshape 84→76、converted_nodes 不变、映射无回退），但 **C++ 加载直接挂**：

```text
PlanConverterNode failed: node_name=node_62_aten_item_default,
reason=NoOp converter passthrough unsupported for this operator
```

原因：item 的输出**被下游消费**（slice/expand 的动态维度）。加载器的 `PlanNoOpPassthrough` 只支持
**无输出**的 no-op（如 `_assert_scalar`），不支持「有输出、靠透传上游张量」的 item。
**结论：item converter 必须 `return ge.Reshape(self, [])` 产出真实节点**，哪怕输入已是 rank-0
（这个恒等 Reshape 会被 ATC 图优化折叠，运行期几乎零成本）。

> 通用教训：「把算子转成空 / 透传」只对**无下游消费者的 no-op**（断言、约束）成立；
> **凡输出被消费的算子，converter 必须产出真实 GE 节点**。导出侧的 op 计数/映射检查发现不了这个问题，
> **必须真正用 C++ `EpairModelLoader` 加载一遍**才算数。

### 3.3 坎三：data-dependent 动态 shape 的运行期内存爆炸

全 offload + 编译加载通过后，`RunModelWithStreamAsync` 仍可能 OOM：

```text
AllocHbmMem ... [AllocMemHbm_BroadcastTo_*] malloc failed, tensor size=3165568032 (~3.16GB)
driver error: out of memory
```

根因：`item` 产生的是 **unbacked SymInt（`hint=None`）**，`expand`→`BroadcastTo` 的输出 shape 含该动态维。
GE 对动态 shape 算子做**静态内存规划**时，按该维的（很大）上界/回退值预留缓冲（本例 u7≈24731 →
`(24731,2000,16)` fp32 ≈ 3.16GB），**与运行期实际输入无关**（随机/真实输入 alloc 尺寸完全相同即铁证）。

应对：

- 这是**模型导出层面**的特性（`offset.reshape(()).item()` 造出无界数据依赖维），不是 converter bug。
- 想跑通：① 换空闲 HBM 足够的卡（本例 16 张卡每张仅剩 ~5GB，共享机被占满）；

  ② 导出时把 `u0..u7` 的取值范围**收紧到真实上界**（如实际候选数），让 GE 少预留——属模型/导出侧改动。

- 随机输入对这类模型天然不安全（动态维被垃圾值放大），务必用真实输入（`inputs.npz`）。
- ★ **更彻底的解法见 §6**：那个 3.16GB 的 `(u,2000,16)` 其实是 `select(expand(x))` 死广播，折叠掉即可

  根除 OOM（逐位等价），顺带还能把 batch 广播的 bmm 折成 2D MatMul 再提速 ~2.6×。

---

## 4. 编写任意 ge_converter 的通用 checklist

1. **定位算子 schema**：`torch.ops.aten.<op>.<overload>._schema`，照签名写 converter 形参

   （末位加 `meta_outputs: TensorSpec = None`，框架据签名里有无 `meta_outputs` 决定是否传 `require_meta`）。

2. **先确认是不是真阻塞**：跑 `diagnose_missing_converter.py`。可能它会被分解（`to.dtype`→`_to_copy`）

   或自动生成（`softmax`/`linear`），那就**不用写**。

3. **找等价 GE 算子**：参考同目录邻近 converter（`ge.Reshape/Squeeze/Cast/StridedSliceV2/BroadcastTo/...`）。

   标量↔rank-0、size-1 维折叠、dtype 用 `dtype_promote(..., target_dtype=DataType.DT_INTxx)`。

4. **no-op 只对「无输出」算子成立**：断言/约束类（`_assert_scalar`/`sym_constrain`）`return None` 让 IR 消失是安全的；

   但**凡输出被下游消费的算子（如 item）必须产出真实 GE 节点**，`return self` 透传会让 epair C++ 加载器
   `PlanNoOpPassthrough` 报错（§3.2）。恒等 Reshape 会被 ATC 折叠，运行期几乎零成本，别为省它冒险。

5. **新建文件即注册**：放 `$TN/_ge_concrete_graph/ge_converter/aten/<op>.py`，`aten/__init__.py` 自动导入。

   改完**删对应 `__pycache__/*.pyc`** 防止用到旧字节码。

6. **tiny 端到端验证**：几行的 `nn.Module` → `torch.export` → `torchair.compile` → 对拍 eager（覆盖 dtype/shape 变体）。
7. **大图验证要验到「能加载能跑」**：`epair_load` 比对 GE 算子计数 / `converted_nodes==total_nodes`（全 offload）/

   映射无回退只是第一步；**必须再用 C++ `EpairModelLoader` 实跑一遍**（CompileAndLoad + RunModelWithStreamAsync），
   导出侧全绿 ≠ 能加载（§3.1/§3.2 的坑都在加载期才暴露）。data-dependent 动态 shape 还要留意运行期 OOM（§3.3）。

8. **builtin / 守卫类**特殊处理：`operator.*` 比较、`_assert_scalar`、`sym_constrain_*` 不走常规 converter，

   参考 §2.3（ValuePack dunder + no-op converter）；且死守卫会被分解**重新生成**，须在 `convert_graph` 里
   对 `optimized` 图**分解后再删一次**才能全 offload（§3.1）。

---

## 5. 关键文件地图

`$TN` 为目标机器的 torchair 安装目录，动态获取（见文首）。以下为包内相对结构，机器无关：

```text
$TN = $(python3 -c "import torch_npu, os; print(os.path.join(os.path.dirname(torch_npu.__file__),'dynamo','torchair'))")

$TN/_ge_concrete_graph/ge_converter/aten/item.py                      # ← item converter (本文 §3 最终版)
$TN/_ge_concrete_graph/ge_converter/aten/_assert_scalar.py            # ← 新增 no-op (本文 §2.3)
$TN/_ge_concrete_graph/ge_converter/aten/sym_constrain_range_for_size.py  # ← 新增 no-op
$TN/_ge_concrete_graph/ge_converter/aten/__init__.py                  # pkgutil 自动导入本目录所有 .py
$TN/_ge_concrete_graph/ge_converter/converter_utils.py               # converter 里 `import *` 的工具集 (ge/DataType/dtype_promote...)
$TN/_ge_concrete_graph/fx2ge_converter.py                            # 注册/分发/parse_node/_record_ascend_ir/set_ge_outputs/get_or_auto_gen_converter
$TN/core/_concrete_graph.py                                          # ValuePack (本文 §2.3 加比较 dunder)
$TN/npu_fx_compiler.py                                               # _NpuGraphConverter._wrap (meta/npu 双流, builtin 分流)
$TN/ge/ge_graph_ascend.py                                            # _optimize_and_convert (转换总入口)
$TN/ge/_ge_graph.py                                                  # Tensor/TensorSpec (symsize/rank/dtype/set_meta)
```

torch_delegate 侧（本文的 §3.1 死守卫删除与 §6 两类折叠 pass 打在这里，跨机同步时与 torchair 补丁一起带走，见 §8.1）：

```text
.../torch_delegate/converter/torchair_converter.py   # convert_graph: 调 _optimize_and_convert; 剥 _assert_tensor_metadata;
                                                     #   _strip_unbacked_sym_guards(§3.1); _fold_expand_select / _fold_broadcast_bmm(§6)
.../torch_delegate/epair/writer.py                   # _inject_ascend_ir / geo_2_fxo / _resolve_input_names (映射静默 skip 在此)
.../torch_delegate/epair/reader.py                   # epair_load → EpairContents(ep, ep_json, manifest)
```

---

## 6. data-dependent 动态 shape 的性能优化（两个逐位等价图折叠）

§3.3 的 OOM 根因是 `item` 派生的 unbacked 维 `u`（被 GE 按大上界静态预留）。除了「换大卡 / 收紧 u 范围」，
更彻底的办法是**在导出时把图里沿 batch 维的冗余广播折叠掉**——`目标模型` 上有两类，均**逐位等价**，
已固化进 `convert_graph`（分解前对 `ep` 调用），独立工具见 `scripts/fold_expand_select.py`。

### 6.1 优化①：死广播 `select(expand(x)) → select(x)`（解 OOM）

```text
select( expand(x_(1,2000,16) -> (u,2000,16)), dim=0, idx=0 ) -> (2000,16)      # 24 处
```

先把 batch=1 广播成 `(u,2000,16)`（u≈24731 → 单张量 **~3.16GB**，运行期 OOM 元凶），紧接着 `select`
只取一片又退回 `(2000,16)`。`expand` 是纯 view/复制（无算术），各片相同，故
`select(expand(x),dim,idx) ≡ select(x,dim,0)`（仅当 `x.shape[dim]==1`）。折叠后大张量消失。

```python
node.replace_input_with(expand_node, expand_node.args[0])   # select 的输入从 expand 改接到 x
node.args = (node.args[0], dim, 0)                          # idx 归 0 (x 该维只有 1 片)
# expand 若无其它 user -> erase + eliminate_dead_code
```

### 6.2 优化②：batch 广播的 `bmm → 2D matmul`（BatchMatMulV2→MatMulV2）

```text
bmm( A=(u,1,K), B=expand(B0=(1,K,N)) )  -> (u,1,N)                              # 48 处
bmm( A=(u,1,K), B=transpose(expand(B0=(1,N,K)),(-1,-2)) ) -> (u,1,N)
```

B 的每个 batch 切片都相同（来自 batch=1 的 B0），逐 batch 的 `(1,K)@(K,N)` 等价于一个 2D 矩阵乘：

```text
C=(u,1,N) = unsqueeze( matmul( squeeze(A,1)=(u,K), B2=(K,N) ), 1 )
B2 = squeeze(B0,0)              # direct
B2 = transpose(squeeze(B0,0),0,1)  # transposed
```

用 `squeeze/unsqueeze/transpose`（**不要**用带符号 size 的 reshape，避免 SymInt 进 size 列表）。
收益：不再物化 `(u,K,N)` expand；GE 走 `MatMulV2`(2D) 而非 `BatchMatMulV2`(3D)。

> ★★ **最关键的判定：B 必须是「真广播」才能折叠。** 本模型还有 24 个 `X=50` 的 bmm，其 B 来自
> `embedding(weight=(2000,16), indices=topk_50(u,50))`——**每个 batch 各自的 top-50 gather**，
> 不是广播！折叠它会让所有 batch 共用同一组 key → **结果错**。判定法：沿 B 的生产链**只穿透纯形状算子**
> （transpose/reshape/view/cast/expand），看根是不是 `expand(batch=1)`；遇到 `embedding/gather/select`
> 等按 batch 取数的算子即为 per-batch，**不可折叠**。（注意：embedding 的 weight 上游可能也有 expand，
> 但那是被 gather 消费的另一条路，别误判——必须看 B 自己的根。）

### 6.3 验证：必须逐位对拍（两层）

1. **eager 层**（图变换是否等价）：`scripts/fold_expand_select.py in.pt2 out.pt2 --bmm` 产出折叠版，

   再 `scripts/compare_pt2_parity.py in.pt2 out.pt2 --pack <真实输入包>` → 要求 `torch.equal=True`。

2. **epair 层**（GE 换 kernel 后是否仍等价，BatchMatMulV2→MatMulV2 归约顺序可能变）：

   demo 加 `--dump_out DIR` 落盘完整输出原始字节，跑折叠前后两份 epair，比 md5：

   ```bash
   ./run.sh old.epair --input_dir real_inputs.bin --warmup 1 --iters 1 --dump_out /tmp/a
   ./run.sh new.epair --input_dir real_inputs.bin --warmup 1 --iters 1 --dump_out /tmp/b
   python3 -c "import numpy as np,hashlib;[print(i,hashlib.md5(np.fromfile(f'/tmp/{d}/output_{i}.bin',dtype=t).tobytes()).hexdigest()) for d in 'ab' for i,t in [(0,'<i8'),(1,'<f4')]]"
   ```

   `目标模型` 实测两层都 **bit-exact**（md5 完全相同）。

### 6.4 实测收益（目标模型，真实输入）

| 版本 | 延迟 | BroadcastTo | BatchMatMul/MatMul | 5GB 空闲卡 |
|---|---|---|---|---|
| 原始 | 176–185 ms | 160 | 72 / 0 | ❌ OOM（3.16GB）|
| ①折叠死广播 | 103.7 ms | 136 | 72 / 0 | ✅ |
| ①+②bmm→matmul | **70.0 ms** | **88** | **24 / 48** | ✅ |

端到端 **~2.6×**，显存大降，全程逐位一致。剩 24 个 BatchMatMul 是 per-batch 的 X=50 SIM 分支（正确保留）。

> 通用经验：data-dependent 动态 shape 模型里，「沿 batch 维的 expand」往往是冗余（后面被 select 取一片、
> 或被 batch 广播的 bmm 消费）。导出前扫一遍 `expand`，能折叠的死广播 / 广播 bmm 折叠掉，既省显存又提速，
> 且都是逐位等价的安全改写。**但务必区分「真广播」与「per-batch gather」**，后者折叠会改结果。

---

## 7. TopKV2 k dtype 案例：torchair 类型提升的连带污染

### 7.1 现象

图手术把 topk 输入 x 从 fp32 降到 int8/int16 后（converter 接受、转换成功），运行期 `CompileAndLoad status=1`，
C++ 侧无任何错误消息（主日志、ASCEND_GLOBAL_LOG_LEVEL=1、plog 均无输出）。根因要靠逻辑推演 + A/B 实验锁定：
同一构图下 fp32/int16 输入正常编译，**唯一变量是 x 的 dtype → 编译期拒绝 int8**。

### 7.2 根因链

torchair 有整数常量类型提升机制（`_auto_type_promotion_for_const` 类逻辑）：x 为整型输入时，topk 的 k 常量
（python int）的 dtype 会**被连带提升为与 x 相同**。TopKV2 的 IR 定义只接受 `DT_INT32` 类型的 k →
`TopKV2InferShape` 校验失败，报 `The type of k Error!`。

- **int16 能侥幸通过**：DT_INT16 不在 torchair 的整数 dtype 白名单内，k 回落默认 DT_INT32。
- **int8 必挂**：DT_INT8 在白名单内，k 被提为 DT_INT8 → 编译拒绝。且 int8 降精度本身还需芯片支持

  （见 PERF_TUNING_PLAYBOOK.md 芯片×dtype 支持矩阵），双重约束。

- torchair 的类型提升是**全局连带**的：给某算子输入换 dtype 时，检查同算子常量参数是否被连带。

### 7.3 解法（三选一，按可用性排序）

1. **补 topk.py converter**（治本）：torchair `_ge_concrete_graph/ge_converter/aten/topk.py` 里把 k 强制

   构造为 DT_INT32（不随 x 提升）。改动后删对应 `__pycache__`。同步到所有机器（见 §8）。

2. **换 dtype 白名单外的类型**（如 int16）：k 自动回落 DT_INT32，侥幸通过——但这是侥幸不是设计，换

   torchair 版本可能失效。

3. **应急 JSON 修复**：converter 补丁打不进去时，用 `scripts/convert_pipeline/fix_topk_k_dtype.py` 直接

   改 epair zip 内 JSON 中 topk 节点 k 常量的 dtype 字段（解编译之急，不解决类型提升源头）。

### 7.4 教训

`CompileAndLoad status=1` 无错误输出时，先做 **dtype 维度的 A/B 对照**（同构图换 dtype 逐个试），
把「编译拒绝」从「环境问题」中分离出来；再看 IR 定义约束（哪些 dtype 是算子 IR 白名单）。

---

## 8. converter 补丁跨机器同步清单

torchair 的 converter 补丁**打在 python 包目录里**（`torch_npu/dynamo/torchair/_ge_concrete_graph/`），
pip/换机/换环境都不会自动带上——这是多机协作时「同一模型一边能转一边失败」的头号原因。

### 8.1 标准补丁集（6 文件）

torchair 侧（5 文件）：

| 文件 | 作用 |
|---|---|
| `ge_converter/aten/item.py` | item 产出 rank-0 Reshape（勿透传） |
| `ge_converter/aten/_assert_scalar.py` | 新增 no-op converter（守卫链） |
| `ge_converter/aten/sym_constrain_range_for_size.py` | 新增 no-op converter（守卫链） |
| `core/_concrete_graph.py` | `ValuePack` 补比较 dunder（§2.3，让 builtin 守卫在符号 meta 上求值） |
| `ge_converter/aten/topk.py` | k 强制 DT_INT32（§7） |

torch_delegate 侧（1 文件）：

| 文件 | 作用 |
|---|---|
| `converter/torchair_converter.py` | `_strip_unbacked_sym_guards`：分解后删死守卫（全图 offload，§3.1）；`_fold_expand_select` / `_fold_broadcast_bmm` 折叠 pass（§6） |

### 8.2 同步流程

1. 源机器：`cp` 这 6 个文件到中转目录（原版先备份）。
2. 目标机器：torchair 5 文件覆盖 `$TORCH_NPU/dynamo/torchair/...` 对应路径，

   torch_delegate 1 文件覆盖其源码包 `converter/` 目录。

3. **必须删 `__pycache__`**：`find <torchair目录> -name __pycache__ -exec rm -rf {} +`，否则 py 缓存不刷新。
4. 验证：跑同一 pt2 转换，成功即对齐。

### 8.3 环境类坑（附）

- **PYTHONPATH 前缀覆盖**：`PYTHONPATH=xxx python3` 会覆盖 .bashrc/source 导出的 CANN 路径，

  GE InitCannKB 在当前解释器 `import tbe` 硬失败（`No module named 'tbe' → GEInitializeV2 failed`）。
  正确：`export PYTHONPATH=xxx:$PYTHONPATH` 追加。可用 import hook 抓 sys.path 快照定位。

- **日志污染命令捕获**：`ASCEND_GLOBAL_LOG_LEVEL=1` 时 `TORCH_PKG_DIR=$(python3 -c "...")` 捕获结果混入

  日志 → 后续拼 LD_LIBRARY_PATH 报 `Argument list too long`。调试日志与命令捕获不要混用。

- **GE 图导出**：`DUMP_GRAPH_LEVEL=2/3` + `DUMP_GRAPH_FORMAT=txt` + `PRINT_MODEL=1` + `DUMP_GE_GRAPH=2`；

  当前 GE 版本 `DUMP_GRAPH_PATH` 不生效，文件落进程工作目录。
