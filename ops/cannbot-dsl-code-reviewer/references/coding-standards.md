# Python DSL 编码规范

本规范用于编写和评审 CANNBotDSL 算子。正文按小节列出可单独检查的要求，较长的代码对照可按需展开。

[导入](#imports) · [包结构](#packages) · [格式](#format) · [编译与缓存](#cache) · [文档字符串](#docstrings) · [缓冲区](#buffers) · [流水同步](#sync) · [视图与打包](#delivery) · [公共接口与 AOT](#interfaces) · [检视清单](#checklist)

## 0. 遗留问题

| 事项 | 当前结论 |
| --- | --- |
| 编译缓存 | 缓存接口、缓存键和清理要求已补充，见 5.2～5.4。 |
| 二进制编译对 Torch 的依赖 | 编译本身理论上可以独立运行。当前编译入口与 Torch 接口位于同一文件，实际构建时仍需 Torch。 |
| 二进制编译异常 | 编译失败时保留日志并输出异常堆栈，无需专门捕获该异常。 |

## 1. 文档说明

Python 命名、格式和文档字符串参考 [PEP 8](https://peps.python.org/pep-0008/) 和 [PEP 257](https://peps.python.org/pep-0257/)。DSL 别名、120 列上限、算子包布局、硬件流水和 Native 发布流程属于本项目约定。

示例取自 `attn_prologue` 的重构。标注为历史写法的代码用于说明变更原因，当前包结构见第 3 节，发布接口见第 10 节。

<a id="imports"></a>

## 2. 统一 import 方式和调用命名空间

### DSL-C02.1 按子系统使用统一别名

框架接口通过 `cbd.*` 调用，寄存器接口通过 `reg.*` 调用，AICPU 接口通过 `aicpu.*` 调用。每个文件只导入实际使用的子系统。

```python
import cannbotdsl as cbd
import cannbotdsl.reg as reg
import cannbotdsl.aicpu as aicpu
```

同一文件混用完整模块名、`from cannbotdsl import ...` 或 `rr` 等别名，会使同一接口出现多种调用方式。

<details>
<summary>框架和寄存器接口的导入对照</summary>

原 host 模块混用了模块名和直接导入的名称。

```python
import cannbotdsl
from cannbotdsl import (
    TensorSpec,
    dtypes,
    host,
)


def _dynamic_index_spec(tiling):
    return TensorSpec(
        (cannbotdsl.Dim("TOKENS", 1, tiling.token_count, 1), 1), dtypes.int64
    )
```

原 kernel 还为寄存器模块使用了另一套别名。

```python
import cannbotdsl
import cannbotdsl.reg as rr
from cannbotdsl import from_tensor

rr.vstore(dst, feature_vector_idx * VL, value, mask)
```

统一别名后，调用点直接表明接口所属模块。

```python
import cannbotdsl as cbd
import cannbotdsl.reg as reg
import cannbotdsl.aicpu as aicpu


def _dynamic_index_spec(tiling):
    return cbd.TensorSpec(
        (cbd.Dim("TOKENS", 1, tiling.token_count, 1), 1), cbd.dtypes.int64
    )


reg.vstore(dst, feature_vector_idx * VL, value, mask)
```

</details>

### DSL-C02.2 调用方从算子包根导入公共 API

由包根的 `__init__.py` 提供公共函数。仓库调用方、独立源码包用户和 wheel 用户均从各自部署方式的包根导入，避免依赖具体主模块或 `impl` 路径。

<details>
<summary>仓库、独立源码包与 Native wheel 的导入路径</summary>

旧调用绕过了包根，依赖内部主模块的位置。

```python
from samples.attention.attn_prologue.attn_prologue import (
    attn_prologue, prepare_attn_prologue, to_nz,
)
```

仓库内调用使用算子包根。

```python
from samples.attention.attn_prologue import (
    attn_prologue, prepare_attn_prologue, to_nz,
)
```

将 `samples/attention` 加入 `PYTHONPATH` 时，使用独立包名。

```python
from attn_prologue import attn_prologue, prepare_attn_prologue, to_nz
```

安装 Native wheel 后，使用 `ops` 下的包入口。

```python
from ops.attn_prologue import attn_prologue, prepare_attn_prologue, to_nz
```

</details>

### DSL-C02.3 同一进程固定使用一种算子包名

一次调用或测试选定一种部署方式。同一进程混用 `samples.attention.attn_prologue`、`attn_prologue` 和 `ops.attn_prologue` 可能加载多个模块副本，导致 Torch custom op 重复注册或编译缓存分裂。

### DSL-C02.4 包内通过相对导入访问绑定入口

公共主模块从 `impl` 子包导入约定的启动入口，如 `from .impl import run as _run`。`impl` 内部的模块也使用显式相对导入。

<details>
<summary>将公共主模块与具体 kernel 文件解耦</summary>

原主模块直接依赖具体 kernel 文件。

```python
from .attn_prologue_kernel import run as kernel_run
```

重构后，包根聚合公共 API，主模块只依赖实现子包的绑定入口。

```python
# 根包 __init__.py：聚合公共 API。
from .attn_prologue import attn_prologue, prepare_attn_prologue, to_nz

# 公共主模块：只依赖 impl 子包暴露的绑定入口。
from .impl import run as _run
```

</details>

### DSL-C02.5 在评审中检查导入边界

文档承诺兼容的范围是包根公共 API。代码检视或 lint 应检查框架别名、仓库内的深层导入、公共主模块对具体 kernel 文件的直接依赖，以及测试中混用包名的情况。

<a id="packages"></a>

## 3. 明确公共接口与内部实现分层

### DSL-C03.1 由包根显式导出公共名称

用户会直接调用、在文档中公布并维护兼容性的接口使用无前导下划线的名称。在包根 `__init__.py` 中导入这些接口，并通过 `__all__` 列出。`__all__` 声明公开集合，调用边界仍由文档和评审共同维护。

<details>
<summary>定义、导出和调用公共函数 foo</summary>

在实现模块中定义公共函数。

```python
# yourpkg/_core.py
def foo():
    ...
```

在包根导出。

```python
# yourpkg/__init__.py
from ._core import foo

__all__ = ["foo"]
```

调用方只依赖包根。

```python
from yourpkg import foo
```

</details>

### DSL-C03.2 包内辅助函数保留下划线前缀

以整个算子包为公开边界。只在包内使用、允许随实现重构的函数保留前导 `_`，即使多个内部文件都调用它。

<details>
<summary>跨文件复用内部函数 _ceil_div</summary>

```python
# yourpkg/_internal_utils.py
def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)
```

```python
# yourpkg/_core.py
from ._internal_utils import _ceil_div
```

</details>

### DSL-C03.3 按职责组织多文件算子

包根 `__init__.py` 只聚合公共接口。根目录主模块负责 Python/Torch 接口、host 侧准备、编译缓存及 AOT 导出。`impl/` 负责 kernel 选择、启动绑定、device kernel 和 tiling。

<details>
<summary>attn_prologue 的源码目录与绑定入口</summary>

早期文件平铺，主模块直接导入 kernel。

```text
attn_prologue/
├── attn_prologue.py
├── attn_prologue_kernel.py
├── attn_prologue_kernel_common.py
├── attn_prologue_kernel_l1_reuse.py
├── attn_prologue_kernel_non_l1_reuse.py
└── attn_prologue_tiling.py
```

```python
from .attn_prologue_kernel import run as kernel_run
```

分层后的源码目录如下。

```text
attn_prologue/
├── __init__.py
├── attn_prologue.py
└── impl/
    ├── __init__.py
    ├── attn_prologue_kernel.py
    ├── attn_prologue_kernel_common.py
    ├── attn_prologue_kernel_l1_reuse.py
    ├── attn_prologue_kernel_non_l1_reuse.py
    └── attn_prologue_tiling.py
```

包根列出该示例的公共名称。

```python
# attn_prologue/__init__.py
from .attn_prologue import attn_prologue, export_attn_prologue

__all__ = ["attn_prologue", "export_attn_prologue"]
```

实现子包聚合绑定入口，公共主模块通过该入口调用。

```python
# attn_prologue/impl/__init__.py
from .attn_prologue_kernel import run

__all__ = ["run"]
```

```python
from .impl import run as _run
```

</details>

### DSL-C03.4 将 host 启动函数与对应的 kernel 接口放在一起

`@cbd.host` 修饰的启动函数与它调用的 kernel 接口在同一实现模块中维护。这样可以在同一处核对启动参数和设备端签名。

<a id="format"></a>

## 4. 保持多行代码紧凑、对齐并控制行宽

### DSL-C04.1 每行控制在 120 列以内

在本规范涉及的算子文件中，能够清楚地写在一行且不超过 120 列的表达式可以收拢。PEP 8 的常用建议是 79 列，也允许团队约定其他上限。

<details>
<summary>收拢 TensorSpec 的返回表达式</summary>

```python
return cbd.TensorSpec((cbd.Dim("TOKENS", 1, tiling.token_count, 1), 1), cbd.dtypes.int64)
```

</details>

### DSL-C04.2 对齐续行，闭括号跟随最后一项

较长的函数参数、多行调用和布局表达式按参数或运算项紧凑排列，保持续行对齐，将闭括号放在最后一个参数或运算项所在行。

<details>
<summary>调用与布局表达式的换行</summary>

原异常消息和布局表达式都将闭括号单独放在一行。

```python
if used > cap:
    raise ValueError(
        f"Buffer {name} requires {used} bytes, exceeding {cap}; reduce its token/output tile"
    )
```

```python
ub_b = (
    self.bm_b * self.b_cols * FP32_BYTES
    + self.bm_b * self.b_cols * 2
    + 2 * self.bm_b * VL * FP32_BYTES
    + VL * FP32_BYTES
)
```

异常消息在行宽允许时可写为一行。

```python
if used > cap:
    raise ValueError(f"Buffer {name} requires {used} bytes, exceeding {cap}; reduce its token/output tile")
```

</details>

**格式化工具的现状。** 原项目的 pre-commit 配置仍需与该约定对齐。以下是当时用于局部规避自动重排的指令，Ruff 和 Black 均可识别。

```python
# fmt: off
```

<a id="cache"></a>

## 5. 集中管理 host 侧编译契约和缓存配置

### DSL-C05.1 由启动和编译模块维护 host 契约

dtype 映射、动态参数的位置和编译配置由负责启动与编译的模块集中维护。kernel 和 launcher 通过绑定入口协作，避免跨模块读取彼此的私有配置。

<details>
<summary>PR #469 中配置归属的历史变更</summary>

原 host 模块从 kernel 模块导入了参数下标、缓存和锁。

```python
from .attn_prologue_kernel import (
    AttnPrologueKernel,
    _CACHE_INDEX_ARG,
    _COMPILED_KERNELS,
    _COMPILE_LOCK,
    _KV_CACHE_ARG,
    _TORCH_TO_DSL_DTYPE,
)
```

当时的调整将启动工厂留在 kernel 模块，将配置移回 host 模块。

```python
from .attn_prologue_kernel import run as kernel_run
```

```python
_TORCH_TO_DSL_DTYPE = {
    torch.int8: cbd.dtypes.int8,
    torch.uint8: cbd.dtypes.uint8,
    torch.int64: cbd.dtypes.int64,
    torch.float32: cbd.dtypes.float32,
    torch.bfloat16: cbd.dtypes.bfloat16,
}

_CACHE_INDEX_ARG = 12
_KV_CACHE_ARG = 13

_COMPILED_KERNELS = OrderedDict()
_COMPILE_LOCK = threading.Lock()
```

launcher 通过工厂创建启动函数。

```python
self.run = kernel_run(self.tiling)
```

这里保留的是 PR #469 的中间实现。PR #581 后的绑定入口见 2.4 和 3.3，当前的缓存写法见 5.2。

</details>

### DSL-C05.2 使用标准库管理编译缓存

无容量上限时使用 `functools.cache`，等价于 `lru_cache(maxsize=None)`。确有容量上限时使用 `functools.lru_cache(maxsize=N)`。由装饰器管理查找、插入和淘汰，避免在算子内另行维护缓存字典和锁。

<details>
<summary>从手工缓存迁移到 functools.cache</summary>

原实现需要自行处理并发访问、查重、淘汰和清理。

```python
_COMPILED_KERNELS = OrderedDict()
_COMPILE_LOCK = threading.Lock()
```

重构后，缓存函数接收启动绑定和张量契约，创建并返回编译产物。

```python
from functools import cache


@cache
def compile_cached(invocation, contracts):
    """按分块规格值和张量契约复用编译产物。"""
    launch = invocation.make_launch()
    return cbd.compile(launch, *_tensor_specs(invocation.plan, contracts))
```

</details>

### DSL-C05.3 用静态绑定和张量契约组成缓存键

键中的绑定与契约应可哈希。相同绑定和相同 `TensorSpec` 应复用编译产物，运行时核数变化不应触发重新编译。使用缓存装饰器后，仍要检查键的正确性、并发编译行为和句柄生命周期。

### DSL-C05.4 在批量 AOT 导出前后清理缓存并关闭句柄

进入批量导出前调用 `cache_clear()`，退出时在 `finally` 中再次清理。不再使用的编译产物句柄应及时 `close()`。完整发布示例见 10.6。

```python
compile_cached.cache_clear()
```

<a id="docstrings"></a>

## 6. 为 kernel 接口和复杂辅助函数补充职责说明

### DSL-C06.1 说明调用契约和流水约束

公共入口说明输入、输出、前置条件及原地修改等副作用。复杂 kernel 辅助函数说明它负责的阶段或数据块，以及影响调用的坐标、布局、同步或执行顺序。

<details>
<summary>说明 KV 面板的坐标与 L1 目标布局</summary>

原注释不足以解释 `n_group` 和 `k_panel` 如何定位预打包权重。

```python
@jit
def _load_b_panel(self, dst, gm_weight, n_group, k_panel):
    tiling = self.tiling
    panel_bytes = PANEL_OUTPUT_TILES * tiling.bn_b * tiling.bk_b
    raw_dst = from_tensor(
        dst, layout=make_layout((1, panel_bytes)), data_format="nd"
    )
```

补全说明后，读者可以从 docstring 确认源面板的行跨度和目标重绑定为 FP8 NZ 视图的时机。

```python
@cbd.jit
def _load_b_panel(self, dst, gm_weight, n_group, k_panel):
    """加载 QB 的一个宽权重 panel，覆盖连续多个 N 输出 tile。

    n_group 指定 head 内的 panel 任务，k_panel 指定归约窗口；函数根据 rank_size/bk_b
    将二维任务坐标换算为预打包权重中的行号，把 panel_bytes 原始字节直接搬到 L1。
    目的暂以 ND 一维字节视图承接搬运，调用方再重绑定为 FP8 NZ 视图并切分各个 N 子块。
    """
    tiling = self.tiling
    panel_bytes = PANEL_OUTPUT_TILES * tiling.bn_b * tiling.bk_b
    ...
```

</details>

### DSL-C06.2 随实现更新 docstring

当参数含义、布局、执行顺序或副作用改变时，一并更新说明。公开模块、类和函数的文档字符串参考 PEP 257，复杂私有 kernel 辅助函数的说明深度按项目约定执行。

<a id="buffers"></a>

## 7. 使用 depth-N RingBuffer 和游标管理多槽缓冲

### DSL-C07.1 用一个 depth-N RingBuffer 表示同类流水槽

内存位置、dtype 和布局相同的多个流水槽，优先表示为一个 `RingBuffer`，用 `depth` 指定槽数。这样可以在分配处直接核对实际缓冲深度。

### DSL-C07.2 由读写游标推进槽位

写入和消费缓冲时，按生产消费顺序使用 `next_write()` 和 `next_read()`。需要跨阶段保留 Tensor 视图时可以保存视图，底层槽位的轮转交给 `RingBuffer` 管理。

<details>
<summary>将多个单槽缓冲改为按深度轮转</summary>

原实现用 `depth=1` 的缓冲列表、偏移量和下标手工选择槽位。

```python
early_s = [
    RingBuffer(
        MemLoc.L1,
        dtypes.float8_e8m0,
        make_layout(...),
        depth=1,
        data_format="nz",
    )
    for _ in range(RESIDENT_K_WINDOWS)
]
early_w = [
    RingBuffer(
        MemLoc.L1,
        dtypes.int8,
        make_layout(...),
        depth=1,
        data_format="nz",
    )
    for _ in range(prefetch_windows)
]

mem_copy(early_s[u].next_write(), ...)
self._load_b_panel(early_w[u].next_write(), ...)
```

调整后，scale 和 weight 按各自所需深度分配，由各自的写游标推进。

```python
early_s = cbd.RingBuffer(
    cbd.MemLoc.L1,
    cbd.dtypes.float8_e8m0,
    cbd.make_layout(...),
    depth=RESIDENT_K_WINDOWS,
    data_format="nz",
)
early_w = cbd.RingBuffer(
    cbd.MemLoc.L1,
    cbd.dtypes.int8,
    cbd.make_layout(...),
    depth=prefetch_windows,
    data_format="nz",
)

cbd.mem_copy(early_s.next_write(), ...)
self._load_b_panel(early_w.next_write(), ...)
```

</details>

<a id="sync"></a>

## 8. 按生产消费关系设置流水同步

### DSL-C08.1 在生产者完成的流水发布，在消费者读取前等待

对每份交换数据，明确哪个核、哪条流水完成写入，以及哪个核、哪条流水首次读取。将 `arrive` 和 `wait` 配对，避免在已有精确通知时再用冗余的全核 `sync_all` 排空流水。

### DSL-C08.2 为不同的数据发布分配独立信号编号

A1 结果与 QR payload/scale 分别发布，消费者应等待各自的信号。示例中 A1 使用跨核编号 `2`，QR 使用 `3`。具体编号属于该实现，核对时应沿每对生产者和消费者追踪。

<details>
<summary>A1 与 QR 的跨核通知和等待</summary>

旧实现的两次跨核发布共用编号 `1`，并依赖全核同步。

```python
@jit
def _publish_a1(self):
    cube_sync_all()
    cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
    cube_sync_block_wait(PIPE.S, 0, mode=0)
    cube_sync_block_arrive(PIPE.FIXPIPE, 1, mode=2)
    vec_sync_block_wait(PIPE.S, 1, mode=2)


@jit
def _publish_qr(self):
    vec_sync_all()
    vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
    vec_sync_block_wait(PIPE.S, 0, mode=0)
    vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
    cube_sync_block_wait(PIPE.S, 1, mode=2)
```

调整后，A1 在 FIXPIPE 完成时发布，QR 在 MTE3 写回完成时发布，两条路径的消费者分别在 MTE2 等待。

```python
@cbd.jit
def _publish_a1(self):
    """发布 A1 交换区并释放配对 AIV，使 A2 归约与 early B 加载重叠。"""
    cbd.cube_sync_block_arrive(cbd.PIPE.FIXPIPE, 1, mode=0)
    cbd.cube_sync_block_wait(cbd.PIPE.FIXPIPE, 1, mode=0)
    cbd.cube_sync_block_arrive(cbd.PIPE.FIXPIPE, 2, mode=2)
    cbd.vec_sync_block_wait(cbd.PIPE.MTE2, 2, mode=2)


@cbd.jit
def _publish_qr(self):
    """发布 AIV 已写出的全部 QR payload 和 scale，允许配对 AIC 开始 QB。"""
    cbd.vec_sync_block_arrive(cbd.PIPE.MTE3, 0, mode=0)
    cbd.vec_sync_block_wait(cbd.PIPE.MTE3, 0, mode=0)
    cbd.vec_sync_block_arrive(cbd.PIPE.MTE3, 3, mode=2)
    cbd.cube_sync_block_wait(cbd.PIPE.MTE2, 3, mode=2)
```

</details>

### DSL-C08.3 将独立预取提前到发布之前

在 `attn_prologue` 的 A1 路径，先发起可并行的 QB 预取，再发布 A1 结果，使搬运与后处理重叠。提前预取时仍需保证 Q 或 QB 对 QR 和 scale 的实际消费发生在数据就绪之后。

### DSL-C08.4 修改同步顺序时重新核对依赖

删除全核同步、调整信号或移动等待点后，逐项核对生产者完成、消费者等待和跨核配对关系。

<a id="delivery"></a>

## 9. 清理冗余实现并同步维护交付配置

### DSL-C09.1 复用已创建的 Tensor 视图

同一槽位、dtype 和布局只构造一次视图。搬运和后续计算使用同一个视图，避免两处转换参数随修改而产生偏差。

<details>
<summary>复用 activation_scale_slot</summary>

原写法在 `mem_copy` 和 `append` 处分别构造相同视图。

```python
scale_slot = l1_sx[s_offset + scale_tile_idx].next_write()
activation_scale_slot = from_tensor(
    scale_slot,
    dtype=FLOAT8_E8M0,
    layout=make_layout(...),
    data_format="zn",
)
mem_copy(activation_scale_slot, ...)

tile_s.append(
    from_tensor(
        scale_slot,
        dtype=FLOAT8_E8M0,
        layout=make_layout(...),
        data_format="zn",
    )
)
```

调整后只转换一次，后续保存已创建的视图。

```python
activation_scale_slot = cbd.from_tensor(
    l1_sx.next_write(),
    dtype=FLOAT8_E8M0,
    layout=cbd.make_layout(...),
    data_format="zn",
)
cbd.mem_copy(activation_scale_slot, ...)

tile_s.append(activation_scale_slot)
```

</details>

### DSL-C09.2 清理无效表达式和过期 TODO

删除重复转换、无效表达式和已失去作用的临时变量。即使只使用一次，能够说明布局、坐标或其他领域含义的变量也可以保留。

### DSL-C09.3 随源文件变更更新 Native 清单

新增或移动 kernel、tiling、`impl/` 文件或 `__init__.py` 时，同步更新 `packaging/native/operators.json` 的 `sources`。核对构建所需的根包与子包入口，并使算子包目录名与导出名一致。

### DSL-C09.4 按交付方式保留公共包结构

Native/AOT 交付保留约定的包目录和所需的 `__init__.py`，使安装后的公共导入路径稳定。构建时可以使用 `impl/` 源码，二进制 wheel 按约定省略 `impl/` 下的实现文件，只交付运行所需内容。

<a id="interfaces"></a>

## 10. 统一公共接口、Torch custom op 与 AOT 发布

### DSL-C10.1 以算子名定义公共调用接口

每个算子都提供以算子名命名的公共函数，明确参数、返回值顺序和原地更新约定。包根只导出承诺维护的调用或准备工具。AOT 函数是否列入公共 API，取决于它是否也被明确作为公共工具导出，注册为发布入口本身不要求包根导出。

<details>
<summary>包根显式列出支持的接口</summary>

```python
__all__ = ["attn_prologue", "export_attn_prologue"]

from .attn_prologue import attn_prologue, export_attn_prologue
```

</details>

### DSL-C10.2 将网络适配留给模型或调用方

由调用方处理网络私有 metadata、KVCache 对象和布局转换，使公共算子保持一套输入输出契约。

<details>
<summary>网络适配层如何改变返回约定</summary>

旧适配类返回 `(kv_cache, qr, q)`，而公共算子返回 `(q, qr, descale_qr)`。同时维护两种返回顺序会增加图模式、AOT 和文档的维护成本。

```python
class NetworkAttnPrologue:
    def compute_win_cache(self, x, kv_cache, attn_metadata, *, attention_type=None, norm_eps=None):
        # 在算子包内解析网络 metadata/KVCache并进行量化、布局转换。
        ...
        q, qr, _ = self._prepared.run()
        return kv_cache, qr, q
```

</details>

### DSL-C10.3 注册 Torch custom op 并声明原地修改

需要接入 Torch 时，使用 `torch.library.custom_op` 注册稳定的命名空间和算子名。用 `mutates_args` 列出实际原地修改的参数。例如 `attn_prologue` 会更新 `kv_cache`。

<details>
<summary>注册 attn_prologue 的 NPU 实现</summary>

```python
@torch.library.custom_op("cannbotdsl::attn_prologue", mutates_args=("kv_cache",), device_types="npu")
def _attn_prologue(
    x: torch.Tensor, ..., kv_cache: torch.Tensor, norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prepared = prepare_attn_prologue(
        wqa, wqb, wkv, descale_wqa, descale_wqb, descale_wkv,
        norm_weight_qr, norm_weight_kv,
        token_count=x.shape[0], rope_width=rope_sin.shape[1],
    )
    return prepared.run(x, descale_x, rope_sin, rope_cos, cache_index, kv_cache, norm_eps=norm_eps)
```

</details>

### DSL-C10.4 公共 Python 函数直接调用同一 Torch 实现

对已接入 Torch 的算子，由公共函数将参数传给注册的 custom op，复用同一套计算、返回顺序和原地更新语义。

<details>
<summary>将公共函数委托给 custom op</summary>

```python
def attn_prologue(
    x: torch.Tensor, ..., kv_cache: torch.Tensor, *, norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """执行 MXFP8 prologue，原地更新 kv_cache，并返回 q、qr、descale_qr。"""
    return _attn_prologue(..., norm_eps=norm_eps)
```

</details>

### DSL-C10.5 让 Fake/Meta 的输出与真实调用一致

支持图模式时，为 custom op 注册 Fake/Meta 实现。它只推导元数据。核对输出数量和顺序，再逐项核对 shape、dtype 和 device，原地修改信息通过 custom op 的注册声明表达。

<details>
<summary>由输入推导 q、qr 和 descale_qr 的元信息</summary>

```python
@_attn_prologue.register_fake
def _attn_prologue_fake(x, wqa, wqb, wkv, ...):
    token_count = x.shape[0]
    rank_size = wqa.shape[0]
    head_size = wkv.shape[0]
    head_count = wqb.shape[0] // head_size
    return (
        x.new_empty((token_count, head_count, head_size), dtype=torch.bfloat16),
        x.new_empty((token_count, rank_size), dtype=torch.bfloat16),
        x.new_empty((token_count, rank_size // MX_PAIR_WIDTH, MX_PAIR), dtype=torch.int8),
    )
```

</details>

### DSL-C10.6 【建议】AOT 发布与运行时复用同一编译路径

建议每个算子提供使用 `@cbd.aot.export("<op_name>")` 声明的无参数入口，名称与打包配置一致。导出时建议枚举该算子支持的全部模板，复用运行时的绑定、张量契约和编译缓存函数。缓存及句柄的清理见 5.4。

<details>
<summary>枚举 head 数和 token 范围，导出全部模板</summary>

```python
@cbd.aot.export("attn_prologue")
def export_attn_prologue():
    hidden, rank, head, rope = _AOT_GEOMETRY
    compile_cached.cache_clear()
    try:
        for head_count in SUPPORTED_HEAD_COUNTS:
            for upper in _TOKEN_RANGE_UPPERS:
                invocation = _run(((upper, hidden, rank, head_count, head, rope), True, upper))
                program = compile_cached(invocation, _artifact_contracts(invocation))
                program.close()
    finally:
        compile_cached.cache_clear()
```

</details>

<a id="checklist"></a>

## 11. 代码检视清单

### 接口与源码

- [ ] 框架、寄存器和 AICPU 调用使用约定别名，同一进程只使用一种算子包名。（第 2 节）
- [ ] 公共函数由包根导出，内部函数使用 `_` 前缀，kernel 与 tiling 位于 `impl/`。（第 3 节）
- [ ] 代码在 120 列以内，续行对齐，闭括号位置符合约定。（第 4 节）
- [ ] 公开入口和复杂辅助函数的 docstring 与当前实现一致。（第 6 节）

### 缓存与设备实现

- [ ] 编译缓存使用 `functools.cache` 或有界 `functools.lru_cache`，键由可哈希的静态绑定与张量契约组成。（5.2、5.3）
- [ ] 多槽缓冲由 depth-N `RingBuffer` 负责轮转。（第 7 节）
- [ ] 各数据发布的信号编号、等待流水和跨核配对与读写依赖一致。（第 8 节）
- [ ] 相同 Tensor 视图已复用，无效表达式和过期 TODO 已清理。（9.1、9.2）

### 公共接口与打包配置

- [ ] 公共调用接口和 AOT 入口齐全，Torch 注册、Fake/Meta 和真实调用契约一致。（第 10 节）
- [ ] 导出名称与打包配置一致，`sources` 已包含新增文件和所需包入口。（9.3、9.4）
- [ ] AOT 导出复用了运行时编译路径，批量导出前后已清理缓存并关闭句柄。（5.4、10.6）
