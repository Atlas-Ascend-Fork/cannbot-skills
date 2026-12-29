# 生产执行约束

适用于公开入口可达的全部生产分支，包括装饰器、别名、辅助函数、注册与适配层、内存分配、搬运、启动和导出。独立测试和参考计算不属于生产路径。

以下要求在生产路径上均为强制要求。标明“项目规范”的条款约束接口选用或编码方式，其余条款约束执行行为。Host 指主机端，Kernel 指设备内核。

## DSL-E01 主算子融合与 Host 职责

从输入追到 Kernel 实参，分别核对原始轴、数值变化和设备任务。零拷贝只能说明未复制数据。

- **不要在 Host 合并输入 Tensor 的原有轴。** 对照输入形状、视图变换和最终实参。把多个原始轴合成一轴传给 Kernel，即使零拷贝也违规。保留各轴，把线性偏移计算放入 Kernel。保留原轴的零拷贝视图可用。
- **不要在 Host 对 Tensor 做业务预处理。** 追踪数值运算结果是否参与业务计算，包括在 CPU 上提前计算再传入设备的路径。将业务计算放入 Kernel。允许元数据读取、参数校验、启动参数计算、未初始化分配和下发。
- **不要在 Host 预清零输出、为无效行或零负载行创建零值 Tensor，或用零值 Tensor 占位。** 核对分配设备和零值用途。占位用 `torch.empty`，输出可用 `torch.empty` 或 `torch.empty_like`。由 Kernel 在片上生成所需零值并写回。按 E03 复核写入范围。
- **不要通过独立设备算子补算、初始化、复制或转换数据。** 追踪 `torch`、`torch.ops`、`torch_npu`、Tensor 方法和其他设备算子，包括 Kernel 调用的辅助函数。核实 `reshape`、`contiguous`、`to` 是否实际复制或转换。仅导入、读取类型信息或编译期处理不构成设备调用。
- **不要拆分或重复启动主计算。** 每次调用只启动一次融合主 Kernel，另可按需启动一次仅准备元数据的 AICPU 前序算子。检查分派、循环、前处理钩子和图回放。互斥变体、核内协作和多核并行不算重复启动。

**正例**

```python
# Host 只做未初始化分配和启动一次融合 Kernel
out = torch.empty((batch, seq, heads), dtype=torch.bfloat16, device=q.device)
workspace = torch.empty((workers, rows), dtype=torch.uint8, device=q.device)
kernel[blocks](q, k, out, workspace, batch, seq, heads)
```

**反例**

```python
# Host 合并输入轴、业务预处理、预清零并调用独立设备算子
q_flat = q.reshape(q.shape[0], q.shape[1] * q.shape[2])
x = x * scale
out = torch.zeros_like(out)
out = torch.ops.aten.add(out, bias)
# 同一次调用拆分启动主计算
kernel_part1(q_flat, x, workspace)
kernel_part2(workspace, out)
```

## DSL-E02 测试诊断与正式路径

- **不要把验收探针带入生产算子。** 检查探针目录、事件、跟踪、计数、输入克隆和同步回读。即使开关关闭，也要追踪分配、复制和回读是否仍发生。保留计算所需的工作空间和同步。
- **不要为证明元数据已消费而额外启动检查内核。** 沿公开入口追踪元数据的传递和主计算中的读取位置。

**正例**

```python
# 跟踪记录放在独立诊断模块，正式启动路径不导入、不调用
def trace_call(record):
    """记录一次 host 调用，不启动 kernel。"""
    _CALL_LOG.append(record)
```

**反例**

```python
# 正式入口和 Kernel 中保留诊断开关
PROBE = os.environ.get("OP_PROBE", "")
...
if cbd.const_expr(PROBE != "no_compute"):
    ...  # 跳过部分主计算
# 为确认元数据已消费额外启动检查 kernel
check_kernel[1](metadata)
```

## DSL-E03 输入契约与输出覆盖

- **不要在进入 DSL 接口后自行生成或补造业务输入。** 对照原始算子接口，按布局和调用条件核实必选输入与可选输入。缺少必选输入时按契约报错，不得构造替代数据。可选输入保留约定的缺省语义。按契约实现缺省值、推导内部参数和分配工作空间不算补造。
- **不要给合法输入返回占位结果。** 对照规格遍历支持的布局、数据类型、属性和可选输入组合，核实输入参与计算且结果实际写回。直接返回零值须能证明该条件下数学结果应为零。拒绝规格要求支持的组合也属于输入覆盖不全。
- **不要让必须清零的输出区域漏写。** 对照行有效性、提前返回、尾块掩码和最终写入范围。只把零初始化改成空分配，仍跳过应清零的行，会留下未初始化数据。占位存储也须确认未在写入前被读取。

**正例**

```python
def validate_layout(layout_q, layout_k, cu_seqlens_q, block_table, seqused_k):
    if layout_q == "TND" and cu_seqlens_q is None:
        raise ValueError("When layout_q is TND, cu_seqlens_q must be provided.")
    if layout_k == "PA_BBND":
        if block_table is None:
            raise ValueError("block_table must be provided for PA_BBND")
        if seqused_k is None:
            raise ValueError("seqused_k must be provided for PA_BBND")
```

**反例**

```python
if cu_seqlens_q is None:
    cu_seqlens_q = torch.full((batch + 1,), max_seqlen_q, dtype=torch.int32, device=q.device)
if layout_k not in ("TND", "PA_BBND"):
    return torch.zeros_like(final_indices)
final_indices = torch.empty((t, heads, topk), dtype=torch.int32, device=q.device)
# Kernel 仅遍历有效行，无效行保持未初始化数据
```

## DSL-E04 编译缓存、运行与导出

- **不要用 `@aot_compile_cache` 或 `@aot.compile_cache` 缓存编译函数（项目规范）。** 沿导入和别名确认装饰器来源。无容量上限时使用 `from functools import cache` 和 `@cache`，确需限制容量时可用 `functools.lru_cache(maxsize=N)`。同名自定义装饰器须先核实实现。
- **不要将频繁变化的 Tensor 维度值直接加入编译键（项目规范）。** 对照输入规格和实际调用，检查本可复用同一程序的尺寸是否按原值逐一特化。优先使用动态维度和运行时参数。静态布局、分块或资源容量确需不同产物时可分别特化，也可按容量分桶，在桶内复用。仅凭轴名或当前实现写成静态维度不能判定特化是否必要。
- **不要让编译缓存函数的入参与实际编译依赖不一致（项目规范）。** 核实 `@cache`、`@compile_cache` 等装饰器如何生成缓存键。`functools.cache` 按调用参数复用结果。对照实参、闭包和对象属性，检查键是否遗漏影响程序选择的类型、布局或编译配置，或因无关参数拆分缓存。保留必要的设备、进程和环境隔离。缓存未命中不能证明后端重新编译或耗时增加。
- **不要复用与当前调用不匹配或已关闭的程序。** 核实缓存命中后实际使用的程序。遗漏依赖导致实际下发错误配置时，违反执行约束。使用标准库缓存时，导出前清理缓存以免跳过编译，导出中关闭的程序也须从缓存移除。
- **不要在支持 SuperKernel 的算子入图交付件中遗漏使能配置。** 对要求支持该模式的路径，追到实际 `@host` 入口，核实编译或调用前的有效配置。使用 `setOpConfig` 时检查后续设置是否覆盖使能项。核对缓存选取的程序与请求模式，交付预编译产物时还须核对导出配置。仅在测试中开启不算交付。
- **不要在 Native 导出路径中遗漏主计算或声明支持的变体。** 对照运行入口、编译工厂、导出回调和打包配置，核实各路径选择的主计算、模板与绑定参数。仅注册导出装饰器或导出子程序不能证明覆盖完整。

**正例**

```python
from functools import cache

@cache
def compile_cached(invocation, contracts):
    """按分块规格值和张量契约复用编译产物。"""
    launch = invocation.make_launch()
    return cbd.compile(launch, *_tensor_specs(invocation.plan, contracts))


@cbd.aot.export("attn_prologue")
def export_attn_prologue():
    compile_cached.cache_clear()
    try:
        for head_count in SUPPORTED_HEAD_COUNTS:
            for upper in TOKEN_RANGE_UPPERS:
                invocation = _run(((upper, hidden, rank, head_count, head, rope), True, upper))
                program = compile_cached(invocation, _artifact_contracts(invocation))
                program.close()
    finally:
        compile_cached.cache_clear()
```

```python
# 按容量分桶，真实 token 数保持动态维度
tokens = cbd.Dim("T", min=capacity - 15, max=capacity)
```

**反例**

```python
@cbd.aot.compile_cache
def compile_export_variant(config):
    return compile_kernel(config)

@cache
def compile_cached(plan, tokens, request_id):
    # 将实际 token 数与无关请求编号放入编译键
    return cbd.compile(plan.make_launch(tokens), ...)
```

## DSL-E05 设备打印与 Host 拦截日志

- **不要在 Kernel 运行时打印。** 覆盖别名及设备辅助函数。确认生成设备打印操作即违规，默认关闭的设备打印分支也须移除。构建或编译期的 Python 输出须确认未生成设备操作。
- **不要用 `print` 或其他日志库输出 Host 拦截信息（项目规范）。** 只检查参数校验失败或拒绝输入时实际输出的拦截信息。改用 `cannbotdsl.log` 的标准接口，保留原有报错和退出行为。没有输出的分支无需补打日志。
- **判定边界**　Host 普通输出允许，独立测试日志不适用拦截要求。核实格式化设备 Tensor 是否引起回读或同步。

**正例**

```python
import cannbotdsl as cbd

def reject_input(name, message):
    cbd.log.error_for_invalid_argument_with_reason(
        "attn_prologue", name, message, tag="attn_prologue")
    raise ValueError(message)
```

**反例**

```python
if q is None:
    print("q must not be None")
    raise TypeError("q must not be None")

@cbd.jit
def kernel_body(x):
    print("x =", x)
```

## DSL-E06 设备核数与分核

- **不要写死启动核数。** 从每处 Kernel 启动表达式中的核数反查赋值、对象属性、构造参数、默认值和别名。Host 通过 `get_platform_info` 查询当前设备与流对应的 `cube_core_num` 或 `vector_core_num`，也可读取 `torch.npu.get_device_properties` 的同名字段。
- **不要以固定值替代运行时查询。** 字面量、仅来自固定默认值的参数或查询失败后静默回退并提交均违规。容量上限只能结合查询结果或用于入口校验。环境变量覆盖须有查询兜底。无设备环境可保留受保护的兜底值，生产查询失败须报错。按工作份数启动时，须结合设备容量判断是否超限。
- **不要在 Kernel 另设一套分核数量。** 从 `get_block_idx()` 派生的索引回查步长、上界、取模底数和分派表。表示实际核数的值须来自 `get_block_num()`，不能写死或另传 Host 核数。子块结合 `get_subblock_dim()` 和 `get_subblock_id()` 判断。索引起点和单块守卫中的 0、1 不算核数固化。

**正例**

```python
stream = torch.npu.current_stream(q.device)
worker_count = int(cbd.get_platform_info(stream=stream).cube_core_num)
if worker_count <= 0:
    raise RuntimeError("No Cube cores available for the current NPU stream")

@cbd.jit
def kernel_body(...):
    worker = cbd.dtypes.int64(cbd.get_block_idx())
    worker_count = cbd.dtypes.int64(cbd.get_block_num())
```

**反例**

```python
try:
    cores = int(cbd.get_platform_info(stream=stream).cube_core_num) or 32
except (OSError, RuntimeError, TypeError, ValueError):
    cores = 32

kernel[32](...)

@cbd.jit
def kernel_body(...):
    stride = 8          # 写死分核数量，未使用 get_block_num()
```

## DSL-E07 同步接口与执行依赖

- **不要使用目标版本已废弃的核间同步或核内流水屏障接口（项目规范）。** 先核实版本、别名和调用所在的核。接口已废弃本身不能证明存在同步故障。
- **核间通知与等待**　迁移 `vec_sync_block_arrive`、`vec_sync_block_wait` 等已废弃调用时，按参与核和通知方向选择 `BlockSync` 场景。发送端调用 `arrive`，接收端调用 `wait`。两端使用相同场景和 `flag_id`，分别保留所需的流水参数，核对各分支的通知与等待次数。
- **核内流水屏障**　向量核的 `vec_sync_pipe` 和 `vec_sync_all` 迁移到 `vec_pipe_barrier`，矩阵核的 `cube_sync_pipe` 和 `cube_sync_all` 迁移到 `cube_pipe_barrier`。保留指定流水，全流水等待用 `PIPE.ALL`。核内屏障不能替代核间通知。
- **不要在写入完成前读取或在消费结束前覆盖。** 引用同一缓冲区的写入、读取和复用位置，核实读写依赖。多槽缓冲按实际选中的槽位追踪。仅声明 `RingBuffer` 或选定槽位无法证明数据已就绪或允许覆盖。涉及自动同步时，按目标版本的接口契约核对实际调用。若检视范围内已有生成的源码，必要时核对其中的同步指令。

**正例**

```python
vec_done = cbd.BlockSync("block_vec_to_cube", flag_id=14)
vec_done.arrive(cbd.PIPE.MTE3)
vec_done.wait(cbd.PIPE.FIXPIPE)

scores_ready = cbd.BlockSync("block_vec_to_vec", flag_id=10)
scores_ready.arrive(cbd.PIPE.MTE3)
scores_ready.wait(cbd.PIPE.MTE2)

cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.MTE2, event_id=0)
cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.MTE2, event_id=0)
```

**反例**

```python
cbd.vec_sync_block_arrive(cbd.PIPE.MTE3, 10, mode=1)
cbd.vec_sync_block_wait(cbd.PIPE.MTE2, 10, mode=1)

slot = ring.next_write()
mem_copy(slot, src)     # MTE2 异步写入
compute(slot)           # 缺少等待或屏障即读取同一槽位
```

## DSL-E08 Tensor 生命周期

- **不要在生产算子的 Host 路径调用 Tensor 的 `record_stream` 方法（项目规范）。** 从公开入口追到实际调用，核实接收对象、分配流和使用流。排除同名方法与独立测试。仅凭调用不能判定显存泄漏。
- **不要在异步使用完成前释放或复用存储。** 修改前核实谁持有输入、输出和临时存储，追到最后一次使用及完成位置。跨流时检查等待关系和持有期限，未确认安全前不建议直接删除保护。若声称发生显存滞留或泄漏，须给出对应的分配、使用和回收证据。

**正例**

```python
# 持有工作区引用，直到 Kernel 在同一 stream 上完成使用
out = torch.empty((t, heads), dtype=torch.bfloat16, device=q.device)
workspace = torch.empty((rows, rank), dtype=torch.float32, device=q.device)
kernel[blocks](q, workspace, out)
# 跨流使用时等待目标流完成后再释放或复用
```

**反例**

```python
if output_idx_offset is not None:
    output_idx_offset.record_stream(stream)

launch(workspace)
del workspace                      # Kernel 仍在当前 stream 上读取
workspace = torch.empty(...)       # 立即复用同一分配
```
