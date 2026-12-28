# CANNBotDSL 算子通用设计方法

当某个范式没有 DSL 专用适配层时，依据调用方提供的规格、目标设备事实和 DSL API 资料完成设计。本文只给方法，不规定产物文件名或工作流路径。

1. **语义与接口**：写清数学公式、公开 Python 参数、shape/dtype/layout 推导、空输入与错误行为。设备值计算和输出归属必须可追溯到规格。
2. **执行路径**：区分静态配置、编译期特化与运行时参数。只为算法或数据通路有实质差异的情况拆分路径，并说明判定顺序、互斥性和支持域覆盖。
3. **Host 与 Launch**：说明元数据检查、输出和 workspace 分配、零拷贝视图、任务划分、资源预算和 Launch 顺序。资源数值从目标平台证据取得。
4. **DSL Kernel**：从公式推导阶段、任务坐标、搬运、计算、写回、RingBuffer/Buffer 生命周期和同步。按实际路径选择 Cube、Vector 或单一路径；不套样例配置。
5. **验证**：用独立 Golden 覆盖支持的 dtype、shape、layout、分支、尾块、特殊值和错误路径。记录所用 API 的来源与尚待验证的设备行为。

设计中的分支 ID 只用于文档引用。Host 与 Kernel 的参数契约由实际 Python/DSL 调用确定，不需要 AscendC 的 TilingKey、TilingData、OpDef 或 C++ Kernel 结构；替代物依次为：**TilingKey →** host 侧路径分派 + 每路径独立编译实例（或 `cb.const_expr` 编译期分支）；**TilingData →** params Tensor（GM int64 数组，手工 ABI）承载运行期标量 + `cb.Constexpr` 承载编译期配置；**OpDef / C++ Kernel →** `@host` / `@kernel` Python 函数（SIMT 数据面为 `with cb.vf(mode="simt")`）。工作流要求产出以上述 AscendC 产物命名的设计文档时，文件名与章节骨架从工作流，内容载体按上述替代关系填写；目标范式已有 DSL 适配层的，以其 `adapters/dsl/index.md` 的「工作流产物名映射」小节为准（例：[sliding_window/adapters/dsl/index.md](sliding_window/adapters/dsl/index.md) §7）。

## DSL 0.8.5

适配层中的 0.8.0 样例保留当时的实现。面向 0.8.5 生成代码时，以下两项以目标版本为准。

- 标量 `cb.simt.atomic_add(ptr, value)` 的 GM 和 UB 指针均可使用 `int32`、`uint32`、`float32`、`float16` 和 `bfloat16`，`int64` 和 `uint64` 仅限 GM。半精度点加只使用写入效果，不依赖返回的旧值。需要更高累积精度时可升到 FP32 再转换。批量 `mem_copy` 原子写回另查其类型约束。前端校验见 `python/cannbotdsl/ops/simt.py` 的 `_ATOMIC_DTYPES` 和 `_atomic_api`，具体设备支持另行核对。
- `global_sync_all()` 已弃用。按生产者、消费者与范围选 `BlockSync`，在生产流水完成处 `arrive`，在消费流水首次依赖前 `wait`。纯 Vector 全核交接可用 `all_vec_to_vec`，所有参与者须能同时驻留，空任务核也要参与。MIX 分方向建立依赖，单向通知不等于全局屏障。核内排序用 `vec_pipe_barrier` 或 `cube_pipe_barrier`。场景和参数见开发仓 `docs/design/group_sync.md`。
