# Quantization DSL 陷阱与错题集

> **层级**：DSL 语言适配层。只列 DSL 特有或 DSL 上更容易踩的坑；语言中立的数学/Nudge 陷阱见 [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md) §7。能力真值见 [capability-mapping.md](capability-mapping.md)。
>
> 依据：[example](example/README.md)（CANNBotDSL 0.8.3，目标设备已验证）；换版本后重新核对。

## 1 正确性类

### 1.1 用 `vmin/vmax` 做截断
- **现象**：NaN 被吞或行为与 Golden 不一致。
- **根因**：`vmin/vmax` 的 NaN/边界语义不保证与冻结规格一致；冻结语义要求 NaN 直通。
- **规避**：`vgt`（上截断）/`vlt`（下截断）+ `vselect` 比较链；NaN 在两次比较中均为 false，自然穿过截断；开头用 `vne(x,x)` 标记，末尾再用原 `xv` 做 `vselect(xv, y, cond_mask=nan_lanes)` 恢复。不需要、也不要求预净化为 0。

### 1.2 把 `quant_zero` 前移进 floor 前
- **现象**：`num_bits=16` 时出现 1 个量化步的偏差。
- **根因**：`(scaled - quant_zero)` 在 fp32 下 ULP 约 0.004，吞掉小数位，取整方向翻转。
- **规避**：先 `vfloor((c-nudged_min)*scale_inv + 0.5)`，再 `vcast int32 → vcast float32 → vsub(quant_zero)`。floor 之后两操作数都是精确整数，fp32 域相减与 int32 域相减逐位等价（example 实测）；不要把减法写进 floor 前。

### 1.3 `vfloor` / `vcast` 舍入口径混淆
- **现象**：与 Golden 在 `.5` 边界不一致。
- **根因**：`vfloor` 是向负无穷取整；Host 的 `nudged_zp` 是 half-away；`vcast` 默认 RN。三者用途不同。
- **规避**：Host `nudged_zp` 用 half-away；Kernel 用 `floor(z+0.5)`；`vcast` 只用于已经是精确整数的 `vfloor` 结果。不要用 `vcast` 的 RN 代替 floor。

### 1.4 未赋值/未更新的掩码
- **现象**：尾段或某些 lane 结果随机、越界读写。
- **根因**：带 `mask` 的 `v*` 接口使用了未初始化的掩码寄存器。
- **规避**：掩码一律由 `create_mask` / `mask_counter` / `update_mask(elem_bits=32)` 产出；整个链共享同一个 `lane_mask`；`vstore` 用该掩码。不要用分支代替尾块掩码。

### 1.5 读 `mem_copy` 补齐区
- **现象**：尾块相邻元素被污染或结果多出垃圾。
- **根因**：`mem_copy` 目的侧按 32B 补齐，`[actual, align32(actual))` 不是有效数据；`base_len` 为 64 倍数保证物理访问不越界。
- **规避**：计算只消费 `[0, actual)`；用同一余数掩码排除补齐 lane；不要把补齐 lane 当有效输入，也不要求初始化槽内剩余位置。

### 1.6 RingBuffer 槽位复用/原地读写
- **现象**：数据错乱或需要额外 `vmem_bar`。
- **根因**：x/y 各 depth 2、共 4 槽；若在同一槽原地读写，VF 内读写重叠需要显式同步。
- **规避**：本设计 x/y 分离、不原地复用；槽位推进只在 `@kernel/@jit`，不在 VF 内选槽。若改原地方案，必须补 `vmem_bar` 并重证生命周期。

### 1.7 空 Tensor 启动 kernel
- **现象**：空 shape 编译/启动异常或访问 0 长度。
- **根因**：`Dim("N", min=0)` 允许 0，但不代表应该启动。
- **规避**：Host `x.numel() == 0` 直接返回 `torch.empty`，不编译、不启动；早退放在校验与 Nudge **之后**（非法属性即使作用于空 Tensor 也要报错）；Kernel 保留 `count==0` 空区间保护作为防御。

## 2 资源/平台类

### 2.1 写死核数 / UB / 对齐粒度
- **现象**：换芯片或换环境后资源错误或性能骤降。
- **根因**：把目标卡的 64 核、253952 B、32B 写成常量。
- **规避**：`get_platform_info(stream).vector_core_num`、`get_mem_size("ub")` 查询；32B 对齐用 `_BLOCK_ALIGN_FP32 = 8`（fp32 元素数）；`base_len` 由查询值推导。

### 2.2 在错误上下文查询 platform
- **现象**：查询值异常或与目标卡不符。
- **根因**：`get_platform_info` / `get_mem_size` 依赖当前 device/stream 上下文。
- **规避**：在 `torch.npu.device(x.device)` 上下文中查询；`stream = torch.npu.current_stream(x.device)`。

### 2.3 UB 预算漏算槽数/预留
- **现象**：`base_len` 偏大，编译或运行时 UB 越界。
- **根因**：x/y 各 depth 2 → 4 槽（16 B/元素）；另有预留（example `_UB_RESERVE_BYTES = 2048`）。
- **规避**：`max_base_len = ((ub - 2048) // 16) // 64 * 64`；`base_len = min(8192, max_base_len)`；`base_len >= 64`；不把 `base_len` 写成裸数字。

### 2.4 多 tile 未验证
- **现象**：小 shape 通过，`n > num_core × base_len` 时数据错乱。
- **根因**：单 tile 只验证核间并行，未验证单核内多 tile 的顺序 CopyIn/Compute/CopyOut 与 RingBuffer 槽轮转。
- **规避**：专门跑 `n=2e6` 等多 tile 用例；不要以单 tile 加精度通过代替流水验证。

## 3 编译/导出/调用类

### 3.1 在 `@jit` 或普通 Python 中启动 Kernel
- **现象**：编译失败或 host/device 执行域错误。
- **根因**：launch 必须在 `@host` 源码体内；`@jit` 只组织设备内部计算。
- **规避**：公开入口 → `@host run` → `kernel[block_dim]` 启动；`@jit` 只被 `@host/@kernel/@jit` 调用。

### 3.2 按 shape 枚举编译变体
- **现象**：编译爆炸、AOT 导出枚举不完整。
- **根因**：没有使用动态 `Dim`，或错误地按 `n` 逐值生成 `TensorSpec`。
- **规避**：`Dim("N", min=0, max=None)` + 一个 `TensorSpec`；`base_len` 是唯一编译期变体键（`n < 8192` 时 `ceil(n/64)*64`，最多 128 个），按 `base_len` 进程级缓存；运行与 `@export` 共用 `build_program`，导出只给 canonical 变体。

### 3.3 程序句柄泄漏/提前释放
- **现象**：重复调用变慢或访问已关闭程序。
- **根因**：显式编译的句柄未在最后使用后关闭；或缓存/export 回调互相释放。
- **规避**：进程级缓存按 `base_len` 复用（`_PROGRAM_CACHE` + 锁）；导出回调用 `with build_program(...)` 只关闭自己取得的句柄，不碰运行期缓存。

### 3.4 用 torch 设备算子补算/初始化
- **现象**：违反生产执行约束；profiling 出现额外设备任务。
- **根因**：为图省事用 `torch.zeros/ones/where` 等处理公开结果。
- **规避**：Host 只用 torch 做元数据、分配、零拷贝视图；真实计算走 DSL Kernel。Golden 与测试数据构造不属于生产路径。

### 3.5 标量参数类型/精度错位
- **现象**：Nudge 常量偏差、`quant_zero` 不精确。
- **根因**：把 Host 的双精度 Python float 直接传入；或把 `quant_zero` 当 int64 传。
- **规避**：Host 用 `numpy.float32` 计算；传参 `float(np.float32(...))`；`quant_zero` 用 fp32 承载整数值；Kernel 内 `vcast int32 → vcast float32` 后减 `quant_zero`。

### 3.6 调试打印/probe 留在生产 Kernel
- **现象**：验收失败或性能异常。
- **根因**：设备侧 print、事件记录、诊断计数。
- **规避**：生产 Kernel 不保留打印/probe；诊断用独立测试或 profiling 流程。
