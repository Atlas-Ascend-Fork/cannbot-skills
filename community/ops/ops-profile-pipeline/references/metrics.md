# 指标与工具口径

## 三类证据

|来源|适合判断|不能单独证明|
|---|---|---|
|原始验收/同卡真机计时|正确性、完整调用延迟、相对收益和噪声|收益的唯一机制|
|msprof PMU/Memory/探针|组件计数、搬运量、等待/执行线索|任意一个 `*_ratio` 就是有效硬件效率|
|TileLang/CANN 流水 trace|指令/任务顺序、显式等待、区间重叠|多核精确耗时、独占 stall 或全体调度正确性|

CANN trace 数值 ts/dur 按 Chrome 格式使用微秒；`displayTimeUnit: ns` 只是显示设置，不应再乘一次1000。本 fork 的 TileLang trace 元数据使用 `timestamp_unit: simulator_cycle`，分析器报告 cycle，不未经校准换成微秒。若其他版本没有单位元数据，显式声明单位，不猜。

## 采集示例

```bash
# 仅展示命令；加 --run 才采集。设备映射只在这个子进程生效，应用使用逻辑卡0。
python skills/ops-profile-pipeline/scripts/capture.py msprof \
  --output tasks/op/runs/r01 --device 6 --source kernel.py --source build/libop.so \
  --metric PipeUtilization -- python run_one_case.py --device 0

# 要先用自己的工程正确构建 sim 目标，且核对加载的是 camodel runtime。
python skills/ops-profile-pipeline/scripts/capture.py cann-sim \
  --output tasks/op/runs/r01-sim --source kernel.cpp \
  --sim-lib-dir /actual/cann/tools/simulator/dav_2201/lib -- ./build_sim/run_one

# 单 case，同一 stream：三次预热已包含在CSV时丢弃前三行；外部预热则传 --warmup 0。
python skills/ops-profile-pipeline/scripts/read_msprof.py op_summary.csv \
  --kernel prepare_fp16 --kernel main_kernel --kernel finalize_fp16 --warmup 3 --samples 5
```

metric/命令是否支持取决于实际工具版本，先查 `msprof --help` / `msopprof simulator --help`。capture 不生成 sim 构建工程，不保证任意 native executable 都能在模拟环境运行；缺 native CPU sim 环境时保留限制，不改用真机命令假称仿真。

真机 msprof 保留全卡采集。CANN 仿真由 capture 加入 `--core-id=0`，只解析指定逻辑核的仿真数据；这不是执行核数开关，不能据此声称全核仿真已被关闭。语义见[官方 simulator 指南](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_simulator_user_guide.md)。使用前确认该版本的逻辑核编号与 Cube/Vector 输出目录对应关系，保留 core 0 核组的完整流水。

TileLang 运行入口需在 bridge 展开/执行前真正选择 core 0 核组，并记录所用 API/实现与最终核心集合；capture 不伪造通用 `sim_config` 键，也不自动改 kernel。不能用分析器 `--core 0` 或仅写 `trace_path` 代替执行范围限制。若当前版本无安全单核选择能力，报告缺口后再决定，不默认全核跑。诊断必须保留原任务划分、核编号、任务步长及完整 C/V 协议；改成单核 launch 而改变任务分配的结果不能冒充原流水。存在跨物理核依赖时，截取一个核可能不成立，应明确阻塞原因。

本 fork 审阅版本的 TileLang 接口为：`tilelang.compile(..., simulator=True, sim_config={"trace_path": path, ...})` 返回 adapter。静态 `.schedule()` 只生成静态调度；涉及动态标量/分支时，应使用实际输入调用 adapter，完成执行后读取 trace/report。具体参数和 CPU 输入由当前 API 签名/任务入口决定；不能编一个通用 invocation 假称所有版本通用。普通正确性与 `sync_only=True` 是两种结论。记录 `timing_limitations`、calibration 和未知 helper，按真机数据决定模型是否够用。

## Scalar：两种完全不同的优化

`scalar_time/op_time` 高可能来自实际标量计算，也可能包含等待、队列背压或发射窗口。先查计数器定义，再结合 wait 指令、PC、stall 和源码区分；不能仅凭高占比认定是 mask 或地址计算。

- 等待占主导：找 producer、consumer、buffer 复用、过强同步和指令供给。wait 区间可能与 Cube/Vector 并行，不能全部扣成“scalar 浪费”。
- 实际计算占主导：优先查 mask 生成/处理、逐元素标量处理、细粒度循环、反复设置指令参数等是否造成大量 scalar 操作。确认后考虑向量化、批量处理或消除重复工作；地址计算与索引简化根据具体证据处理。
- 只有 scalar 高占比而没有分解：结论是 unknown，不是 scalar compute-bound。指令 queue nonempty 时间也不是纯 ALU 时间。

分析器 `all.json` 渲染选中核的全部 X 指令区间，`compute.json` 只隐藏 scalar/control/sync；源 metadata/counter/flow 原样保存在 `source_auxiliary_events` 作为溯源，不重建箭头或推导依赖。原始文件和 hash 必须保留。双 Vector 先合并区间，不能把两个 lane 的占用时长相加后称100%以上利用率。隐藏指令不应压缩时间。

## 组件 Roofline

来自《Squeezing Operator Performance Potential for the Ascend Architecture》§4（PDF p7–8）：同一实际资源上的工作串行处理，混合精度/搬运不能各自假定独占整个总时间。对组件 c：

```
T_ideal,c = sum_i(work_c,i / peak_c,i)
U_c = T_ideal,c / T_total
R_c = T_active,c / T_total
E_c = T_ideal,c / T_active,c     # 只有 active 真正表示相应服务时间时才作效率解释
U_c = E_c * R_c
T_lower >= max_c(T_ideal,c)     # 还应加入真实依赖链、共享带宽、launch 等约束
```

work 用 FLOP、byte 或 instruction，peak 用对应单位/s，时间统一秒；脚本输出微秒。MMA 的 FLOP 数按2MNK；记录实际执行量（含 padding、重算）与有用算法 FLOP，不把低精度峰值用于 FP32，不把 per-core 峰值和全卡工作量混用。对实现中串行的不同 kernel，先分别建模再相加；不能拿整条调用链的全部组件做一次 max，掩盖 kernel 边界。

`roofline.py` 输入形如：

```json
{
  "platform": "A2", "scope": "single-core-group", "total_us": 100,
  "measurement_source": "replace-with-real-timing-artifact-and-hash",
  "components": [{
    "name": "AIC0_M", "serialization_source": "verified resource grouping",
    "active_us": 50, "active_semantics": "queue_nonempty",
    "terms": [{"kind": "fp16_mma", "work": 1000000, "unit": "FLOP",
      "peak_per_second": 100000000000, "scope": "single-core-group", "platform": "A2",
      "peak_source": "SYNTHETIC EXAMPLE ONLY; replace with actual calibration"}]
  }]
}
```

上述数字仅演示格式，不是 A2 参数。`service` 表示已核实的服务时间；`queue_nonempty` / `instruction_residency` 不自动输出服务效率。U>1 或理想时间超过已知服务时间时，先核对峰值、计数和作用域，不能裁剪为100%来掩盖不一致。

论文提供方法，不提供本任务 A2/A3 的直接参数或通用 bound 阈值；其旧架构路径/硬件数据不得直接照搬。脚本只计算声明资源上的乐观下界，永不自动认证极限。饱和的可能是冗余工作；到顶还需算法必要量、目标芯片实测峰值、真实关键路径、架构探索和噪声确认。
