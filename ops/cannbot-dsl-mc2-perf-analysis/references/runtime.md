# 运行与取证

## 可选模板的适用范围

目标源文件定义一个 DSL kernel 及其 host。常规 Python 函数先构造该类，再以位置参数直接调用它的 host。外层任务循环使用 range(get_block_idx(), 上限, get_block_num()) 或等价的直接变量绑定。上限为整数字面量或 self 的整数属性。MIX 模式可含一个使用 get_subblock_id 的 AIV 循环，按双子核拓扑分槽。确认硬件拓扑后再用。独立 AIV、动态工作队列、多次启动共享缓冲、跨模块别名或未知拓扑，走显式区域脚本。工具不会自动推断所有 DSL 语义。

| 问题 | 最低成本方法 |
|---|---|
| 哪些函数包含计算或搬运 | inspect 默认只解析 AST，无需设备。查看 graph.json 的 nodes、calls 和候选 edges |
| 哪个 Block 领取哪些 Tile | 由 Agent 选择任务领取和写回边界。检查循环上下界、单写者、无重入，提供 --capacity 实际上限 |
| 归约是否出现长尾 | 多处 matmul 时按 graph.json 中的 ID 明确选点，每次选择一个站点，至多两层 K 循环。内层分片超过上限会置溢出并拒绝该调用 |
| 运行时领取、特殊通信 | 先写最小测试，再按 extension.md 使用 scoped.generate。给定协议、字段、槽位和验证规则 |
| 追究特定指令 | 先核对同一采集的二进制和下发顺序，再使用下述关联方式 |

inspect 不执行源码。脚本调用运行在独立 evidence 目录。复杂包的绝对导入、解释器缓存及外部 launcher 可能绕过临时模块。优先单文件导入或在隔离副本提供显式 Host 对接，检查 trace 文件与计划，切勿就地替换用户源码。输入需单独提供正确性标准。针对自定义 AOT，直接调用 instrument.transform，按 plan.shape 分配 int64、初始化为 -1，新增到 TensorSpec 与 Host 实参末尾。调用前确认实际 Tile 不超过 capacity，子核号在 0、1 以内。一次调用一个缓冲，结束后同步、核对参考并调用 decode.decode。多进程仅按记录独立导出，不把独立 UUID 自动当同一轮通信。

## 复用已有工具

先决定观测位置和实例键。自定义算子可复用 scoped.locate 定位语句，按实际 Host 和 ABI 添加缓冲区，或按 extension.md 在临时副本中修改生成逻辑。用 dataset.new、instance、link 和 save 构建报告。不要把任意手写探针交给固定布局的解码器。

只有当 Agent 已核实上述简单循环模板恰好符合方案时，才考虑将 scripts/compute_flow.py 的 prepare 函数作为代码生成参考。参数为源码路径、空输出路径、观测粒度、容量、深度和可选节点 ID。人工或 Agent 核查计划副本和补丁后，可用 collect --plan PLAN --out SESSION -- python3 run.py 运行已经选择的模板，随后 verify-session SESSION。collect 会重建临时模板核查计划一致性，只适用于这类计划。可信 runner 必须调用计划副本并核实实际输出。inspect 不接受插桩选项。

### 复查块间步进的 Tile 计划

以下命令从 Skill 根目录执行。将 operator_impl.py、run.py 换成已审查的源文件和入口。示例容量 128 仅适用于已证明 Tile 编号在 0 到 127 之间的调用。先静态检查，再由 Agent 决定是否执行第二条命令。它只在新目录生成副本，不运行算子。

~~~sh
python3 scripts/compute_flow.py inspect --source operator_impl.py --out static
PYTHONPATH=scripts python3 -c 'from pathlib import Path; from compute_flow import prepare; prepare(Path("operator_impl.py"), Path("plan"), "tile", 128, 1)'
~~~

检查 plan/plan.json 和 plan/instrumentation.patch 中的站点与写入范围。先用同一输入运行未插桩基线。入口须导入目标模块、等待设备同步、按算子精度要求比对 CPU 参考，失败时以非零状态退出。确认授权、基线正确且入口会加载计划副本后再采集。

~~~sh
python3 scripts/compute_flow.py collect --plan plan --out session -- python3 run.py
python3 scripts/compute_flow.py verify-session session
~~~

按 session/index.json 区分调用，逐次核对原始槽位与实例表的 tile、block、core 和起止时钟。复算验证解码一致性，CPU 精度仍须单独保留入口的对照结果。

## 设备开销

固定输入、路由、版本、Block 数和测量边界。先验证未插桩和带探针结果，再预热、交错随机顺序配对，独立记录编译、设备事件时间、同步、导出。记录中位数、配对差、分配变化和异常轮次。动态调度本身会变化，应比较两组各自重复波动。预算由工作流给定。超预算收窄观测或只作定性分析。没有基准时报告未测。

## 指令关联

只在已知单个有序硬件队列、采样轨道到 Block 的对应为单射、同一设备镜像及有可靠动态路径模板时使用。将已核验报告的 meta.image 设为采集设备对象 SHA256，meta.mode 设为 same_capture 或 replay，随证据一起由 dataset.save 写出。不可事后猜测身份。配置要求 capture、call、rank、launch、image、mode、trace_hash、pipe、time_unit、ticks_per_ts、basis 和 paths。paths 为每个 Block 的动态顺序列表，每一项是 [十进制 PC 偏移, 实例 ID]，包括取放缓冲等中间指令。通过编译行表、反汇编、控制流与实际分支建立，保留生成依据。时间换算来自本次 profiler，不套用其他架构的常量。

~~~sh
python3 scripts/compute_flow.py correlate raw --profile profiler_directory --config paths.json --out linked
python3 scripts/compute_flow.py view linked --out linked.html
~~~

目录应只含一组 trace.json、pc_start_addr.txt 与 aicore_binary.o。没有 PC 的 Pipe 轨道只能另作汇总。算法从两端计算可行位置，保守处理同周期并列，允许漏采。唯一归属依赖给定模板。只有两端唯一落在同一指令才保留 duration。超过并列搜索预算、中途换镜像、缺时钟依据或没有可行排列时停止。不将独立重放标为同次实测。

可用 --asc 与 --source 同时提供同一构建的 kernel.asc 和探针 DSL 源文件，并在配置记录 asc_sha256、source_sha256。compiler_map.py 核验生成体与内嵌函数文本，使用事件的 ASC 行号定位已验证的 DSL 行。源码映射与动态归属分开判断。若 trace 没有 PC，可独立调用 drilldown.pipe_summary(profile, image, trace_hash, time_unit, capture) 按轨道合并已观测时间区间。独立运行保留自己的 capture，不将不同运行的时间戳放在同一轴上。

## 从静态图选择节点

先生成 static，再从 Skill 根目录执行。loops 和 guards 描述当前函数，核对 calls 和调用者源码才能恢复外层调度。选择一个实际分支，记录站点 ID。depth 是每个 Tile 在该站点所有 K 段的总次数上限。例如三段各 4、4、1 次，至少需要 9。未观察到该站点时先查分支及覆盖，不能判为零耗时。plan.json 的 source_line 指原站点，唯一可定位的 probe_line 指生成副本中的起始时钟。AST 重排可能改变注释和格式。移动环境或更改工具后重新生成计划。

~~~sh
python3 - <<'PY'
import json
g = json.load(open("static/graph.json", encoding="utf8"))
for node in g["nodes"]:
    if node["op"] == "matmul":
        print(node["id"], node["line"], node["guards"], node["loops"])
        for call in g["calls"]:
            if call["callee"].split(".")[-1] == node["function"].split(".")[-1]:
                print(call)
PY
~~~

## 查询指令样本

把 CALL_DIR 换成单次报告目录。只统计已采样的记录。unique 也依赖队列模型，不能用最长样本代替完整 Tile 时长。核对报告与事件的 mode、镜像、计时单位、缺失轨道及参考精度。无采样时改看设备标记。

~~~sh
PYTHONPATH=scripts python3 - CALL_DIR <<'PY'
from collections import Counter
from dataset import load
import sys
r = load(sys.argv[1])
print(r["meta"].get("mode"), r["meta"].get("coverage"))
print(Counter((x["op"], x["status"]) for x in r["correlations"]))
PY
~~~
