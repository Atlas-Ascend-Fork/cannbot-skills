# Agent 修改工具的操作手册

先复用原始数据，再尝试参数。普通筛选聚合直接写分析脚本。缺观测能力时，在独立临时目录复制 Skill 和目标源码。保留原始哈希、扩展前的最小失败、明确的精度和事件参考。只改一处机制，保留原验收规则。不要自动将实验补丁写回安装目录。

| 症状 | 查看与修改 | 最少反例 |
|---|---|---|
| 新原语漏识别 | graph.py 的导入解析、OPS、输入输出定义 | 同名普通函数不能识别成 DSL |
| 错误作用域、循环或 Buffer | instrument.py 的调用链和字段，decode.py 同步修改 | 控制流跳过、末尾截断、容量不足、重复占槽 |
| 原子取票或自定义协议 | scoped.py 的显式区域，业务脚本单独约束行上限，dependency.py 两端配对 | 同 Tile 重领、错 Rank、错代、复用槽、缺发布 |
| 采集环境变化 | runtime_capture.py、compute_flow.py | 源码变更、runner 绕过探针、输出不符 |
| 硬件轨道变化 | drilldown.py、correlation.py | 删除端点、并列、错镜像、错误循环上限 |

## 可运行练习：重复领取

从 Skill 根目录开始。示例在单张空闲 950PR、CANN 9.3、CANNBot DSL 0.8.4 上验证。先选择已授权且空闲的设备并将其设为唯一可见卡。设备和 Python 工程环境由调用方提供。

~~~bash
root=$PWD
work=$(mktemp -d)
cp -R "$root/scripts" "$work/scripts"
cp "$root"/assets/claim/{claim_kernel,claimtest}.py "$work/"
cp "$root/assets/claim/claims.py" "$work/scripts/"
cd "$work"
diff -u /dev/null scripts/claims.py > tool.patch || test "$?" = 1
PYTHONPATH="$work/scripts" python3 -B claimtest.py
python3 -B scripts/compute_flow.py validate flow0
~~~

读 claim_kernel.py。队列长度 32、逻辑 Tile 16，按 tile 写回会覆盖。不要套用固定循环模板。临时扩展 claims.py 复用原子操作已经返回的 ticket，探针放在本次领取之后、下一次领取之前。原子游标必须每次清零，ticket 小于 32 才进入，四个 Block 退出时游标为 36。每个票号唯一写一行。不能再次调用原子操作充当探针。

scoped.generate 接收可信本地 recipes，将顶层 kernel 及对应 host 同步增加 int64 张量参数。begin 指赋值左侧或独立调用，finish 指最后一次指定函数或目标缓冲区写入。fields 必须含 $start、$end，slot 必须是可证明有界且没有副作用的标量表达式。bounds_basis 记录证明，工具不能证明任意表达式，无法证明时不执行生成的源码。核查每条分支、退出路径、并发写和编译产物。实际缓冲宽度与行数由调用方检查。

练习输出 recipe.json、两组首轮报告、ab.json 和 tool.patch。每组输入按队列顺序构造 CPU 参考，进行 40 轮随机交错原版和探针配对。检查总数、票号、任务、变长 K 和 CPU 值。模拟错票、删行、重复、越界及过期消息必须被拒绝。用未插桩结果判断候选调度，不因单次耗时或探针组提速而接受。

修改完成后在原 Skill 根目录执行 python3 -B -m unittest discover -s tests。归档工具版本、临时补丁、实际输入、运行收据、精度断言和反例。发布前清理内部路径、业务数据及设备二进制。没有有效观测时交付已知事实和最小补采条件。

## 从示例改到新队列

先固定当前源码摘要，确认计数器的初值、原子操作返回值、退出条件、输入范围、每个 Block 的退出票和槽位上限。示例中的 32、4、16、256 来自该练习。换算子时同步修改主机缓冲形状、生成区域、参考值、解码约束和异常样例。先独立检查队列，再检查对应票号和输出，拒绝两侧同时越界。相同输入与票号不足以证明采自同次运行，须使用独立清空的缓冲和调用身份。最终槽值无法排除被覆盖的重复写入。合成输入须标注 synthetic，不作为实测。

## 验收和撤销

离线可先运行[重复领取练习](public.md)，只修改临时副本内的 claims.py。保留 ticket 相异且 tile 相同的两条记录，再把子行票号换成另一次领取，要求验证失败。使用 `python3 -B -S -m unittest discover -s tests` 检查原契约，新增协议还要单独执行其失败用例。记录补丁、测试命令、采集开销与未覆盖场景。撤销时退出临时环境，切回未修改的工具路径，核对原工程哈希。不要把实验覆盖到全局安装目录。

## 领域扩展边界

通用入口优先接收标准 v1 阶段或 v2 调用。历史 EP8/V4 原始探针布局由 scripts/extensions/megamoe.py 解析，不能套用于其他算子。新协议优先提供完整函数名映射、消息端点和已核实的局部区间。只有原始载荷或布局无法表达时再新增独立解码器，并在转换后复用 dataset.validate。保持 [通信关系](communication.md) 和 [诊断输入](diagnosis.md) 一致。
