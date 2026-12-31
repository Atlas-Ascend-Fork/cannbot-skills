# 语义图与绑定契约

在分析目录维护三个文件。用 UTF-8 和标准 JSON，摘要为原文件字节的 SHA-256 十六进制。文件都由 Agent 在独立目录编写，下面的合成例可作起点。修改内容后重新审查对应关系，不自动刷新旧摘要。

| 文件 | 必需内容 |
|---|---|
| domain.md | 公开依据、版本、算法不变量、实现假设和反证条件 |
| semantic_graph.json | domain_sha256、nodes、edges |
| bindings.json | files、sites，可选 helpers |

nodes 每项含唯一字符串 id、非空 meaning 和可选 parent。父子表达组成关系，禁止成环。建议另写 inputs、outputs、partition、strategy、evidence 说明分片、协议、版本和依据。edges 每项含 from、to 与 kind，使用 data、sync、resource 或 reuse。跨迭代边注明代次与循环距离，不把资源顺序等同于等待。附加说明由 Agent 复核，工具不证明文字解释或算法正确性。

files 将同目录 Python 文件名映射到摘要，包含调用者和被调用者。helpers 显式列出需扫描的未装饰方法，例如 {"layer.py":["Worker.project"]}。默认只分析 DSL 装饰函数。sites 每项如下。

| 字段 | 含义 |
|---|---|
| semantic、role | 算法节点 ID 与该操作的数据职责 |
| file、line、column | 文件名、从 1 开始的行号，同行多个调用时指定从 0 开始的 AST 字节列 |
| path | 非空调用链，使用模块名加函数或类方法名，最后一项为操作所属函数 |
| stage | 动态匹配时必填，使用对应业务报告中的准确阶段名 |
| region | 可选的手工区域标识。此时位置指最后一次函数调用，path 至少两项，运行图中区域的 id 和 op 都须为该标识 |

工具只验证同目录直接调用、显式导入别名及简单 self 方法的语法候选。动态绑定、闭包、重定义、运行分支及指针别名须另外核实。调用路径存在不代表当次执行经过它。跨文件静态图可包含多个来源，当前动态绑定要求命中操作的源摘要与实例图的单个 sha256 一致。不同模块的独立报告不得拼接成同次调用。

## 离线复现

在 Skill 根目录执行，使用未占用目录。合成例中两个投影调用同一乘法，只观测了第一个。例子不需要 CANN 或网络。

~~~sh
work=$(mktemp -d)
PYTHONPATH=scripts python3 -B -S assets/semantic_example.py "$work/demo"
python3 -B -S scripts/semantic.py "$work/demo" --root "$work/demo" --out "$work/static.json"
python3 -B -S scripts/semantic.py "$work/demo" --root "$work/demo" --stages "$work/demo/stages.json" --instances "$work/demo/instances" --out "$work/result.json"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["candidates"] == {"i0":["up"]}; print(d["placements"])' "$work/result.json"
~~~

输出中 unbound 列出没有直接源码绑定的节点，父节点也可能在其中。静态通过不代表有运行证据。动态 candidates 按实例列出候选节点，unmatched 是未关联实例数。placements 按语义节点和 [Rank, Block, 引擎, 物理核] 索引候选实例。歧义实例会在多个候选下出现，不可累计为多次执行。

bindings.json 可选 stages 数组，每项给出 semantic、stage 和 source（相对于工程根的文件路径加冒号和行号）。只将阶段名、位置和 manifest.sources 摘要一致的业务标记列入 stages，未匹配数见 unmatched_stages。业务标记不自动升级为内部操作的精确计时。synthetic 为 true 时只能作演示，未声明时来源未知。两份报告的标志必须一致。

通信扇出与多来源汇合按[通信关系](communication.md)逐端点核验。语义层的逻辑发布与每个物理传输实例分开记录。
