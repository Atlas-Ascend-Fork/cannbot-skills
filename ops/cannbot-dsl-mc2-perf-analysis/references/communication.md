# 通信关系与扩展

每个通信实例应能追溯到一次调用、一份分片和一个事件代次。相同 Tile 编号不代表相同数据。先确认参与者集合，再逐条匹配来源、目的、分片、协议、payload 及 generation。缺边时保留缺口。不要根据时间相邻补边。

| 算子 | 映射办法 | 最小反例 |
| --- | --- | --- |
| MegaMoE | 用 extensions.megamoe.match_routes 对照独立路由、发送和接收记录，核对 token、slot、expert、目标行及重复领取 ticket | 目标行冲突、路由重复、专家为空 |
| AllToAllQuantMatmul | 按 epoch、源与目的 Rank 匹配输入及量化因子，核对通知和屏障覆盖 | 只有 doorbell、缺 Scale、无输出核只发射等待 |
| AllGatherMatmul | 同一逻辑分片可有多个目的，每个接收端各一条消息。本地消费使用同卡依赖。转发按实际跳数拆开 | 目的遗漏、相同消息重复、Ring 中间跳未观测 |
| MatmulReduceScatter | 多个来源指向同一归约节点，分段归约按实际顺序拆成多次汇合。保留每个结果分片的目标 Rank | 贡献不齐、重复贡献、两条并列制约路径 |

v2 每条 communication 边保留完整 message。端点的 publish 或 observe 只有一条时保留原对象，多条时使用列表。一个物理接收不能代替另一目的或代次。已有的 reduction 边专用于同一 Tile 的 K 累加，集合归约应以通信贡献和本地归约活动表达。汇合测试验证依赖结构，不代表实机通信协议已全部适配。

只有执行边界证据表明某次发布已使相应数据可消费，才能作为完成到启动的活动依赖。部分就绪需拆成可验证的分片。静态调用图可通过 graph.inspect_source 的 operations 参数按完整函数名补充 submit、notify、wait、observe 或 reduce 语义。示例为 `operations={"lib.urma_api.put_with_notify": "submit"}`。识别结果仍需动态验证。优先用通用事件，必要时按[扩展指南](extension.md)补充独有数据布局。

静态检查可用 `python3 scripts/compute_flow.py inspect --source op.py --operations roles.json --out static`。roles.json 是上述完整函数名到角色的 JSON 对象。该选项只影响静态语义识别，不会据此生成已证实的运行时依赖。
