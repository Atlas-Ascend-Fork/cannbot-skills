---
name: tool-hdc
description: "hdc（HarmonyOS Device Connector）命令行调试工具：设备连接、HAP 安装/卸载、文件传输、shell、日志抓取与错误码排查。触发场景：用户提到 hdc、HarmonyOS 设备连接/调试、设备推拉文件、安装或卸载 HAP、抓取 hilog、执行设备端 shell 或排查 hdc 错误码时使用。"
---

# hdc 设备调试工具

hdc（HarmonyOS Device Connector）是 HarmonyOS 官方命令行调试工具，用于与设备交互调试、文件传输、日志查看与应用管理，采用三层架构：

```text
电脑端                                设备端
┌─────────────┐     ┌─────────────┐       ┌──────────────┐
│ hdc client  │────▶│ hdc server  │──USB──▶│ hdcd daemon  │
│ (命令即启退) │     │ (后台常驻,   │──TCP──▶│ (响应请求)    │
└─────────────┘     │  默认 8710) │       └──────────────┘
                    └─────────────┘
```

## 请求分流

| 请求类型 | 执行策略 |
| --- | --- |
| 仅查命令语法/参数用法 | 查 `references/` 输出命令与参数说明，**不执行** |
| 查询设备、抓取日志、推拉文件、安装应用 | 先执行 `hdc list targets` 确认目标在线（多设备必带 `-t`），再执行并附真实回显 |
| 独立破坏性操作（`uninstall`、`rm`、`target boot`、独立 `aa force-stop`） | **仅生成命令并提示风险，经用户确认后执行**；若由上层已获授权的测试工作流调用，可按其已确认的目标应用范围执行应用复位 |
| 命令报错或服务卡死 | 按标准错误码查 [error-codes-and-faq.md](references/error-codes-and-faq.md)，必要时执行 `hdc kill -r` |

## 输出要求

每条命令按以下格式给出：

```bash
hdc <命令>          # 用途说明；关键参数解释
```

- 实际执行过的命令附真实回显
- 未经真实环境验证的命令明确标注“未验证，来源：官方文档”

## 命令速查（场景 → 命令）

| 场景 | 命令 | 详见 |
| --- | --- | --- |
| 查询已连接设备 | `hdc list targets [-v]` | [commands.md](references/commands.md) |
| 多设备指定目标 | `hdc -t <connect-key> <command>` | [commands.md](references/commands.md) |
| 无线连接/断开设备 | `hdc tconn <IP:port> [-remove]` | [connection-and-config.md](references/connection-and-config.md) |
| 远程转发 server | `hdc -s <server-ip>:8710 <command>` | [connection-and-config.md](references/connection-and-config.md) |
| 安装/覆盖安装 HAP | `hdc install [-r] <path.hap>` | [commands.md](references/commands.md) |
| 卸载应用（破坏性） | `hdc uninstall [-k] <bundle>` | [commands.md](references/commands.md) |
| 本地 → 设备推文件 | `hdc file send <local> <remote>` | [commands.md](references/commands.md) |
| 设备 → 本地拉文件 | `hdc file recv <remote> <local>` | [commands.md](references/commands.md) |
| 抓取设备日志 | `hdc shell hilog > local.log` 或 `file recv` | [commands.md](references/commands.md) |
| 设备端执行命令 | `hdc shell [-b <bundle>] [command]` | [commands.md](references/commands.md) |
| 查询应用 bundle 名 | `hdc shell bm dump -a` | [commands.md](references/commands.md) |
| 端口转发 | `hdc fport / rport / fport ls / fport rm` | [commands.md](references/commands.md) |
| 服务异常恢复 | `hdc kill -r` | [error-codes-and-faq.md](references/error-codes-and-faq.md) |
| 脚本传输/路径/异步校验 | 双侧字节校验、防静默失败与异步轮询 | [transfer-and-scripting.md](references/transfer-and-scripting.md) |

## 核心约束

1. **脚本不可依赖提示文案做分支**：错误文本可能随版本变化，自动化脚本应依据退出码与标准错误码（如 `E005xxx`、`E006xxx`）判断。
2. **多设备强制 `-t`**：连接两台及以上设备时，每条命令都必须带 `hdc -t <connect-key>`。
3. **`file recv` 远端在前、本地在后**（与 `file send` 相反），写反会报路径非法。
4. **TCP 调试仅建议测试环境使用**：连接数上限 16，超限会阻塞。
5. **脚本化传输防静默失败**：路径不含空格时不加引号，避免多层 shell 转义吞掉参数；`file send` 一次只传一个文件（详见 [transfer-and-scripting.md](references/transfer-and-scripting.md)）。
6. **传输必双侧字节校验，异步命令须轮询产物**：`file send`/`recv` 不可仅信 `rc=0`，须校验源端与目标端字节数一致；`aa start` 等异步命令返回成功仅表示拉起已受理，须以目标产物生成及字节数稳定或 `hilog` 日志为准。

## 参考文档

| 文档 | 内容 |
| --- | --- |
| [commands.md](references/commands.md) | 常用命令速查与基础操作示例（全局参数、连接、shell、install/uninstall、file send/recv、端口转发、日志） |
| [connection-and-config.md](references/connection-and-config.md) | USB/TCP/远程 server 连接、环境变量、版本与特性矩阵、工具获取与 PATH |
| [transfer-and-scripting.md](references/transfer-and-scripting.md) | 脚本化调用避坑：引号转义静默失败、双侧字节校验、单文件传输与防覆盖、异步任务轮询 |
| [error-codes-and-faq.md](references/error-codes-and-faq.md) | 标准错误码速查、服务恢复与常见问题排查 |

## 脚本工具

| 脚本 | 用途 |
| --- | --- |
| [scripts/find_hdc.sh](scripts/find_hdc.sh) | 定位 hdc 并自检版本与在线设备（支持 `-v`、`--tool-only`；工具缺失/服务异常/无在线设备均返回非 0） |

## 与其他 Skill 的关系

- **tool-atc**：离线模型转换完成后，设备侧传输、安装、执行与日志抓取由本 skill 承接。
- **上层端侧部署/验证类 Skill**：设备侧通用命令均委托本 skill，本 skill 不承接业务工作流编排与精度比对。

## 信息来源

- 命令语法、参数、环境变量与错误码参考华为开发者官方文档《hdc》：https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/hdc
- 具体命令行为以实际环境 `hdc -h` 及官方文档为准。
