# hdc 连接方式、环境变量与版本特性

本文件说明 hdc 的常见连接方式、环境变量、版本特性和工具获取方法。具体命令语法以实际环境 `hdc -h` 为准。

## 连接方式选择

| 场景 | 适用条件 | 推荐做法 |
| --- | --- | --- |
| USB | 设备与开发机直接连线 | 最稳定；插线后用 `hdc list targets` 确认 |
| TCP | 设备和开发机在同一网络 | 在设备上开启无线调试，记录 `IP:port`，执行 `hdc tconn` |
| 远程 server | 设备插在另一台机器上 | 在设备所在机器启动网络转发 server，客户端通过 `-s` 访问 |

## USB 连接检查

按以下四项逐一确认：

| 检查项 | 正常表现 | 异常处理 |
| --- | --- | --- |
| USB 调试开关 | 开发者选项中已打开 | 打开开关或重启设备 |
| 数据线 | 支持数据传输 | 更换带数据传输功能的线缆 |
| USB 接口 | 主板直出接口稳定识别 | 避开扩展坞或供电不稳接口 |
| 驱动 / 权限 | `lsusb` 或系统设备列表可见 HDC 设备 | 安装驱动，或 Linux 下配置 udev 规则与 USB 用户组 |

```bash
hdc list targets
```

返回设备 SN 表示连接成功；返回 `[Empty]` 表示未识别到设备。

## TCP 连接

> TCP 调试仅建议测试环境使用，最大连接数为 16，超限会阻塞。

1. 在设备开发者选项中打开“无线调试”，记录显示的 `IP:port`。
2. 确认开发机与设备网络互通。
3. 执行连接与验证：

```bash
hdc tconn <device-ip>:<port>
hdc list targets
hdc tconn <device-ip>:<port> -remove   # 断开连接
```

如需通过 USB 先打开设备端网络调试通道：

```bash
hdc tmode port 65512
hdc tmode port close
```

执行 `tmode` 后设备端守护进程会重启，需要重新连接。

## 远程 server 连接

当设备插在远端主机时，可在设备所在主机启动网络转发 server，客户端通过 `-s` 远程调用：

```bash
# 设备所在主机（server 侧）
hdc kill
hdc -s <server-ip>:8710 -m

# 客户端开发机
hdc -s <server-ip>:8710 list targets
hdc -s <server-ip>:8710 shell echo hello
```

注意事项：

- `-s` 仅对当前命令生效。
- 省略 IP 时默认仅监听回环地址。
- 显式指定 `-s` 时，`OHOS_HDC_SERVER_PORT` 不再生效。
- 监听非回环地址时须评估网络安全。
- 常见失败提示：`Connect server failed.`（server 不可达）、`-s content port incorrect.`（端口非法）。

## 环境变量

以下变量用于控制 server 行为，修改后需重新打开终端并重启 server：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OHOS_HDC_SERVER_PORT` | `8710` | server 监听端口（1~65535） |
| `OHOS_HDC_LOG_LEVEL` | `3` | server 日志级别；与 `-l` 同时存在时该变量优先 |
| `OHOS_HDC_HEARTBEAT` | 开启 | 设为 `1` 关闭心跳 |
| `OHOS_HDC_CMD_RECORD` | 关闭 | 设为 `1` 记录命令（API 20+），日志在系统临时目录下 |
| `OHOS_HDC_ENCRYPT_CHANNEL` | 关闭 | 设为 `1` 加密 server 与 daemon 的 TCP 通道（API 20+） |
| `OHOS_HDC_SUBSERVER_LOG_FILE` | 关闭 | 设置子服务日志保留数量（API 26+） |

## 版本与特性

| hdc 版本 | API 版本 | 主要新增特性 |
| --- | --- | --- |
| 3.1.0a | 12 | `wait -t`、中文文件名参数 |
| 3.1.0e | 15+ | `file send/recv -b`、`shell -b`（应用沙箱直访） |
| 3.2.0b | 20 | 端口转发 `-e`、命令录制、通道加密 |
| 3.2.0e | 26+ | `reconnect`、`spawn-sub/killall-sub`、`shell -b` 交互模式 |

低版本使用高版本参数会报 `Unknown file option` 或 `E005004`，先核对两端版本再决定是否升级 SDK：

```bash
hdc version
hdc shell hdcd -v
hdc checkserver
```

## 工具获取与 PATH 配置

hdc 随 HarmonyOS SDK 提供，常见路径：

1. DevEco Studio 内置 SDK：`{DevEco Studio}/sdk/default/openharmony/toolchains/`
2. Command Line Tools：`{CLT}/sdk/default/openharmony/toolchains/`

将 toolchains 目录加入 `PATH`（修改 shell 配置后重新 `source` 或重启终端）：

```bash
export PATH="{SDK}/default/openharmony/toolchains:$PATH"
```

若单独拷贝 `hdc` 可执行文件运行，必须同时保留同目录下的 `libusb_shared` 依赖库。
