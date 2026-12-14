# hdc 文件传输与脚本化避坑

本文件汇总自动化脚本调用 hdc 时的传输可靠性、路径转义与异步执行规律；命令语法以官方文档与 `hdc -h` 为准。

## 1. 路径引号与多层转义：rc=0 静默失败

**现象**：命令经过多层 shell 拼接或包装脚本下发给 hdc 时，若路径外层附加了冗余引号或双重转义，hdc 可能返回 `rc=0` 且无报错，但文件实际并未写入目标路径。

**根因**：中间 shell 层吞掉引号或转义符后，参数被错误拆分，而 hdc 对部分不可解析路径不会返回非 0 退出码。**不可仅凭退出码或返回文本认定传输成功。**

**规则**：

- 路径不含空格时**不要额外加引号**；优先通过参数数组（如 `subprocess.run(["hdc", ...])`）直接调用，避免多层 `bash -c` 拼接转义。
- 区分场景：官方文档中部分命令选项值（如 `install -w` 等含空格参数）要求加引号，与本条路径过度转义问题无关。

## 2. 一次只传一个文件与防覆盖

- `hdc file send` **一次只传一个文件**（同一命令传多个本地文件时后续参数可能被忽略），多文件必须逐个下发。
- 批量任务向同一设备目录推送文件时，为输入文件添加任务/批次前缀，避免同名覆盖。
- 设备端应用若固定输出到同一文件名，每次 `file recv` 拉回本地后应立即重命名归档。

## 3. 传输必做双侧字节数校验

`file send` 与 `file recv` 完成后，均须核对源端与目标端字节数一致，再进入后续步骤：

```bash
# 本地 -> 设备（file send）后校验：设备侧字节数 == 本地字节数
LOCAL_BYTES=$(stat -c %s ./local_file)
REMOTE_BYTES=$(hdc -t <connect-key> shell stat -c %s <remote_dir>/remote_file | tr -d '\r\n')
[ "${LOCAL_BYTES}" = "${REMOTE_BYTES}" ] || { echo "send size mismatch"; exit 1; }

# 设备 -> 本地（file recv）后校验：本地字节数 == 设备侧字节数
REMOTE_BYTES=$(hdc -t <connect-key> shell stat -c %s <remote_dir>/result_file | tr -d '\r\n')
hdc -t <connect-key> file recv <remote_dir>/result_file ./result_file
LOCAL_BYTES=$(stat -c %s ./result_file)
[ "${LOCAL_BYTES}" = "${REMOTE_BYTES}" ] || { echo "recv size mismatch"; exit 1; }
```

若字节数不匹配，说明传输中断、目标目录无写权限或对端尚未写完，应先定位链路而非继续消费不完整文件。

## 4. 异步执行：返回成功 ≠ 任务完成

通过 `hdc shell aa start` 等命令触发设备端异步任务时，命令返回 `start ability successfully` 仅表示系统受理了拉起请求，**不代表任务已执行完毕，也不代表输出文件已落盘完整**。

**规则**：

1. 启动前记录或清理旧产物，防止误读上一次运行的残留文件。
2. 轮询目标输出文件：设超时上限与轮询间隔，用 `hdc shell stat -c %s <remote_file>` 检查文件存在且字节数达到预期（并在连续两次采样间保持稳定，防止在设备端尚未写完时发生瞬态部分读取）。
3. 超过超时时间仍无输出或大小异常时，抓设备日志取证：

```bash
hdc -t <connect-key> shell "hilog -x" | grep <app-tag-or-bundle>
```
