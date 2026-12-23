# HAP 推理协议、批量防覆盖与设备侧校验

本文件覆盖 Kirin 端侧验证步骤 5–8 的设备侧协议细节；通用 `hdc` 命令语法、连接与错误码委托 `tool-hdc`。

## 1. HAP 获取与包名核实

- **获取方式**：优先使用用户提供的已签名 HAP；若从 GitCode 样例仓获取，**禁止直接请求 raw 链接下载二进制**（会返回 `403`），须使用浅克隆：
  ```bash
  git clone --depth 1 <样例仓地址>
  ```
- **核实 `${BUNDLE_NAME}`**：不同版本文档与工程源码中的 bundle 名可能存在拼写差异，安装后**必须**执行 `hdc -t "${SN}" shell bm dump -a` 以设备真实输出为准，严禁写死默认值。
- **操作边界**：步骤 5 确认本轮测试目标应用 `${BUNDLE_NAME}` 后，步骤 7 每次运行前对其执行 `aa force-stop` 属于测试复位；卸载应用（`hdc uninstall`）属于破坏性操作，执行前必须单次征得用户确认。

## 2. `--ps` 启动参数协议与强制复位

基于推理宿主应用协议（参考 `kirin_cann_test` 的 `HAPTesting.py`）：

```bash
hdc -t "${SN}" shell "rm -f ${DEVDIR}/output0.bin"
hdc -t "${SN}" shell aa force-stop "${BUNDLE_NAME}"
hdc -t "${SN}" shell aa start -a EntryAbility -b "${BUNDLE_NAME}" \
    --ps path <in1.bin>[,<in2.bin>,...] \
    --ps omPath <model.omc>
```

- `--ps path`：输入文件名列表，多输入使用英文逗号 `,` 分隔（相对于 `${DEVDIR}`）。
- `--ps omPath`：单次推理使用的 `.omc` 文件名（相对于 `${DEVDIR}`）。
- 输出文件固定落盘为 `${DEVDIR}/output0.bin`。
- **必须每轮 `aa force-stop`**：若宿主应用进程仍存活，再次 `aa start` 会复用已有 Ability 实例、忽略新传入的 `--ps` 参数且不更新 `output0.bin`，即使命令回显 `start ability successfully`。

## 3. 批量用例防覆盖规范

1. **推送前加用例前缀**：`hdc file send` 一次只传一个文件；不同用例若共用 `x1.bin`/`model.omc` 会相互覆盖，推送前统一重命名为 `<case_id>_x1.bin`、`<case_id>.omc`。
2. **推送后双侧字节校验**：每个输入与 `.omc` 推送后核对 `stat -c %s` 本地与设备侧一致。
3. **拉回后立即改名**：因设备端输出固定为 `output0.bin`，每次 `hdc file recv` 拉回本地时直接命名为 `./output0_<case_id>.bin` 并校验本地字节数等于预期输出字节数（`元素总数 × dtype 字节数`）。

## 4. 异步输出稳定等待与瞬态部分写重试

`aa start` 返回成功仅表示系统受理了拉起请求，不代表推理已完成或输出已完整刷盘；实测中设备端大输出偶发瞬态部分写（如首次读取字节数小于预期）。推荐等待与重试策略：

1. 启动推理前先删除旧 `${DEVDIR}/output0.bin`。
2. 设置超时上限（如 30–60s）与轮询间隔（如 0.5–1s），循环查询 `hdc -t "${SN}" shell stat -c %s "${DEVDIR}/output0.bin"`：
   - 文件存在且大小等于 `EXPECTED_BYTES`；
   - 间隔一次短轮询后再次读取大小仍等于 `EXPECTED_BYTES`（确认写盘稳定）。
3. 若轮询超时仍为部分字节数（`0 < size < EXPECTED_BYTES`），判定为瞬态部分写或传输可见性抖动，清理输出后整步重试该用例（建议最多 2 次）；连续失败则转入下方 A/B 定界与 `hilog` 取证。

## 5. 无输出或设备侧失败的 A/B 定界法

当 `atc` 成功但设备端始终未产出 `output0.bin` 或结果异常时：

1. **抓取设备日志**：
   ```bash
   hdc -t "${SN}" shell "hilog -x" | grep -iE "${BUNDLE_NAME}|nnrt|hiai|error|fail"
   ```
2. **A/B 对照**：使用同一链路下已知可正常运行的对照用例（如同算子 `float16` 最小 shape 或模板样例）复推一遍：
   - 对照用例通过、目标用例无输出 → 定位为目标用例的 dtype/shape/模型被设备端运行时栈（NNRt/HIAI）拒载，结合 `hilog` 报错定性；
   - 对照用例同样失败 → 排查设备目录权限、`${BUNDLE_NAME}`、HAP 签名/安装状态或 `hdc` 服务状态。
