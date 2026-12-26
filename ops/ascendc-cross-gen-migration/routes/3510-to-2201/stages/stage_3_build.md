# 阶段 3：编译与安装

**目标**：证明本轮目标代码已编入包、安装并实际执行，最小用例同步完成且结果正确。

## 必读

- `[LOADED] build-and-config`
- `[LOADED] pitfalls`
- `[LOADED] evidence-checks`，按[一致性检查](../references/evidence-checks.md) 接入测试进程。

## Step 3.0 编译前检查

在目标真机确认 `NpuArch=2201`。新 shell 重新加载阶段 0 的 CANN 环境、工具链和变量。核查磁盘、配额和编译器，缺头文件或链接库时先修环境。

```bash
source "${CANN_SET_ENV}" || exit 1
cd "${OP_REPO}" || exit 1
df -h . "${TMPDIR:-/tmp}"
quota -s 2>/dev/null || true
nproc && free -g && uptime
printf 'int main(){return 0;}\n' | "${CC:-cc}" -x c - -o /dev/null || exit 1
printf 'int main(){return 0;}\n' | "${CXX:-c++}" -x c++ - -o /dev/null || exit 1
```

- 对照目标仓核实三处接线：host tiling 注册到 DAV_2201、入口能分发到 arch22、def 的 `AddConfig` 和 config 匹配 `SOC_BUILD`。
- 从 A5 接口、def、op_api 核对伴随算子（如元数据、预处理）。若有依赖，同步迁移并纳入 `OP_NAME`，安装后逐项核验符号。核对伴随接口的门禁条件、符号导出与安装路径，避免仅放开主算子导致伴随算子报错。
- 依据同机负载、内存和其他构建的并行度分配 `JOBS`。退出 137 时查看超时、系统内存记录和进程状态，再判断是否降并行度或错峰。

## Step 3.1 构建

> 离线/受限网络环境构建若含 Python 子包打包步骤，首编前先设 `export PIP_NO_BUILD_ISOLATION=0`（注意不要设为 `1`！详见 `references/build-and-config.md` §2.1）。若仓库 `build.sh` 支持增量包装入口，可按 `references/timed-cycle.md` 使用 `scripts/bind_build.py`。

将本阶段选定的构建、校验和安装命令写入工程的 `build_and_install.sh`，记录实际 `RUN_DIR`，供后续命令复用。按 [构建契约 §2](../references/build-and-config.md#build-retry) 选择命令。按路线预算导出正整数 `BUILD_SECONDS`。在同一工程根目录只执行匹配本轮的调用。

```bash
# BUILD_MODE 按契约设为 first 或 retry，后一种会核验并传 --incremental
bash "${ROUTE_DIR}/scripts/build_target.sh" "${BUILD_MODE}" || exit $?
```

1. 先查首条有效错误。环境问题回阶段 0，注册或实现问题回阶段 2。记录本轮假设、修改与预期变化，同一错误再次出现先核对证据，不原样重试。S/M 任务沿用路线规定的次数上限。
2. 核对日志里的实际 soc、目标编译单元和产物。源码改动未触发对应重编时，查依赖追踪、入口和缓存。不要安装上轮包。构建期间不得并行修改本轮输入。
3. A5 回归与目标构建使用隔离的构建、输出、安装目录。共享文件触发跨架构重编时先检查分发条件，不能用原有 A5 包替代回归，也不能让回归覆盖目标包。

## Step 3.2 安装与加载核对

从脚本输出获取本轮 `evidence` 目录，设为 `RUN_DIR`。先核对源码差异与构建时一致，再校验摘要。以下示例仅用于支持相应参数的 run 包，其他工程按仓内安装约定执行。

```bash
python3 "$ROUTE_DIR/scripts/check_artifacts.py" package "$RUN_DIR" --vendor "$VENDOR" || exit $?
sha256sum -c "${RUN_DIR}/package.sha256" || exit 1
read -r digest package < "${RUN_DIR}/package.sha256" || exit 1
bash "$package" --quiet --install-path="${INSTALL_DIR}" || exit 1
python3 "$ROUTE_DIR/scripts/check_artifacts.py" installed "$RUN_DIR" \
    --vendor "$VENDOR" --install-dir "$INSTALL_DIR" || exit $?
source "${INSTALL_DIR}/vendors/${VENDOR}/bin/set_env.bash" || exit 1
python3 "$ROUTE_DIR/scripts/preflight_env.py" --strict --installed --runner "$RUNNER" \
    --expected-opp "${EXPECTED_OPP:?}" --json > "$RUN_DIR/installed-env.json" || exit $?
```

- 每个不同摘要使用独立安装目录。相同摘要且安装完整时直接加载对应环境。每次换包用新进程验证，检查实际加载的 vendor 库、目标 kernel 目录 `op_impl/ai_core/tbe/kernel/${SOC_BUILD}/<op>`、接口和伴随符号。
- 通过加载日志、运行时映射或独立 ACLNN 直调确认调用命中本轮实现。只列出目录或打印 `torch.ops.npu` 不能排除内置实现回退。详见 [验证通道](../references/verification-harness.md)。

## Step 3.3 有界冒烟

> 冒烟除限时执行与结果校验外，须额外包含：**① 同进程连续 ≥5 次调用确定性校验**（防跨次复用 UB 的隐藏 `V_S`/`MTE3_V` 冒险）；**② 若实现含 `S` 槽流水/预取，必测 `iter ≥ S+1` 回绕边界**（防 `iter ≤ S` 掩盖死锁或错槽）；**③ 大核数宿主机（`nproc ≥ 64`）限 `OMP_NUM_THREADS=8` / `torch.set_num_threads(8)`**。

用阶段 2 准备的最小合法非退化输入。计划用 `full`，在实际调用进程中按一致性检查的 `observe` 示例写入 smoke 组第 0 次记录。以同环境正常调用耗时和剩余预算设定 `SMOKE_SECONDS`。每步输出带时间戳的开始、返回及错误码，及时刷新日志。

```bash
export RUN_DIR PYTHONPATH="$ROUTE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
python3 "$ROUTE_DIR/scripts/check_cases.py" freeze "$RUN_DIR" --plan "$PLAN" || exit $?
timeout -k 10s "${SMOKE_SECONDS}" python3 -u "${SMOKE_RUNNER}" > "${RUN_DIR}/smoke.log" 2>&1 || {
    rc=$?
    tail -n 20 "${RUN_DIR}/smoke.log"
    exit "$rc"
}
python3 "$ROUTE_DIR/scripts/check_cases.py" smoke "$RUN_DIR" || exit $?
```

- 依次确认加载、参数校验/工作区申请、发射、流同步、读回。所有约定输出与独立标杆比较，合法的全零输出也要验证写入行为。
- 卡住或超时立即转 [分段定位](../references/pitfalls.md#hang)。数值不符转阶段 4 的失败分诊，修复后重新执行受影响阶段。调试截断版本不能通过冒烟。
- 记录版本、包摘要、实际加载路径、输入种子、shape/dtype、输出误差与日志。冒烟通过才扩大到阶段 4。

## Gate

仅在目标真机编译、安装、加载核对与完整路径冒烟均通过后输出 `[GATE-3] BUILD=PASS INSTALL=PASS`。

- 无目标设备：`[GATE-3] BUILD=BLOCKED REASON=NO_A2_DEVICE`。
- 编译或安装失败：标记 `BUILD=FAIL` 或 `INSTALL=FAIL` 并附关键日志。
- 包来源不明、超时或冒烟未通过：输出 `[GATE-3] BLOCKED REASON=<原因>`，保留复现命令，禁止进入全量验收。
