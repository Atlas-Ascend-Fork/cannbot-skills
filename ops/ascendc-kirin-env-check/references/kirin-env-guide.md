# Kirin 平台开发环境准备指南

本文件汇总 Kirin 端侧算子开发所需的宿主机前提条件、CANN 包与 `kirin-bisheng` 安装方法，以及 `GLIBCXX` 与 camodel 仿真库加载要点（源出 `cann-recipes-harmony-infer` 官方文档）。

## 宿主机前提条件

| 依赖 | 要求 | 缺失影响 |
| --- | --- | --- |
| `python3` | `>= 3.7.0` | 数据生成与模型构造不可用 |
| `gcc` | `>= 7.3.0` | 算子工程 host 侧编译不可用 |
| `cmake` | `>= 3.16.0` | 算子工程与包构建不可用 |
| `pigz` | 可选，`>= 2.4` | 仅影响打包速度 |
| `dos2unix`、`gawk` | 存在 | 构建脚本兼容性受影响 |
| `glibc` | `>= 2.34`（推荐 Ubuntu 22.04+） | CANN 运行时依赖基线 |
| Python 包 `numpy`、`onnx` | 可导入 | 用例数据生成、ONNX 构造与比对不可用 |

> 检查逻辑见 [scripts/check_kirin_env.sh](../scripts/check_kirin_env.sh) 段 1（只检查不安装）。批量安装宿主机依赖可参考上游仓 `cann-recipes-harmony-infer` 的 `install_deps.sh`。

## CANN 包安装

Kirin 开发需安装同时具备完整 `opp` 与目标平台 `simulator` 的 CANN 包（常见发布形态为 `mobile-station`）：

```bash
# ${arch} 由 uname -m 获取（x86_64 / aarch64）
chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}-mobile-station.run
./Ascend-cann-toolkit_${cann_version}_linux-${arch}-mobile-station.run \
    --install --force --install-path=${install_path}

# 每次新 shell 使用前加载环境变量
source ${install_path}/cann-${cann_version}/set_env.sh
```

## Kirin 算子编译依赖（`kirin-bisheng`）

部分 Kirin 算子编译需额外安装同版本的 `cann-bisheng-compiler` 子包；缺失时编译阶段会直接报错：

```bash
./Ascend-cann-toolkit_${cann_version}_linux-${arch}-mobile-station.run --tar xvf -C ./path
cd ./path/run_package/
./cann-bisheng-compiler_${cann_version}_linux-${arch}.run --full --quiet --install-path=${install_path}
```

## `GLIBCXX` 运行时与 camodel 库顺序

### `GLIBCXX` 判别与处理

host 可执行程序链接 camodel 仿真动态库时，若库所需 `GLIBCXX` 符号高于系统 `libstdc++.so.6` 提供版本，加载会报 `version 'GLIBCXX_x.y.z' not found`。

判别命令：

```bash
readelf -V <目标.so> | grep GLIBCXX                                # 目标库最高符号需求
strings "$(g++ -print-file-name=libstdc++.so.6)" | grep GLIBCXX    # 系统提供版本
ldd <可执行文件> | grep -E "libstdc\+\+|ascendcl"                   # 确认实际解析到的库
```

解决方式：通过 `LD_PRELOAD=<高版本 libstdc++.so.6>` 注入满足要求的库，或升级系统 `libstdc++`。

### camodel 仿真 `LD_LIBRARY_PATH` 顺序

执行 camodel 直调时，`simulator/<SIM_PLATFORM>/lib` 必须排在 CANN 包 `lib64` 之前（否则解析到包内 stub `libascendcl.so`，报 `100039` 或 `aclInit 500000`）：

```bash
HOST_ARCH=$(uname -m)
SIM_PLATFORM=<simulator目录名>   # 如 ls "$ASCEND_HOME_PATH/${HOST_ARCH}-linux/simulator/"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/${HOST_ARCH}-linux/simulator/${SIM_PLATFORM}/lib:$ASCEND_HOME_PATH/${HOST_ARCH}-linux/lib64:${LD_LIBRARY_PATH:-}"
```

## 参考资料

- [cann-recipes-harmony-infer](https://gitcode.com/cann/cann-recipes-harmony-infer)
- [quick_install.md](https://gitcode.com/cann/cann-recipes-harmony-infer/blob/master/docs/quick_install.md)
- [ascendc_develop_guide.md](https://gitcode.com/cann/cann-recipes-harmony-infer/blob/master/docs/ascendc_develop_guide.md)
