---
name: model-recommend-delegate-convert
description: delegate(pt2→epair) 转换与部署适配。负责推荐模型经 torch.export 产出的 pt2 在昇腾 NPU 上"转得过去、加载得起、跑得对"：torch_delegate 环境部署（gitcode 源码构建）、pt2 图规范化（normalize_pt2.py 删 guard/修 dtype）、缺失 ge_converter 的诊断与补写（diagnose_missing_converter.py / aten.item / unbacked SymInt / data-dependent 动态 shape / _assert_scalar 守卫 / ValuePack / TopKV2 k dtype）、pt2→epair 转换与裁剪、C++ 脚手架推理验证（--device/--input_dir/--dump_graph/profiling 自动解析）、epair↔eager 对拍门禁。触发：pt2 转 epair、torch_delegate 部署、epair 加载失败、ge_converter is not implemented、aten.item、ValuePack 报错、TopKV2 k Error、Build skipped not fully offloaded、NoOp converter passthrough、转换报错、delegate 环境安装。
---

# delegate(pt2→epair) 转换与部署适配

## 流水位置（强制）

pt2 交付模型在昇腾 NPU 落地的**前置必经链**：上游承接 torch.export 导出的 `model.pt2`（含权重与输入 signature），本 skill 产出**可执行、可对拍、可采集的 epair 基线**；下游交给 model-recommend-delegate-graph-surgery（pt2 层图手术调优，配套 Skill）与 [analysis](../model-recommend-analysis/SKILL.md)（运行期调优）。与 [ge-graph-optimization](../model-recommend-ge-graph-optimization/SKILL.md) 不重叠：后者作用于 onnx/GE 运行期图（shape 策略/编译选项），本 skill 作用于 pt2 FX 图与转换链。

## Prerequisites

- **硬件**：昇腾 NPU 单卡可见（`ls /dev/davinci*`），先查芯片型号（决定 dtype 优化上限）：
  `python3 -c "import acl; print(acl.get_soc_name())"`
- **CANN Toolkit ≥ 9.2.0**：`source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh`（root 默认路径；普通用户 `${HOME}/Ascend/cann/set_env.sh`）；`bisheng`/`ccec` 在 PATH（autofuse 必需）
- **torch_delegate**（gitcode 源码构建，见 Step 1）
- **PyTorch / torch_npu 配对版本**：`torch==2.9.0` + `torch_npu>=2.9.0,<2.10.0`；已知 `2.9.0.post9` 与官方 cpu 轮子二进制不兼容，降 `post8`【实测】
- **用户数据**：`model.pt2`（必须）；真实输入包 `inputs.npz` + `input_name_mapping.json`（含动态 shape 维的模型**硬性必需**）

## 目标

把 pt2 模型转换为 NPU 全 offload 的 epair，用 C++ 脚手架跑通推理并建立对拍基线：转换零 fallback、加载零报错、输出与 pt2 eager 逐位一致（或业务容忍内）。

## 输入 / 输出契约

**输入**：`model.pt2`（torch.export 产物）；真实输入包 `inputs.npz` + `input_name_mapping.json`（建议，动态 shape 模型必须）；NPU 环境（上述 Prerequisites）。

**输出**：`model.epair`（含 `<name>/extra/ep_json_with_ascend_ir.json`、`models/model.json`、`data/weights/`）；C++ 脚手架工作目录（编译产物 + `output/output_<i>.bin` 落盘）；对拍结论（eager 层逐位 / epair 层 md5）；故障定位报告（按速查表口径）。

## 重要原则

- **转换不改语义**：本 skill 只做"让图能被 GE 接受"的规范化与转换，任何性能类改写归 model-recommend-delegate-graph-surgery（配套 Skill），且改写后必须回本 skill 的对拍门禁
- **每阶段先验证再前进**：问题在哪个阶段引入就在哪个阶段修，不把问题拖到运行期变成难懂报错
- **对拍是硬门禁**：autofuse/任何非逐位等价的改动，`compare_ge_eager.py` 对拍 PASS 才可用；判定细则见编排插件的 delegate 部署门禁规则（delegate-deploy-gate-rules）与 [precision-comparison](../model-recommend-precision-comparison/SKILL.md)
- **工具落点**：转换/对拍/测量脚本模型无关，不随本 skill 发布，由编排插件在其 delegate 部署基座统一提供（见文末脚注）；本 skill 只承载方法论与适配知识

## 工作流步骤

### Step 1: 环境部署

torch_delegate 源码构建：

```bash
git clone https://gitcode.com/cann/cann-local-lm.git
cd cann-local-lm/torch_delegate && source <CANN set_env.sh> && ./build.sh
pip install output/package/torch_delegate-*-py3-none-linux_*.whl
export TORCH_DELEGATE_ROOT=$(torch-delegate-config --cmake-prefix)
export TORCH_PKG_DIR=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
export LD_LIBRARY_PATH="${TORCH_PKG_DIR}/lib:${TORCH_PKG_DIR}.libs:${TORCH_DELEGATE_ROOT}/lib:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"
```

验证：`torch-delegate-config --cmake-prefix` 非空；`$TORCH_DELEGATE_ROOT/lib/libtorch_delegate_backend.so` 存在；`python3 -c "import torch_delegate"`。转换还依赖 `packaging`（缺则 `pip3 install packaging`）。

⚠ **PYTHONPATH 只追加不覆盖**：`export PYTHONPATH=xxx:$PYTHONPATH`；前缀写法会丢 CANN 路径，GE 初始化 `import tbe` 硬失败（`No module named 'tbe' → GEInitializeV2 failed`）【实测】。

### Step 2: 转换前预检

```bash
python3 <tools>/diagnose_missing_converter.py model.pt2
```

报告三类：**[A] STUB converter**（硬阻塞，须补写）、**[B] 守卫节点**（`operator.ge/le/gt` + `_assert_scalar`，data-dependent 动态 shape 死守卫）、**[C] 无显式 converter**（多数会分解/自动生成，仅提示）。「没有显式 converter」≠ 失败。命中 [A]/[B] → 按 [`references/PT2_CONVERT_ADAPTATION.md`](references/PT2_CONVERT_ADAPTATION.md) §2-§3 补写后再转换。

### Step 3: 图规范化（必做）

```bash
python3 <tools>/normalize_pt2.py model.pt2 model_norm.pt2
```

torch.export 原始产物 torchair 不接受，两类问题必清：① `_assert_tensor_metadata` guard 节点（图层面删）；② `eq.Tensor` 两边 dtype 不一致（插 `to.dtype` 统一 int32，兼得 GE int32 Equal 21 倍加速）。幂等可重跑；新模型遇到其他 guard/dtype 问题时扩展此脚本（模式：`erase_node`/插 cast + `FakeTensor.to()` 同步 meta + `lint()` + `recompile()`）。

### Step 4: 转换与裁剪

```bash
source <CANN set_env.sh>   # PYTHONPATH 含 CANN（见 Step 1 警告）
python3 <tools>/convert_pt2_to_epair.py model_norm.pt2 model/model.epair
python3 <tools>/patch_epair_trim.py model/model.epair model/model_trim.epair
```

核心 API：`torch.export.load` → `td.export_to_epair(ep)` → `td.epair_save()`。验证：epair 为 zip，含 `ep_json_with_ascend_ir.json`；**ep_json 里 fallback/CPU 节点数必须为 0**（全图 NPU）。

### Step 5: C++ 脚手架推理验证

脚手架（main.cpp/run.sh/CMakeLists.txt/implmode.ini）随编排插件的 delegate 部署基座发布（见文末脚注），拷入工作目录并 `chmod +x run.sh`（拷贝不保留权限位）。

```bash
python3 <tools>/extract_specs.py model/model_trim.epair   # 自动生成 main.cpp 的 kInputSpecs，粘贴即用
python3 <tools>/export_inputs_bin.py               # npz+mapping → 单文件二进制输入包
./run.sh model/model_trim.epair --device 0 --input_dir input/inputs.bin --warmup 3 --iters 20
```

要点：kInputSpecs 顺序 = epair signature `user_input` 顺序，必须严格一致；`--input_dir` 喂真实输入（**data-dependent 动态 shape 模型必须**，随机输入使 item 派生维爆炸 → OOM/垃圾结果）；`--dump_graph [DIR]` 查融合/落点（当前 GE 不读 DUMP_GRAPH_PATH，run.sh 自动 cd 使 dump 落 DIR【实测】）；`--profiling` 采集后自动 `msprof --export` 解析。

### Step 6: 对拍门禁（基线成立的判定）

```bash
python3 <tools>/compare_pt2_parity.py orig.pt2 patched.pt2 --pack <输入包> --device npu:0   # eager 层逐位
python3 <tools>/compare_ge_eager.py model.pt2 output/output_0.bin output/output_1.bin --pack <输入包>  # epair 层 vs eager
```

- 整型/bool 精确相等；浮点按业务容忍（历史 PASS 指纹：ids 类 Jaccard=1.0、scores max|abs| < 1e-5）【实测】
- 同配置重复运行必须逐位一致（固定随机种子），不一致即有非确定算子/环境异常
- 换了 GE kernel 的改写（如 bmm→matmul）eager 对拍不够，还须 epair 层两份输出比 md5

### Step 7: 故障定位（按速查表口径）

转换/加载/运行报错先查下表，深入分析读 [`references/PT2_CONVERT_ADAPTATION.md`](references/PT2_CONVERT_ADAPTATION.md)（§3 三道坎 / §7 TopKV2 k dtype / §8 converter 补丁跨机器同步清单——换机先核对 5 文件补丁，否则同模型一边能转一边失败）。

| 现象 | 根因 | 解法 |
|---|---|---|
| `cannot find bisheng` | autofuse 缺 CANN 工具链 PATH | source set_env.sh |
| `import torch_npu` undefined symbol | post9 与官方 torch 轮子不兼容 | 降 `torch_npu==2.9.0.post8` |
| `No module named 'tbe' → GEInitializeV2 failed` | PYTHONPATH 前缀写法覆盖 | 改追加式 export |
| `Argument list too long` | LOG_LEVEL=1 时 `$(...)` 被日志污染 | 关调试日志再捕获 |
| `ge_converter is not implemented!` / `NotImplementedError` | converter 纯桩 | diagnose 定位 → 补 converter（见 references §2-§3） |
| `'>=' not supported between 'ValuePack' and 'int'` | item 的 unbacked SymInt 守卫 | ValuePack 补比较 dunder + no-op converter |
| `The type of k Error!`（TopKV2） | torchair 类型提升把输入 dtype 连带传给 k 常量 | 补 topk.py converter 强制 k=DT_INT32；应急 `<tools>/fix_topk_k_dtype.py` |
| `Build skipped: not fully offloaded` | 死守卫分解后重新生成 | convert_graph 内对 optimized 图分解后删（references §3.1） |
| `NoOp converter passthrough unsupported` | 透传 converter 输出被下游消费 | 改产出真实 GE 节点（item 用 `ge.Reshape(self,[])`） |
| 运行期 `BroadcastTo ... out of memory` | unbacked 动态维被按大上界预留 | 真实输入 + 收紧 u\* 范围（references §6） |
| 同模型换机器一边能转一边失败 | converter 补丁未同步 | 核对 references §8 清单，补后删 `__pycache__` |

## 产物目录约束

转换产物落 `model/`、脚本手架输出落 `output/`、profiling 落 `profiling/`（run.sh `--profiling-output` 指定）、GE 图 dump 落 `--dump_graph` 指定目录；产物不散落工作区根目录。

## 验收标准

1. epair 转换零 fallback/CPU 节点（ep_json 检查）
2. C++ 脚手架加载零报错，同配置重复运行输出逐位一致
3. `compare_ge_eager.py` 对拍 PASS（或业务确认容忍内）
4. data-dependent 模型以真实输入跑通，无 OOM
5. 若启用 autofuse：对拍单独复核通过

## 依据

- 【实测】post9/post8 兼容性、PYTHONPATH 覆盖、DUMP_GRAPH_PATH 不生效、对拍指纹：两轮推荐召回模型部署实战（目标模型 A/B）验证
- 【技能库经验】转换三道坎/ValuePack/item 案例/TopKV2 k dtype/补丁同步清单：[`references/PT2_CONVERT_ADAPTATION.md`](references/PT2_CONVERT_ADAPTATION.md)
- 【框架】torch_delegate 源码：gitcode `cann/cann-local-lm/torch_delegate`

> **工具落点脚注**：`normalize_pt2.py`、`diagnose_missing_converter.py`、`convert_pt2_to_epair.py`、`patch_epair_trim.py`、`compare_pt2_parity.py`、`compare_ge_eager.py`、`extract_specs.py`、`export_inputs_bin.py`、`fix_topk_k_dtype.py` 等工具与 C++ 脚手架（main.cpp/run.sh/CMakeLists.txt/implmode.ini）由编排该 skill 的插件（model-recommend-infer-optimize）在其 delegate 部署基座 `framework/delegate_deploy_demo/`（tools/ 子目录）下统一提供，须已就位才可执行本 skill 工作流。
