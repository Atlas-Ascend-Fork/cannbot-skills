---
name: ascendc-kirin-direct-invoke-template
description: Kirin 端侧 Kernel 直调工程模板，提供经过验证的样例工程（kirin_add_template）和开发指南；仅适用于 Kirin 端侧 SoC，不适用于 Atlas 数据中心芯片（数据中心直调请使用 ascendc-direct-invoke-template）。触发：当用户需要在 Kirin SoC 上创建端侧算子直调工程，或提及"Kirin 直调"、"端侧 Kernel 直调"、"Kirin 算子模板"时使用本 skill。
---
# Kirin 端侧 Kernel 直调工程

面向 Kirin 端侧 SoC 的 Ascend C `<<<>>>` Kernel 直调工程模板（携带的样例工程为 Vector Add）。

## 平台约束（先读）

- **适用平台**：Kirin 端侧 SoC（KirinX90 / Kirin9030）
- **运行模式**：仅支持 sim（仿真）和 NPU 模式，不支持 CPU 调测模式
- **与数据中心直调模板的差异**：单文件 kernel（核函数类与 `__aicore__` 入口同在 `.cpp`，无 op_kernel/op_host 目录拆分）、无 PyTorch 对接层、Tiling 数据由 `scripts/gen_data.py` 生成注入（main.cpp 不做 Tiling 计算）

## 使用方法

1. **复制样例工程**：`cp -r references/kirin_add_template <your_op>`
2. **全局替换算子名并按步骤改造**：核函数实现、Tiling 结构、`main.cpp` Host 调用、`run.sh`、`scripts/gen_data.py`、`scripts/verify_result.py`
3. **一键编译+执行+验证**：

   ```bash
   bash run.sh -r sim -v Kirin9030
   ```

完整开发步骤（逐文件修改细节、Simulator 环境注意事项、常见扩展场景表）见 `references/kirin_direct_invoke_guide.md`（独立自洽）。

## 文件结构

```text
├── SKILL.md
├── evals/evals.json
└── references/
    ├── kirin_direct_invoke_guide.md     开发指南（环境初始化 + 6 步改造 + 扩展场景）
    └── kirin_add_template/       已验证的 Add 样例工程
        ├── add_custom.cpp            算子核函数实现
        ├── add_custom_tiling.h       Tiling 常量与数据结构
        ├── main.cpp                  Host 侧主程序（ACL 初始化 + <<<>>> 直调）
        ├── data_utils.h              文件读写/日志工具
        ├── run.sh                    一键编译+执行+验证
        ├── CMakeLists.txt + cmake/   构建配置（含 CCE 编译器检测模块）
        ├── scripts/                  acl.json + gen_data.py + verify_result.py
        └── input/ output/            数据目录
```

## 参考资源

| 文件 | 说明 |
|---|---|
| `references/kirin_direct_invoke_guide.md` | Kirin 端侧直调开发指南（独立自洽） |
| `references/kirin_add_template/UPSTREAM.md` | 样例工程上游来源说明 |

## 与既有 Skill 的边界

- **vs `ascendc-direct-invoke-template`**：本 Skill 面向 Kirin 端侧 SoC（单文件 kernel、`run.sh -r sim`、`scripts/gen_data.py` 注入 Tiling、无 PyTorch 对接层）；Atlas 数据中心（910B/950）的直调/Blaze 模板仍归 `ascendc-direct-invoke-template`，两者独立维护。
- **不适用于 Atlas 数据中心芯片**；数据中心场景请使用 `ascendc-direct-invoke-template`。
