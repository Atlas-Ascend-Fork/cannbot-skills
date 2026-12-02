# 参考资料：arch92 专属实现与文件组织

需要 Pattern D（arch92 专属 kernel）或大型共享分叉时必读。

## 目录结构约定

```
<op>/
├── op_kernel/
│   ├── <op>.cpp                  # 共享入口：文件级 #if 切换 include（见下）
│   ├── <op>_apt.cpp              # apt 入口（如有）
│   ├── arch35/                   # 950 实现（保持不动）
│   ├── arch92/                   # 960 专属实现（新建）
│   │   ├── <op>_entry_arch92.h       # 入口：REGISTER_TILING_DEFAULT(<Op>960TilingData)
│   │   │                             #         #if 9201||9202 → KERNEL_TASK_TYPE_DEFAULT(MIX_AIC_1_1)
│   │   ├── <op>_key_arch92.h         # tiling key（如需独立 key 空间）
│   │   ├── <op>_tiling_data_arch92.h # tiling data（名字带 960/920 标识）
│   │   └── <op>_*_arch92.h           # kernel 实现
│   └── arch35_92/                # 3510/920 共享代码（如需）：公共件内 #if 9201||9202 微分支
├── op_host/
│   ├── op_tiling/
│   │   ├── <op>_tiling_arch35.cpp    # 950 tiling（不动）
│   │   └── arch92/<op>_tiling_arch92.cpp  # 960 tiling 类（如 MhcPreSinkhornBackward960Tiling）
│   └── config/
│       ├── ascend950/                # 950 配置（不动）
│       ├── ascend960dt/              # simplified_key.ini + binary.json
│       └── ascend960pr/
└── tests/ut/op_host/arch92/          # 960 tiling UT
```

## 入口切换样板

flash_attention_score_grad_apt.cpp:29-37（文件级 include 切换，入口内零分支）：

```cpp
#if (defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202)))
#include "arch92/flash_attention_score_grad_entry_david.h"
#include "arch92/flash_attention_score_grad_template_tiling_key_david.h"
#include "arch92/flash_attention_score_grad_tiling_data_david.h"
#else
#include "arch35/flash_attention_score_grad_entry_regbase.h"
...
#endif
```

compressor.cpp:16-22（多架构链，含 910B）：

```cpp
#if (__CCE_AICORE__ == 220)
#include "arch22/compressor_kernel.h" ...
#elif (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#include "arch92/compressor_kernel_arch92.h"
#else
#include "arch35/compressor_kernel.h"
#endif
```

## arch35_92 共享目录（mega_moe 模式）

两架构共用主逻辑、仅微分支时：共享头放 `arch35_92/`，内部用 `#if !(9201||9202)` / `#if (9201||9202)` 切小差异（mega_moe_sync.h:14、mega_moe_copy.h:15）；arch92 与 arch35 目录只保留入口与差异件；共享 tiling/key 亦放 `arch35_92/`（mega_moe_apt_arch92.cpp:36-37 引用 `../arch35_92/mega_moe_tiling.h`）。

## include 覆盖链规则（Pattern D + A 混合）

mhc_pre_sinkhorn_backward 样板：共享 cpp 含 `KERNEL_TASK_TYPE_DEFAULT(MIX_AIC_1_2)`，arch92 入口头内再声明 `#if 920R → DEFAULT(MIX_AIC_1_1)`。规则：**arch92 头在 920 编译时后于/替代共享声明生效**；改造时必须确认 include 顺序与条件编译使 920 分支最终生效，3510 编译不引入 arch92 头。

## 920 专属头文件（轻量模式）

不需要完整 arch92 目录时，仅加一个 920 专属头（quant_batch_matmul_v4 模式）：

```cpp
// arch35/quant_batch_matmul_v4.cpp:66-68
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))
#include "quant_batch_matmul_v4_920.h"   // 内含 DEFAULT(MIX_AIC_1_1) 与 920 调度/实现选择
#endif
```

适用：实现复用度高、只需换入口组装的场景。

## host 侧 960 专属文件（测试校准项）

Pattern B/C 算子的 host 适配常落地为 960 专属 tiling 文件，命名与组织约定：

1. **960 StreamK/调度 tiling**：`op_host/op_tiling/arch35/qbmm_streamk_tiling_960.cpp`（quant_batch_matmul_v3 样板）——与 3510 版 `qbmm_streamk_tiling.cpp` 并列，文件头注明差异（"面向 CMCT BasicAPI StreamK kernel，tiling data 复用 QuantBatchMatmulV3StreamKBasicAPITilingData（与 3510 Blaze StreamK 共用布局），按 NpuArch 注册调度"）。**tiling data 布局可直接复用 3510 版**，仅调度逻辑分叉。
2. **per-arch 合法性 checker**：`quant_batch_matmul_v3_checker_arch_9201.cpp`（GetLegalInputDtypes/GetLegalOutputDtypes 等），按 NpuArch 注册对应 checker 类。
3. **binary config 复用注册**：960 可直接复用 950 的 aicore 配置（conv3d_v2_def.cpp:196-197 样板）：

```cpp
opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfigDav3510);
opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfigDav3510);
```

无 960 专属二进制差异时优先此模式，避免重复维护 config 目录。

## 复用与回归

1. arch92 文件优先复用 arch35 公共件（header-only 计算件、tiling 结构），仅入口、调度、配对逻辑重写。
2. arch35 分支代码不得为 960 改动而重构；共享件改动必须双架构编译验证。
3. 命名带 `920/960/arch92/David` 等标识（FA grad 的 `_david` 后缀即 920 系内部代号），便于检索与回归圈定。
