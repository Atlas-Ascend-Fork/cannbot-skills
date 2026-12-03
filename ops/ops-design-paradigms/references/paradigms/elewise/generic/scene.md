# EleWise 场景模型

> 本文是 EleWise（Elementwise）范式的语言中立场景模型：定义、场景判定流程、升精度分支判定与能力边界。语言路由见 [../patterns.md](../patterns.md)。

---

## 1 定义与判定

EleWise：输入输出 Shape 相同，逐元素独立计算，无跨元素依赖。不区分一元/二元，Sin、Cos、Abs、Add、Mul 等均可。

场景判定流程（先于一切设计动作执行）：

```
给定: N 个输入 shape + M 个输出 shape

Step 1 — Shape 判定:
  所有输入输出 shape 完全相同？
    ├─ YES → EleWise，展平为 dim0，1D 线性处理 → 进入 Step 2
    └─ NO  → 非 EleWise（本范式不包含 Broadcast 语义）
             → 按其他命中范式或回退通用方法论处理

Step 2 — dtype × 运算 判定（决定 Compute 路径）:
  运算为 Add/Sub / 以加减为主的累加链路 AND dtype ∈ {FP16, BF16} AND spec 未声明"输入同量级"？
    ├─ YES → 升精度分支：Cast→FP32 计算→Cast，需额外 K 份 FP32 中间 Buffer
    └─ NO  → 原 dtype 直接计算分支
```

**Step 2 策略说明**：半精度"大数吃小数"问题需要升精度规避，K 值与 Cast 写法等属语言实现细节。本范式参考负责宏观切块（分支判定、UB 预算、ubFormer），API 实现细节由 Compute 阶段落地时确定。

---

## 2 模板分类

| 分支 | 触发条件 | 切分差异 | Compute 差异 |
|------|---------|---------|--------------|
| 原 dtype 直算分支 | Step 2 未命中升精度条件 | `bufferBytesPerElement = bufferNum * elemBytes` | 原 dtype 直接计算 |
| 升精度分支 | Step 2 命中（见 §1 Step 2） | `bufferBytesPerElement = bufferNum * elemBytes + K * sizeof(float)`（见 [tiling.md](tiling.md)） | Cast→FP32 计算→Cast |

表中 `bufferBytesPerElement` 公式为同 dtype 简写，混合 dtype 的逐 tensor 预算与对齐见 [tiling.md](tiling.md) §3。两分支共用同一套切分算法与编译期分支配置；分支按 §1 Step 2 在编译期确定，具体配置形式由语言适配层落地。

---

## 3 通用规则

- **多核对齐**：元素数对齐到多核切片对齐粒度的倍数（谓词 `coreSliceAlignElems`），每个核处理数据量不低于单核最小切片数据量（谓词 `minCoreSliceBytes`）
- **UB 对齐**：按 UB 处理量对齐粒度（谓词 `ubAlignBytes`）对齐，确保向量指令效率
- **区分首/尾 block**：尾 block 数据量可能小于首 block，循环次数和 tail 大小不同

谓词定义见 [capability-contract.md](capability-contract.md)；切分算法见 [tiling.md](tiling.md)。

---

## 4 支持与不支持场景

- **支持**：shape 完全相同的逐元素算子；Add/Sub 累加链路的 FP16/BF16 升精度
- **暂未覆盖**：乘法/除法等其他运算的升精度分支（沿用原 dtype 直算分支）
- **不支持**：本 EleWise 范式**不包含 Broadcast 语义**。输入输出 shape 不完全相同，或存在跨元素依赖、复杂计算的，均不进入本范式，按其他命中范式处理；均未命中时，AscendC 回退 [通用方法论](../../general-methodology.md)，DSL 回退 [DSL 通用方法论](../../general-methodology-dsl.md)。

典型例子：Sin、Cos、Abs（一元）；Add、Sub、Mul（二元，Mul 走直算分支）。
