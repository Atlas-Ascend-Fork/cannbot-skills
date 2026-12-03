# 双流水编译机制链（Triton 源码 → NPUIR）

> 实证基线：CANN 9.1.0 bishengir-compile（Ascend950PR_9579 编译，950PR/9372 双机 trace 互证）；
> 源码检出：本地 bishengir 源码仓（行号以该检出为准；路径因环境而异）；
> 案例 kernel：`_w_trans_u64_kernel` 家族 7 变体（dump：`~/.triton/dump/{bBE3bgO5…,8_gsliuM8…,4iB2Qi6k…}/kernel.npuir.mlir`）。

## 0. 总览：双流水的四个成形关卡

```
Triton 源码
  │  ① 前端降级（convert-hfusion-to-vector / outline-vector-function）
  │     kernel 拆成若干 outlined vector function（vf），vf 内嵌 64/step 微 tile 循环
  │  ② hivm-auto-blockify-parallel-loop
  │     给 device entry 套块轮询循环 {autoblockify.subloop}（源码无循环也会造）
  │  ③ hivm-mark-multi-buffer → hivm-plan-memory → one-shot-bufferize
  │     打标 multi_buffer=N → 展开 N 份地址 → 缓冲成形
  │  ④ hivm-graph-sync-solver → hivm-enable-multi-buffer / hivm-lower-multi-buffer-counter
  │     依赖边求解 + EVENT_ID 着色 → set/wait_flag 插入 → 迭代计数取模轮换落地
  ▼
最终形态（含 set_ctrl / sync block）→ LLVM
```

**双流水能否形成 = 四关逐个过堂**：② 有可轮转的循环结构；③ 缓冲拿到 N 份独立地址；
④ 依赖边与 EVENT_ID 不把迭代串死。任一关失败，运行期重叠归零。

---

## ① 前端降级：`outline-vector-function`（HFusion）

**作用**：把 kernel 体内的张量 op 逐段 outline 成 `func @<kernel>_outlined_vf_N`
（`hivm.vector_function`），vf 内是 `scf.for 0→TILE step 64` 的微 tile 循环
（`vector.transfer_read/write`）。归约 op 在此降级为 `vector.multi_reduction` 循环。

**源码**（`HFusion/Transforms/OutlineVectorFunction.cpp`）：transform-dialect 驱动，
`outlineLoopsIntoVF`（:63）把打标循环段包成函数；`duplicateReusedValuesForInnerSCFForOp`
（:96）处理跨段值复用。

**双流水要点**：归约降级后落在哪个 vf、读哪个缓冲，决定 ④ 的依赖边形状；
归约的输入缓冲若非主数据缓冲，编译器会先生成 **UB→UB 拷贝**（实测每块 2 份拷贝）。

## ② `hivm-auto-blockify-parallel-loop`（造块循环）

**作用**：当逻辑 block 数 > 物理核数时，给 device entry 套一层块轮询循环
（`AutoBlockifyParallelLoop.cpp:394-421`）：

```cpp
// :394-407  循环三要素：下界=block_idx，上界=逻辑块数，步长=物理核数
Value physicalBlockNum = rewriter.create<arith::ConstantIntOp>(loc, kPhysicalBlockNum.value(), intBits);
Value upperBound = logicBlockNum;
if (auto blockifyAttr = funcOp->getAttr("auto_blockify_size"))   // 函数属性可控制分块
  blockifyNum = cast<IntegerAttr>(blockifyAttr).getInt();
auto blockID = rewriter.create<arith::TruncIOp>(loc, rewriter.getI32Type(), getBlockIdxOp);
auto forOp = rewriter.create<scf::ForOp>(loc, blockID, upperBound, physicalBlockNum);
forOp->setAttr(BlockifyLoopAttrName, unit);                      // :420 {autoblockify.subloop}
```

物理核数从 HACC target spec 读（AIV 取 `VECTOR_CORE_COUNT`，:106-112）；附带受限 LICM
（只提升该循环内不变的 GM→UB load）。**单发 kernel（源码无循环）也被包成这个块循环**——
后端层面的"迭代"由此而来；逻辑块数 ≤ 物理核数时退化为单次迭代包装。

**双流水要点**：这就是跨迭代重叠的载体循环；② 失败（非 device entry / 无
`get_block_idx`）则一切免谈。

## ③a `hivm-mark-multi-buffer`（打标：谁配多缓冲、配几份）

**作用**：在 alloc 的 `annotation::MarkOp` 上挂 `hivm.multi_buffer = N`。
**判定链**（`MarkMultiBuffer.cpp:432-490`，copy 类 op）：

```cpp
if (!copyLikeOp.hasPureBufferSemantics()) return failure();
// 一端 GM 一端片上：标片上侧；两端皆 GM 不标
if (getHIVMAddressSpace(src) != GM) return markBufferFunc(src);
...
// markBufferFunc 内部：
auto *allocOp = utils::tracebackMemRef(v).getDefiningOp();
if (!utils::isAllocLikeOp(allocOp)) return failure();     // 必须回溯到独立 alloc
if (isMarked(allocOp)) return failure();
if (!getParentLoop(allocOp->getResult(0))) return failure(); // alloc 必须在循环内
while (parentLoop) {                                      // 祖先循环只能是 for/while
  if (!isa<scf::ForOp, scf::WhileOp>(parentLoop)) return failure();
  ...
}
mark(allocOp, rewriter, multiBufferNum);                  // 深度 = 层级 mode.N
```

**深度可配（:580-640）**——这是源码级旋钮，不是写死的：

```cpp
mode.ub = 2;  mode.l1 = 2;  // 默认 2 代
mode.l0c = (limitAutoMultiBufferOfLocalBuffer == CUBE_NO_L0C) ? 1 : 2;  // L0C 默认单份
// 覆盖入口：--multibuffer-mode "[(ub,3),...]" / --ub-multi-buffer-num=3 /
//           --set-workspace-multibuffer（gm workspace 默认 4）
if (disableMultiBufferOnUB) mode.ub = 1;   // 溢出回退：整组空间关闭（枝5）
```

**退化单缓冲的触发点**：`enable-auto-multi-buffer=false`（**默认 false**，此时只跑
preload 标记）、disable-* 开关、N=1、alloc 不在 for/while 内、copy 两端皆 GM。

## ③b `hivm-plan-memory`（地址规划：多缓冲 = 实打实 N 倍空间）

**作用**：为每个 buffer 分配偏移；生命周期不重叠则复用同址。**多缓冲展开**
（`PlanMemory.cpp:1963-1983`）：

```cpp
// ExpandMultiBufferStorageEntry：mb=N 的 buffer 展开为 N 个等大 entry，各自独立分配
if (StorageEntryVec[i]->multiBufferNum > 1) {
  for (uint32_t j = 1; j < StorageEntryVec[i]->multiBufferNum; j++) {
    auto entry = std::make_unique<StorageEntry>();
    entry->bufInfo = StorageEntryVec[i]->bufInfo;            // 同尺寸
    StorageEntryVec[i]->otherBufferRelationEntries.push_back(entry.get());
    ...
  }
}
```

**复用判据**（:2638-2647）：地址区间重叠 ∧ 生命周期（allocTime/freeTime）相交 → 冲突；
不相交 → 同址复用（归约副本与装载缓冲"生命周期互补被压同址"的机制来源）。
**mb=1 视为单缓冲不展开**（:575-589）。**失败回退**（:3310-3339）：AIV 函数计划失败时
第 4 次尝试起**摘除全部非 preload 的 MultiBufferAttr**——退回单缓冲换编译成功。

**签名**：最终形态里 `hivm.hir.pointer_cast(addrA, addrB)` 双参 = 乒乓对；
单参 = 该缓冲未展开（单缓冲或未打标）。

## ④ `hivm-graph-sync-solver`（依赖边求解 + EVENT_ID 着色——双流水的生死簿）

**作用**：唯一插入 `hivm.hir.set_flag/wait_flag/pipe_barrier` 的地方。
三步走（`GraphSyncSolver.cpp:53-128`）：

```
SyncSolverIRTranslator   MLIR → 内部 Sync IR
   （关键手法：循环体复制成第一/第二迭代两份 occurrence 来暴露跨迭代冲突，
     SyncSolverIRTranslator.cpp:1114-1119）
SyncSolverV2             冲突检测 + 边求解
EventIdSolver            EVENT_ID 图着色
SyncSolverCodeGen        把 set/wait_flag 写回 MLIR（:936-983）
```

### 4-ⅰ 依赖边放置（SyncSolverV2）

- RAW/WAR/WAW 都触发，只跳过 READ×READ（`SyncSolverV2.cpp:635-638`）；
- 同 pipe → `pipe_barrier`；跨 pipe → set/wait 对；插边前 Dijkstra 查已有同步图去冗余
  （:229-263）；
- loop-carried（跨迭代）边：set 在循环体后段、wait 在前段；首/末迭代用 `scf.if` 包裹
  （`SyncSolverBase.cpp:2942-2954`）。

### 4-ⅱ EVENT_ID 分配（EventIdSolver.cpp，图着色）

每条边一个节点，**活跃区间相交的边不可共享 ID**；默认贪心从 ID0 起分（:399-446）。
**多 ID（轮换）只发给 loop-carried 后向边**（`SyncSolverBase.cpp:1074` 首行判
`isBackwardSync`），份数按缓冲代际数试探（:962-1026）。**拿不到多 ID 的后向边 →
强制单 ID → 跨迭代严格串行**——断流的源码级成因之一。

轮换补偿机制：`roundRobinEventIds`（默认开）下，连续 ≥4 个节点拿到相同 ID 序列时
按程序序轮转游标重着色（`EventIdSolver.cpp:448-509`）。上限：核内可用 7 个 ID
（8 减预留）；**着色失败 → 退化 `pipe_barrier<PIPE_ALL>` 全串行**（:2248-2260）。

### 4-ⅲ CodeGen 的轮换落地（SyncSolverCodeGen.cpp:412-566）

多 ID 边不生成静态 `EVENT_IDx`，而是生成**运行期计数器选择**：

```
event_id = select(loop_counter mod eventIdNum)   // IR 上的 %32 = select(奇偶, ID1, ID2)
```

——trace 里"同一 pc 的 WAIT_FLAG 跨迭代 FLAGID 交替"（pc 级乒乓判据）的编译期出处。

### 4-ⅳ 断流的两种源码级成因（sync solver 视角）

| 形态 | sync solver 行为 | 出处 |
|---|---|---|
| 块尾/循环内标量交接（归约→标量→GM） | 跨 pipe 前向边拿单 ID；标量消费点把迭代尾部焊死在发射流上 | 成因④ |
| store 插在两段计算之间 | 同键冲突对复用同一 EventIdNode（`memorizeSyncedPair`，:1288-1327）→ 恒定 ID；后段计算等本代 store 排空 | 成因①② |

## ⑤ `hivm-enable-multi-buffer` + `hivm-lower-multi-buffer-counter`（轮换落地）

**EnableMultiBuffer**（`EnableMultiBuffer.cpp:117-147`）：把带多地址的 pointer_cast
展开成 N 个独立 pointer_cast（提到函数入口），循环体内生成 **counter % N 的 select
地址轮换链**：

```cpp
Value modularIndex = createNestedIndexModular(builder, ptrCastOp_.getOperation(), factor);
Value selectedBuffer = newPtrCastOps[0];
for (unsigned i = 1; i < factor; ++i) {
  Value cond = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, modularIdx, iVal);
  selectedBuffer = builder.create<arith::SelectOp>(loc, ..., cond, newPtrCastOps[i], selectedBuffer);
}
ptrCastOp_.replaceAllUsesWith(selectedBuffer);
```

失效条件（:279-308）：单地址、GM 指针、父循环链含 for/while 以外的 LoopLike。

**LowerMultiBufferCounter**（136 行）：把迭代计数器抽象降级为函数入口
`memref.alloca`（零初始化）+ 体头 load + 体尾 addi/store——IR 里 `%25`（计数器）→
`%27 = cmpi eq %25, 1`（奇偶）→ `select` 选缓冲/EVENT_ID 的最终来源。

---

## 附：机制链一页速查

| 关卡 | pass | 成形产物 | grep 签名 | 断流形态 |
|---|---|---|---|---|
| ① 降级 | outline-vector-function 等 | outlined_vf + 微 tile 循环 | `outlined_vf` | 归约降级成独立 multi_reduction 循环且读数据 tile（附 UB 拷贝对） |
| ② 造循环 | hivm-auto-blockify-parallel-loop | `{autoblockify.subloop}` 块循环 | `autoblockify.subloop` | （总会造；块体内容决定后续） |
| ③a 打标 | hivm-mark-multi-buffer | `annotation.mark {hivm.multi_buffer=N}` | `hivm.multi_buffer` | 默认关（enable-auto=false）/ 深度默认 2 |
| ③b 地址 | hivm-plan-memory | N 份独立地址 或 同址复用 | `pointer_cast(A, B)` 双参 | 容量溢出→生命周期互补缓冲同址；计划失败→AIV 摘标记退化 |
| ④ 依赖边 | hivm-graph-sync-solver | set/wait_flag + EVENT_ID 着色 | `wait_flag` 的 ID：常量 vs `%变量` | 后向边拿不到多 ID → 跨迭代串行；同键边恒定 ID → 同代串行；着色失败 → barrier-all |
| ⑤ 轮换落地 | hivm-enable-multi-buffer / lower-multi-buffer-counter | `counter % N` select 轮换链 | `arith.select` 按奇偶选地址/ID | 无合法父循环 → 轮换不生效 |

> 运行态终审（重叠率/等待归因/空档分析）与源码预判规则另文；本文回答
> "编译器把这个 kernel 编成了什么流水结构，以及每个 pass 在里面做了什么"。

---

## 附录 A：MarkMultiBuffer / PlanMemory 详细源码笔记

源码位置：`bishengir/lib/Dialect/HIVM/Transforms/`（AscendNPU-IR）

---

## 1. AutoBlockifyParallelLoop（`AutoBlockifyParallelLoop.cpp`，457 行）

### 作用

输入：device entry 函数（`hacc::utils::isDeviceEntry`），入口 block 内带有 `annotation.mark` 标注的 **逻辑 block 数**（`kLogicalBlockNumAttr`）和一个 `hivm.get_block_idx`。当**逻辑 block 数 > 物理核数**时，pass 自动在 kernel 外面套一层 `scf.for` 循环：每个物理核（由 `block_idx` 决定起始值）以物理核数为步长遍历逻辑 block，把"一核一 block"改造成"一核多 block 轮询"。此外还附带一个**受限版 LICM**：把 blockify 循环内不变的 `hivm.load`（GM→UB 的纯 buffer load）及其依赖闭包提升出循环，使多次 block 迭代共享同一份搬运结果。

### 关键源码摘录

**Pass 意图注释（文件:60-66）**：

```cpp
60: /// This pass will add a loop over the blocks when the logical block num is
61: /// larger than physical one.
62: ///
63: /// for outer from 0,...,ceildiv(logical_block_dim,physical_block_dim)
64: /// 	 for inner from 0,...,physical_block_dim  <- get as block.idx
65: ///    use(min(outer*physical_block_dim + inner, logical_block_dim))
```

**物理核数推导（文件:89-113）**——从 HACC 的 NPU target spec 取 `VECTOR_CORE_COUNT`（AIV 或 cube==0 的 MIX）或 `CUBE_CORE_COUNT`（AIC）：

```cpp
106:   auto aPhysicalBlockNum = oneVectorCorePerBlock
107:                                ? specInterface.getSpecForIdentifierEnum(
108:                                      hacc::DeviceSpec::VECTOR_CORE_COUNT)
109:                                : specInterface.getSpecForIdentifierEnum(
110:                                      hacc::DeviceSpec::CUBE_CORE_COUNT);
111:   IntegerAttr castedAttr = cast<IntegerAttr>(aPhysicalBlockNum.getValue());
112:   int kPhysicalBlockNum = castedAttr.getValue().getSExtValue();
```

**造循环 + `{autoblockify.subloop}` 标记（文件:394-421）**——循环下界是截成 i32 的 `block_idx`、上界是逻辑 block 数（有 `auto_blockify_size` attr 时先 ceil-div）、步长是物理核数；循环体是入口 block 里除 mark/get_block_idx 及逻辑 block 数生产链之外的全部 op；最后打上 `autoblockify.subloop` UnitAttr：

```cpp
394:   Value physicalBlockNum = rewriter.create<arith::ConstantIntOp>(
395:       loc, kPhysicalBlockNum.value(), intBits);
396:   Value upperBound = logicBlockNum;
397:   int blockifyNum = 1;
398:   if (auto blockifyAttr = funcOp->getAttr("auto_blockify_size"))
399:     blockifyNum = cast<IntegerAttr>(blockifyAttr).getInt();
...
402:   if (blockifyNum > 1)
403:     upperBound =
404:         rewriter.create<arith::CeilDivSIOp>(loc, upperBound, blockifyV2);
405:   auto blockID = rewriter.create<arith::TruncIOp>(loc, rewriter.getI32Type(),
406:                                                   getBlockIdxOp);
407:   auto forOp =
408:       rewriter.create<scf::ForOp>(loc, blockID, upperBound, physicalBlockNum);
...
419:   auto unit = UnitAttr::get(forOp->getContext());
420:   forOp->setAttr(BlockifyLoopAttrName, unit);  // "autoblockify.subloop"
```

**block_idx 用户的改写（文件:346-357）**——原 `get_block_idx` 的用户改用 `iv * blockifyNum`（`blockifyV2`），即逻辑 block id = 循环变量 × 分块因子：

```cpp
353:   auto mulOp = rewriter.create<arith::MulIOp>(loc, iv, blockifyV2);
354:   auto castedMulOp =
355:       rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), mulOp);
356:   rewriter.replaceAllUsesExcept(getBlockIdxOp, castedMulOp, castedBlockID);
```

**单发 kernel 的形态**：pass 无差别地为每个 device entry 造这层循环（只要找到 logical block num mark 和 get_block_idx）。若源码没有循环（单发 kernel，逻辑 block 数 ≤ 物理核数），生成的循环上界 ≤ block_idx+物理步长，即**每个核恰好执行一次迭代**——循环退化为一层"恒等包装"，kernel 形态为 `scf.for %iv = block_idx to logical_block_num step physical_block_num { ... }`，迭代一次即退出。若没有 `hivm.get_block_idx`（文件:384-386 `if (!getBlockIdxOp) return success();`），pass 直接不动。

**受限 LICM（文件:229-313，节选 303-312）**——只对带 `autoblockify.subloop` 的循环做（文件:444-452），检查源/目的 buffer 在循环体内无别名写后整体前移：

```cpp
305:   if (hasAliasingWrite(loop, source, aliasState, aliasAnalysis, movedOps) ||
306:       hasAliasingWrite(loop, destination, aliasState, aliasAnalysis, movedOps))
307:     return false;
309:   Operation *beforeLoop = loop.getOperation();
310:   for (Operation *op : movedOps)
311:     op->moveBefore(beforeLoop);
```

---

## 2. EnableMultiBuffer（`EnableMultiBuffer.cpp`，405 行）

### 作用

输入：device 函数内被 `annotation.mark {hivm.multi_buffer = N}` 标注、且带多个地址（addrs）的 `hivm.hir.pointer_cast`（即多缓冲标记的本地 buffer 视图）。输出：把**单个** pointer_cast 展开成 **N 个**物理 buffer（每个 addr 一个 pointer_cast，提到函数入口），并在循环体内生成**按迭代计数取模选择 buffer 地址**的逻辑（`counter % factor` + N 路 `arith.select` 链），从而消除相邻迭代对同一临时 buffer 的依赖，实现流水多缓冲。GM 指针和多缓冲数 <2 时跳过。

### 关键源码摘录

**变换前后的 IR 示例（文件:67-91）**——注意示例是 alloca counter 统一形式：

```cpp
70:   /// scf.for %iv = %c0 to %c16 step %c4 {
71:   ///   %0 = hivm.hir.pointer_cast(addr1, addr2) [] : memref<4x128xf32>
72:   ///   annotation.mark %0 {hivm.multi_buffer = 2 : i32}
73:   ///   "some_use"(%0) : (memref<4x128xf32>) -> ()
74:   /// }
76:   /// into (unified alloca-based counter, see MultiBufferLoopAdapter):
77:   /// ```
78:   /// %counter = memref.alloca() : memref<1xi64>
79:   /// memref.store %c0_i64, %counter[%c0]
80:   /// %0 = hivm.hir.pointer_cast(addr1) [] : memref<4x128xf32>
81:   /// %1 = hivm.hir.pointer_cast(addr2) [] : memref<4x128xf32>
82:   /// scf.for %iv = %c0 to %c16 step %c4 {
83:   ///   %loaded = memref.load %counter[%c0] : memref<1xi64>
84:   ///   %idx    = arith.remui %loaded, %c2_i64 : i64
85:   ///   %cond   = arith.cmpi eq, %idx, %c1_i64 : i64
86:   ///   %sel    = arith.select %cond, %1, %0 : memref<4x128xf32>
...
88:   ///   %next   = arith.addi %loaded, %c1_i64 : i64
89:   ///   memref.store %next, %counter[%c0]
```

**多缓冲"代"的实例化——每代一个 pointer_cast（文件:103-110, 191-215）**：`factor = 新 pointer_cast 个数 = addrs 个数`，每个 addr 在函数入口生成一个独立 pointer_cast 并复制原 mark 属性：

```cpp
103:     auto newPtrCastOps = createPtrCastOps(builder);
104:     // Multi-buffer factor = number of physical buffers (one per addr)
105:     const unsigned factor = newPtrCastOps.size();
106:     if (factor < 2) {
107:       LLVM_DEBUG(DBGS() << "multi-buffer factor < 2, skip\n");
108:       return failure();
109:     }
```

**按迭代奇偶（取模）选择地址的 N 路 select 链（文件:117-147）**：

```cpp
117:     Value modularIndex =
118:         createNestedIndexModular(builder, ptrCastOp_.getOperation(), factor);
...
123:     Value modularIdx =
124:         builder.create<arith::IndexCastOp>(loc, idxType, modularIndex);
126:     // Build N-way selection:
127:     //   selected = buf0;
128:     //   for i in 1..factor-1:
129:     //     if (idx == i) selected = bufi else keep previous
130:     Value selectedBuffer = newPtrCastOps[0];
131:     for (unsigned i = 1; i < factor; ++i) {
...
139:       Value cond = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
140:                                                  modularIdx, iVal);
141:       selectedBuffer = builder.create<arith::SelectOp>(
142:           loc, ptrCastOp_.getType(), cond, newPtrCastOps[i], selectedBuffer);
143:     }
145:     ptrCastOp_.replaceAllUsesWith(selectedBuffer);
```

> 明确回答：**是**，multi_buffer 标记落地为按迭代计数取模的 `arith.select` 地址轮换（`createNestedIndexModular` 产生 `counter % factor`，定义在 `MultiBufferLoopAdapter` 工具中）；"代"（generations）就是 addrs 数量个独立 pointer_cast。

**轮换不生效的条件（文件:279-308）**：

```cpp
281:     if (op.getAddrs().size() <= 1 || util::isGMPointerCastOp(op)) {
282:       return failure();
283:     }
...
293:       if (!isa_and_nonnull<scf::ForOp>(parentLoop)) {
...
301:     while (loopOp) {
302:       // scf.for and scf.while are both supported ...; other LoopLike ops bail out.
303:       if (!isa<scf::ForOp, scf::WhileOp>(loopOp))
304:         return failure();
```

---

## 3. LowerMultiBufferCounter（`LowerMultiBufferCounter.cpp`，136 行）

### 作用

输入：函数内的 `hivm.multi_buffer_counter` op（EnableMultiBuffer / MultiBufferLoopAdapter 生成的逻辑"第几次迭代"计数器抽象）。输出：把该抽象计数器降级为具体实现——函数入口一个 `memref.alloca memref<1xi64>`（零初始化），循环体头部 `memref.load` 取当前计数，循环体尾部（terminator 前）`arith.addi +1` 并 `memref.store` 写回。同一 block 内的多个 counter op 共享同一个 alloca（去重）。**注意：本 pass 本身不直接生成 EVENT_ID/旗语，它产出的是 alloca+load/store 形态的标量计数器**；该计数随后被上游的 `remui %loaded, %factor` 取模，驱动 EnableMultiBuffer 生成的 `arith.select` 在 buf0/buf1（即 ID1/ID2 两"代"）之间轮换——EVENT_ID 级别的旗语轮换发生在更靠后的 buffer 同步 lowering 中，不在本文件。

### 关键源码摘录

**alloca 创建 + 零初始化（文件:89-102）**：

```cpp
90:     rewriter.setInsertionPointToStart(&funcOp.getBody().front());
91:     auto alloca = rewriter.create<memref::AllocaOp>(counterOp.getLoc(), memTy);
93:     Value zero = rewriter.create<arith::ConstantIntOp>(
94:         counterOp.getLoc(), /*value=*/0, i64Ty);
...
101:     rewriter.create<memref::StoreOp>(counterOp.getLoc(), zero,
102:                                      alloca.getResult(), ValueRange{initIdx});
```

**体头 load 替换 counter op + 体尾自增写回（文件:104-130）**：

```cpp
105:     rewriter.setInsertionPoint(counterOp);
...
108:     auto load = rewriter.create<memref::LoadOp>(
109:         counterOp.getLoc(), alloca.getResult(), ValueRange{loadIdx});
110:     Value counterVal = load.getResult();
112:     // Body-tail increment/store keeps the counter monotonically increasing.
113:     Operation *terminator = body->getTerminator();
...
122:     Value next =
123:         rewriter.create<arith::AddIOp>(terminator->getLoc(), counterVal, one);
...
126:     rewriter.create<memref::StoreOp>(terminator->getLoc(), next,
127:                                      alloca.getResult(), ValueRange{storeIdx});
129:     loweredCounter.try_emplace(body, counterVal);
130:     rewriter.replaceOp(counterOp, counterVal);
```

**合法性约束（文件:63-72）**：counter 必须在 `scf.for` 或 `scf.while` 内，否则 pass failure：

```cpp
66:     if (!isa_and_nonnull<scf::ForOp, scf::WhileOp>(
67:             loop ? loop.getOperation() : nullptr)) {
68:       counterOp.emitError("multi-buffer counter must be inside scf.for or "
69:                           "scf.while");
```

---

## 关键发现

1. **轮换深度（代际数）由什么决定、是否可配**
   - 多缓冲的"代"数 = `hivm.hir.pointer_cast` 携带的 **addrs 个数**（`EnableMultiBuffer.cpp:104-105`：`factor = newPtrCastOps.size()`），由上游在生成 pointer_cast 时按 `hivm.multi_buffer = N` 标记写入的地址个数决定——即**由 `hivm.multi_buffer` 属性值间接决定**（标记 N → N 个 addr → N 个物理 buffer → N 路 select）。本 pass 内不可配，只读 addrs；factor < 2 直接跳过（`:106-109`）。
   - AutoBlockify 的分块因子由函数属性 `auto_blockify_size` 决定（`AutoBlockifyParallelLoop.cpp:398-404`），默认 1（不切分上界）；物理核数从 HACC target spec（`VECTOR_CORE_COUNT`/`CUBE_CORE_COUNT`）读取，不可在 pass 内配。

2. **轮换/变换不生效的条件**
   - EnableMultiBuffer：① addrs ≤ 1（单缓冲）；② 是 GM pointer_cast（`util::isGMPointerCastOp`）；③ 不在任何循环内且无法通过向 iter_arg 插入 `hivm.copy` 补救（父循环非 `scf.for`）；④ 祖先循环链上出现 `scf.for`/`scf.while` 以外的 LoopLike op；⑤ addr 不是 `arith.constant`（`isPtrAddrsConstantIntOp` 断言）；⑥ host 函数直接跳过（`:393`）。
   - LowerMultiBufferCounter：counter 不在 `scf.for`/`scf.while` 内 → 整个 pass signalPassFailure。
   - AutoBlockifyParallelLoop：非 device entry、找不到 logical block num mark、无法推导物理核数（AIC_OR_AIV 混合类型或缺 spec）→ 报错或不动；无 `get_block_idx` → 静默不处理。受限 LICM 不生效条件：load 非纯 buffer 语义、源/目的显式标了非 GM/GM 的 address space、目的 alloc 不在循环体本 block、存在别名写或不可证明无副作用的 op。
   - 单发 kernel（无源码循环）经 AutoBlockify 后被包成 `scf.for block_idx to logical_block_num step physical_block_num` 的**单次迭代循环**；由于多缓冲要求 pointer_cast 在循环内，单发 kernel 若没有显式循环，多缓冲轮换无从依附（EnableMultiBuffer 在无父循环时尝试用 iter_arg copy 补救，但 kernel 顶层没有 scf.for 时直接 failure）。

---

## 附录 B：GraphSyncSolver / EVENT_ID 着色详细源码笔记

源码目录：bishengir 源码仓 `lib/Dialect/HIVM/Transforms/GraphSyncSolver/`（本地检出）
（下文的 `文件:行号` 均相对该目录或仓库根，均为源码实际行号。）

---

## 1. 总览：Pass 输入/输出与流水线位置

### 1.1 GraphSyncSolver.cpp —— pass 入口（133 行）

- Pass 名 `hivm-graph-sync-solver`，作用于 `func::FuncOp`，定义在 `GraphSyncSolver.cpp:43-50`。
- **跳过条件**（`GraphSyncSolver.cpp:66-72`）：host 函数（`hacc::utils::isHost`）与带 `hivm::VectorFunctionAttr` 的函数直接 return，不插同步。
- **架构判别**（`GraphSyncSolver.cpp:74-77`）：`isMemBasedArch` / `isRegBasedArch` 互斥断言，决定后续同步策略（reg-based 架构上 PIPE_V 同 pipe 冲突不插 barrier，见 SyncSolverBase.cpp:2407-2411）。
- **处理流水线**（`GraphSyncSolver.cpp:89-117`）三步：
  1. `IRTranslator(funcOp, options)`：把 MLIR 翻译成内部 Sync IR（OperationBase 树：Scope/Loop/Condition/RWOperation/PlaceHolder），**Loop 体会被复制成"第一迭代 + 第二迭代"两份 occurrence**（`SyncSolverIRTranslator.cpp:1114-1119`：先按 `isUseless=false` 建一遍 body，`loopSplitIndex` 记录分割点，再按 `isUseless=true` 建第二遍）。
  2. `createSolver(...)` 按 `solverVersion` 选 V1/V2（`SyncSolverBase.cpp:63-74`），**默认 v2**（`include/.../Passes.td:419-420`：`solver-version` default `"v2"`）。`solver->solve()` 求出所有 ConflictPair 并完成 EVENT_ID 着色。
  3. `CodeGenerator(std::move(solver)).generateResultOps()`：**set_flag/wait_flag/pipe_barrier 在这一步才真正插进 MLIR IR**（`SyncSolverCodeGen.cpp:936-983`）。
- **结论：set_flag/wait_flag 不是在 solver 里插入的**。Solver 只产出 `syncMapBefore`/`syncMapAfter`（op → 待插同步列表），CodeGen 逐 op 在目标 op 前（syncMapBefore）或后（syncMapAfter，逆序）插入 `hivm::SetFlagOp` / `hivm::WaitFlagOp` / `hivm::PipeBarrierOp`（`SyncSolverCodeGen.cpp:950-973`）。

### 1.2 solve() 主流程

`SyncSolverBase.cpp:3181-3201`：先试带全部优化的 `runSolver()`，失败则依次关闭 opts1/opts2 重试；都失败则 `report_fatal_error`。自定义宏 event-id 冲突在 solve 前后各检查一次（`GraphSyncSolver.cpp:103-114`）。

---

## 2. EVENT_ID 分配逻辑（EventIdSolver.cpp 重点摘录）

### 2.1 模型：图着色

- 每条需要 set/wait 的依赖边（ConflictPair）对应一个 `EventIdNode`；一个节点可申请 `eventIdNum` 个连续 ID（多缓冲时 >1）。创建节点时默认持有 `{0..eventIdNum-1}`（`EventIdSolver.cpp:193-207`，`std::iota` 于 204 行）。
- 两条边的活跃区间在时间上**相交**（`checkIntersect`）则在两节点间加无向边，表示**不能共享 ID**（`EventIdSolver.cpp:97-119` `addEdge`；相交检测见 `SyncSolverV2.cpp:367-392` `getIntersectingEventIdNodes`）。
- **共享同一 EVENT_ID 的条件**：两节点间**没有冲突边**（活跃区间不相交），着色器就会尽量给它们同一个最小可用 ID——这是默认贪心策略的自然结果，不是显式规则。
- **显式共享**：同一 `(backwardSyncLoopOp, op1, op2, setPipe, waitPipe)` 键的冲突对已同步过，则直接复用旧节点 → 必然同 ID（`SyncSolverBase.cpp:1288-1318` `getOldEventIdNodeIfExists`/`memorizeSyncedPair`，调用点 `SyncSolverBase.cpp:2226-2231`）。

### 2.2 默认着色算法 calcDefaultEventIds（EventIdSolver.cpp:399-446）

```cpp
// EventIdSolver.cpp:413-418  节点价值 = 邻接边权和 + 自身需求
int64_t curNodeValue = sumAdjListSizes[node.get()] + node->eventIdNum;
```

- 按价值**升序**剥离节点（类似 Chaitin 简化），再**逆序**（价值大的先着色）逐个分配（`EventIdSolver.cpp:420-443`）。
- `getChosenEventIds`（`EventIdSolver.cpp:251-312`）：普通节点**从 0 向上**挑未被邻接节点占用的最小 ID（265-278 行）；`reversePriority` 节点**从 `eventIdsNumMax-1` 向下**挑（279-302 行）。
- `reversePriority=true` 只给"同层循环内后向依赖"（intra-loop backward，occ1/occ2 的父循环都是 LCA 循环）——`SyncSolverBase.cpp:2233-2245`。效果：**后向（loop-carried）边倾向拿高编号 ID，前向边拿低编号 ID**，天然分隔两类同步。

### 2.3 "按迭代轮换"逻辑：round-robin（重要）

存在，但**不是逐缓冲代际轮换**，而是针对"恒定 ID 全串行"的补救：

```cpp
// EventIdSolver.cpp:392-397
void EventIdSolver::calcEventIds() {
  calcDefaultEventIds();
  if (roundRobinEventIds && hasRepeatedEventIdSequence()) {
    calcRoundRobinEventIds();
  }
}
```

- 触发条件 `hasRepeatedEventIdSequence`（`EventIdSolver.cpp:448-481`）：按 `(startIndex, endIndex)` 排序后，**连续 ≥4 个节点**（`minRepeatedNodeCount = 4`，449 行）拿到完全相同的 ID 序列 → 认为默认着色把所有同类边压到了同一个 ID（全串行风险），改用 round-robin 重着色。
- `calcRoundRobinEventIds`（`EventIdSolver.cpp:483-509`）：按程序序遍历节点，从全局旋转游标 `nextEventId` 开始分配，分完推进 `nextEventId = (last+1) % eventIdsNumMax`（361 行）——**这就是"按出现顺序在 ID 空间上轮转"，效果上等价于按缓冲代际/迭代轮换 ID**。
- 开关：pass 选项 `round-robin-event-ids`，**默认 true**（`include/.../Passes.td:452-455`），仅在 mem-based 架构重试路径生效。
- 另有用户钉 ID 机制：ConflictPair 带 `pinnedEventId` 且 `eventIdNum==1` 时强制用指定 ID（`EventIdSolver.cpp:253-257`、`316-320`）。

### 2.4 ID 数量上限

- 每对 `(pipeSrc, pipeDst)` 一个独立 EventIdSolver，上限由 `getHWAvailableEventIdNum` 决定（`Utility.cpp:305-340`）：
  - 核内：`INTRA_CORE_EVENT_ID_NUM = 8`（`Utility.h:38`），减去 `reservedIntraCoreEventIdNum = 0`（`Utility.h:47`），再对 S→V/MTE2/MTE3、V→S/MTE2/MTE3、M↔FIX、MTE2→S/V、MTE3→S 等 pipe 对各**预留 1 个**（`Utility.cpp:308-320`）→ 这些 pipe 对实际可用 **7 个**。
  - 跨核：`CROSS_CORE_EVENT_ID_NUM = 16`，预留 2 个 → **14 个**（`Utility.h:39,46`；`Utility.cpp:328-331`）。
- IR 层的 `EventAttr` 枚举只有 `EVENT_ID0..EVENT_ID7`（`HIVMAttrs.td:581-599`），>7 的 ID 只能以动态 i64 值形式传入（多缓冲 select 路径）。
- **着色失败（不可染）**：`isColorable()` false → 该冲突对退化为在 wait 点前插 `pipe_barrier<PIPE_ALL>`（全串行屏障），并回滚本次动作（`SyncSolverBase.cpp:2248-2260` `checkColorable`）。`shrinkEventIdMaxToEventIdNum`（`EventIdSolver.cpp:50-58`）可把上限收缩到实际用量后再着色。

### 2.5 多缓冲 eventIdNum 的确定（SyncSolverBase.cpp）

- 只有**后向（loop-carried）冲突**才可能拿多 ID：`checkMultiBufferEventIdInfo` 第一行就是 `if (!isBackwardSync(occ1, occ2)) return {};`（`SyncSolverBase.cpp:1070-1075`）。
- 缓冲代际数 `getMultiBufferEventIdNum`（`SyncSolverBase.cpp:962-1026`）：取冲突 memInfo 尺寸的 lcm 与最小写尺寸，从 `minWriteSize` 递减试探，直到把地址按"代际轮换"平移 `eventIdNum` 后 RW/WR/WW 三种冲突都消失——**eventIdNum 即缓冲区份数**。
- 条件不满足（非同 buffer scope、set/wait 不在同一 multibuffer 循环下、`eventIdNum>2` 时中间隔着 Condition 等）则回落单 ID（`SyncSolverBase.cpp:1029-1068`）。
- CV 流水线/预加载有独立的 eventIdNum 推导：`checkCVPipeliningEventIdInfo`（`SyncSolverBase.cpp:1090-1152`，= multibufferUnrollNum，静态 trip count 时取 min）与 `checkCVPreloadingEventIdInfo`（`SyncSolverBase.cpp:1153-1248`，= preloadDiff+1）。
- 非后向 pair 或非 CV 情形一律 `EventIdInfo(1)`（`SyncSolverBase.cpp:1271-1283`、`2204-2206` 附近 `keepMultiEventId` 判断）。

---

## 3. 依赖边放置规则（SyncSolverV2.cpp / SyncSolverBase.cpp）

### 3.1 哪些依赖生成 wait_flag

- `handleConflict`（`SyncSolverV2.cpp:394-418`）：
  - **同 pipe**（`corePipeSrc == corePipeDst`）→ `handleBarrierConflict`：在 wait 点前插 `PipeBarrierOp`（`SyncSolverBase.cpp:2389-2430`）。例外：PIPE_S 同 pipe 直接不同步（标量 pipe 顺序执行，`SyncSolverBase.cpp:2404-2406`）；reg-based 架构上 PIPE_V 同 pipe 也跳过（2407-2411）；PIPE_M 同 pipe 置 isUseless。
  - **跨 pipe** → `handleSetWaitConflict` 生成 set_flag/wait_flag 对（`SyncSolverV2.cpp:415-417` → `SyncSolverBase.cpp:2093-`）。
  - 中间还检查 unit-flag 模式（`SyncSolverV2.cpp:411-414`）。
- **RAW/WAR/WAW 都会触发**：冲突枚举时仅跳过 READ×READ（`SyncSolverV2.cpp:635-638` `if (memoryEffect1 == READ && memoryEffect2 == READ) continue;`），其余三种组合进入 `getMemoryConflicts`。
- **去冗余**：插边前用 Dijkstra 在已有同步图上查是否已被同步覆盖（`SyncSolverV2.cpp:229-263` `checkGraphConflict`）：区间内有 barrier-all 或同 pipe barrier → 跳过（248-256 行）；否则 `runDijkstra` 求 set→wait 的最短"距离"，不可达或越界才真正冲突（258-262 行）。
- 先决过滤：`checkImpossibleOccPair`（不可能同时执行的 if 分支对）、`checkAlreadySynced`（`SyncSolverBase.cpp:464-492`：外层非 parallel 循环已保证顺序）、`checkSkipParallelLoop` 等（`SyncSolverV2.cpp:434-443`）。

### 3.2 循环迭代间（loop-carried）依赖的表达

- **IR 翻译阶段双份展开**：Loop 的 occurrence 有 2N 个 child（前一半=第一迭代，后一半=第二迭代，`Utility.h:273-287` `getLoopFirstIterOccs/getLoopSecondIterOccs`），第二遍标记 `isUseless=true`（`SyncSolverIRTranslator.cpp:1114-1119`）。
- **次序生成**（`SyncSolverV2.cpp:813-853` `generateProcessingOrders(Loop*)`）：
  - 第一迭代内部两两（819-823 行）；
  - 第二迭代内部两两但 `isUseless=true`（824-828 行，仅为占位/检查）；
  - **跨迭代**：对第二迭代的每个 op，与第一迭代的所有 op（含**同一个 op 自身**）配对（829-852 行；同 op 在 846 行 `generateProcessingOrders(occ1, occ2, ...)`）——第 i 迭代写、第 i+1 迭代读同一缓冲的 WAR/RAW 由此被发现。
- **后向判定**：`isBackwardSync` = 生产者 preOrderIndex ≥ 消费者，或 occurrence 与 op 的 LCA 层次不一致（`SyncSolverBase.cpp:113-122`）。
- **后向边的放置**（`handleSetWaitConflict`，`SyncSolverBase.cpp:2160-2200`）：
  - 找到 LCA 循环 `parentLCALoopOcc`；`moveBackwardSyncPairsToOutmostLoop` 时可提到最外层循环（2168-2174 行）；
  - `isSetWaitBackwardPair` 时记录 `backwardSyncLoopOp/backwardSyncLoopOcc`（2185-2187 行）——**set 插在循环体后段、wait 插在循环体前段（或经 merge 后 set 在 loop 前、wait 在 loop 后，见 3.3）**，靠 EVENT flag 的跨迭代语义实现"第 i 迭代 set → 第 i+1 迭代 wait"；
  - 为保持 ID 活跃区间正确，插入额外的 useless 冲突对覆盖循环头/尾及整个循环外（`SyncSolverBase.cpp:2298-2346`：`isOccBackwardPair` 但 set/wait 落在首/末迭代时在另一迭代补影子对；多 ID 后向边在 loop 前后 PlaceHolder 间补一条占住全部 ID）。
- **首末迭代特判**：`setOnLastIterOnly` / `waitOnFirstIterOnly`（mmad L0 优化，`SyncSolverBase.cpp:1833/1842`）→ CodeGen 用 `scf.if(最后迭代)` 包 set、`scf.if(第一迭代)` 包 wait（`SyncSolverCodeGen.cpp:251-264`、`304-315`，断言父循环必须是 `scf.for`）。

### 3.3 后向边的合并（mergeBackwardSyncPairs）

- `getBeforeAfterSyncMaps`（`SyncSolverBase.cpp:2844-2958`）：非 isUseless 的冲突对逐条生成 set/wait 放入 `syncMapAfter[setOp]` / `syncMapBefore[waitOp]`（2902-2903 行）；随后 `mergeBackwardSyncPairs` 把同 `(scope, pipeSrc, pipeDst)` 的后向边合并——**set_flag(allAtOnce) 插到循环 scope 之前，wait_flag(allAtOnce) 插到循环 scope 之后**（2942-2954 行：`syncMapBefore[scopeOp].push_back(setOp)`、`syncMapAfter[scopeOp].push_front(waitOp)`），一次携带全部 eventIds。

---

## 4. set_flag / wait_flag 代码生成（SyncSolverCodeGen.cpp）

- **入口** `generateResultOps`（`SyncSolverCodeGen.cpp:936-983`）：先处理 syncMapBefore（正序），再 syncMapAfter（逆序，963-973 行保证多同步时相对次序正确）；intra-core 模式追加 mmad 同步参数、PIPE_M→MTE1 外层后向对（用 EVENT_ID0/1，803-831 行）与 return 前 `pipe_barrier<PIPE_ALL>`（923-933 行）。
- `insertSetFlagOp`（230-278 行）/`insertWaitFlagOp`（281-329 行）：
  - **多缓冲**（`!allAtOnce && eventIds.size() > 1`）：不为每个 ID 生成静态 op，而是生成一个**运行时选择的 i64**（`getMultiBufferSelectOp`）作为 `SetFlagOp`/`WaitFlagOp` 的 buffer-selected 操作数（267-271、318-322 行）——此时 EventAttr 为空，ID 由运行时值决定。
  - **单 ID 或 allAtOnce**：对每个 eventId 生成一条带静态 `EventAttr<EVENT_IDx>` 的 op（272-277、323-328 行）。
- **多缓冲 select 的生成**（`SyncSolverCodeGen.cpp:412-566`）：
  - `getNestedIndexModular`：生成 `(嵌套循环迭代计数) mod eventIdNum` 的计数器（可带 preloadOffset 相位偏移，425-442 行）；
  - 2 个 ID：`select(i1(counter), id0, id1)`（530-545 行）；N 个 ID：`cmpEq+select` 链（546-563 行）；
  - **ID 连续时**（`getMultiBufferSelectOpConsecutive`，446-491 行）直接 `counter + eventIds[0]`。
  - 即"按迭代轮换"最终在 IR 上体现为 **event_id = f(loop_index mod 缓冲份数)**。
- **放置点解析** `setProperInsertionPoint`（48-131 行）：函数级、PlaceHolder（if 空 else 分支会自动补 else block，79-90 行）、before/after 锚点三种情形。

---

## 5. 关键发现：什么导致"恒定 ID / 全串行"

1. **同键冲突对复用同一节点**（`SyncSolverBase.cpp:1288-1327` + 调用点 2226-2231）：同一循环内同一对 op 的多条边共享一个 EventIdNode → 全部同一 EVENT_ID。这是设计使然（同一缓冲的重复依赖只需一个 flag），但若同一缓冲被多个 op 复用且互相干扰区间都不重叠，贪心着色也会把它们的边全压到 ID0——**缓冲复用得越厉害，越容易恒定 ID**。
2. **默认贪心从 0 起分**（`EventIdSolver.cpp:265-278`）：不相交的边全部拿最小可用 ID。只有当**连续 ≥4 个节点拿到相同 ID 序列**时才触发 round-robin 重着色（`EventIdSolver.cpp:448-481`，阈值 `minRepeatedNodeCount=4`）；3 条及以下同类边串行不会被轮换机制救。
3. **多缓冲降级单 ID 的路径**：
   - 冲突不是后向（loop-carried）→ 直接 `EventIdInfo(1)`（`SyncSolverBase.cpp:1074`）；
   - set/wait 不都在同一 multibuffer 循环下（`SyncSolverBase.cpp:1056-1062`）、`eventIdNum>2` 且被 Condition 隔开（1044-1052 行）→ 放弃多 ID；
   - 非 CV 的 `isInnerBackwardPair` 且该 pipe 对在 `disabledMultiEventIdPairs` 里 → 强制单 ID（`SyncSolverBase.cpp:2200-2206`）。
   单 ID 后向边意味着第 i 迭代的 set 和第 i+1 迭代的 wait 用同一个 flag → **跨迭代严格串行，双流水失效**。
4. **归约/标量消费在循环体内**：标量 pipe（PIPE_S）同 pipe 冲突不插任何同步（`SyncSolverBase.cpp:2404-2406`），靠 pipe 内顺序；但 S↔V、S↔MTE2/3 的跨 pipe 边所在 pipe 对被预留 1 个 ID（`Utility.cpp:308-320`）且这类边多为前向短边——若归约结果在循环体内被消费（跨 pipe RAW），该边按普通前向边处理，**不会获得多缓冲 ID**，等待点会卡在前一迭代的 set 上，形成事实上的迭代间串行链。
5. **着色失败的硬兜底**：任何时刻 `isColorable()` 为 false → 该冲突直接变成 `pipe_barrier<PIPE_ALL>`（`SyncSolverBase.cpp:2253-2257`）——这是最极端的全串行，整段 kernel 所有 pipe 停齐。
6. **多缓冲 sync 运行时选择的副作用**：`getMultiBufferSelectOp` 以 `(loop, offset)` 为键缓存（`SyncSolverCodeGen.cpp:471-476、516-519`），同一循环同一 offset 的不同边共享同一 counter，但各自携带自己的 eventIds 列表；若两条边的 eventIds 不同则生成多条 select——ID 列表本身仍由着色阶段的全局冲突图决定，交叉干扰多时会被迫分到不同 ID 段，缓冲份数实际受 `eventIdsNumMax`（核内 8、预留后 7）限制。
