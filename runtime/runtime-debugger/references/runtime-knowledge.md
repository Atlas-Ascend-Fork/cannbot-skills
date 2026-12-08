# Runtime 运行时知识参考

> Runtime运行时层诊断知识。代码仓路径从 config/code_paths.json 读取。

## ACL错误码前缀

| 前缀 | 类型 | 典型错误 |
|------|------|---------|
| 107xxx | 参数类 | 参数无效/设备ID无效/上下文为空 |
| 207xxx | 资源类 | 内存分配失败/OOM/资源不足 |
| 507xxx | 内部错误 | LOST_HEARTBEAT/AICORE_TIMEOUT/INTERNAL_ERROR |

## 结构化错误码

| 错误码 | 含义 |
|--------|------|
| EE1002 | Stream同步超时 |
| EE1003 | OP Kernel加载失败 |
| EE1004 | 模型执行失败 |

## 常见故障模式

1. **Stream同步超时**: 算子执行挂死 → 检查AI Core Error/算子kernel
2. **设备心跳丢失**: Device lost heartbeat → 检查DRV硬件状态/设备offline
3. **OOM**: HBM内存不足 → 减小batch size/检查内存泄漏
4. **库加载失败**: dlopen失败/SO路径错误 → 检查LD_LIBRARY_PATH/OPP安装
5. **跨流保序**: args copy/WQE ordering/cross stream → Runtime流管理bug

## 设备侧OOM标识

- 0xA4040001: 设备侧OS OOM
- 0xA8040001: Kernel Panic
- OS_OOM/total_vm/virtual memory: Host侧内存指标

## 传播关系（辅助参考）

- Runtime调用DRV硬件操作 → ioctl失败归DRV
- DRV硬件错误通过Runtime上报 → AIC/AIV核错误
- Runtime库加载失败 → HCCL通信超时（传播效应）
- Runtime跨流保序缺失 → OPS AICORE报错（传播效应）
