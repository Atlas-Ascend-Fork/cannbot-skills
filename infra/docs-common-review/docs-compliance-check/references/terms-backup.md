# 术语表备份（离线快照）

> 本文件为在线术语源的本地备份，在在线源获取失败时自动启用（SKILL.md 步骤 1.2 降级路径）。
> 维护方式：在线源内容变更时，人工更新本文件对应章节。
> 快照日期：2026-12-17

## 昇腾术语表

**数据来源**：[昇腾术语表](https://www.hiascend.com/document/detail/zh/Glossary/gls/gls_0001.html)

| 术语/缩略语 | 含义 |
|---|---|
| AccDECS | Accelerator for Device-Edge-Cloud Synergy，端边云协同加速器。 |
| Accumulated Relative Error | 累积相对误差算法。精度比对算法之一，计算结果取值范围为0到无穷大，值越接近于0，表明越相近。 |
| Accuracy Comparison | 精度比对。通过NPU运行生成的dump数据与Ground Truth进行比对。 |
| ACP | Async Checkpoint Persistence，异步Checkpoint保存。 |
| AI | Artificial Intelligence，人工智能。 |
| AI Core | 昇腾AI处理器的计算核心，负责执行矩阵、矢量、标量计算密集的任务。使用Ascend C编程语言开发的算子运行在AI Core上。 |
| AI CPU | 昇腾AI处理器上提供的用于通用计算的CPU，主要负责AI CPU算子计算和确定性任务的调度。 |
| AIPP | Artificial Intelligence Pre-Processing，AI预处理。 |
| AMCT | Ascend Model Compression Toolkit，昇腾模型压缩工具。 |
| AMP | Asymmetric multiprocessing，非对称多处理。 |
| AMP | Automatic Mixed Precision，自动混合精度。 |
| AOE | Ascend Optimization Engine，昇腾调优引擎。 |
| AOL | Ascend Operator Library，昇腾算子库。 |
| ARM | Advanced RISC Machine，高级精简指令集机器。 |
| ARP | Address Resolution Protocol，地址解析协议。 |
| AscendCL | Ascend Computing Language，昇腾编程语言。 |
| Ascend EP | Ascend Endpoint，昇腾AI处理器作为终端节点（从控节点）。 |
| Ascend IR | Ascend Intermediate Representation，昇腾AI处理器专用的抽象数据结构。 |
| Ascend RC | Ascend Root Complex，昇腾AI处理器作为根组件（主控节点）。 |
| ASLR | Address Space Layout Randomization，内存地址随机化机制。 |
| ATB | Ascend Transformer Boost，基于昇腾AI处理器为Transformer模型设计的加速库。 |
| ATC | Ascend Tensor Compiler，昇腾张量编译器。 |
| AVI | Ascend Virtual Instance，昇腾虚拟化实例。 |
| Backend | 模型执行器，推理服务化框架后端对接模型推理层模块。 |
| Batch | 批次，模型训练的一次迭代中使用的样本集。 |
| Batch size | 批处理大小，一个批次中的样本数量。 |
| BIU | Bus Interface Unit，总线接口单元。 |
| BIOS | Basic Input Output System，基本输入输出系统。 |
| BLAS | Basic Linear Algebra Subprograms，基础线性代数子程序。 |
| BOM | Bill of Materials，物料清单。 |
| BP Point | Back Propagation Point，训练网络迭代轨迹反向算子的结束位置。 |
| CA | Certificate Authority，证书认证机构。 |
| CANN | Compute Architecture for Neural Networks，异构计算架构。 |
| CC | Cluster Computing，集群计算。 |
| CCAE | Cluster Computing Autonomous Engine，集群自智引擎。 |
| CCU | Collective Communication Unit，集合通信加速单元。 |
| CNN | Convolutional Neural Network，卷积神经网络。 |
| Cosine Similarity | 余弦相似度算法。精度比对算法之一。 |
| Cube | AI Core上的Cube计算单元，负责执行矩阵运算。 |
| Container | 容器，一种操作系统虚拟化形式。 |
| CPU | Central Processing Unit，中央处理器。 |
| CRI | Container Runtime Interface，容器运行时接口。 |
| CRD | Custom Resource Definition，自定义资源定义。 |
| Controller | 控制器，完成集群内所有Server的业务状态管控、PD身份管理与决策。 |
| Coordinator | 调度器，用户推理请求的入口。 |
| CP | Context Parallelism，上下文并行。 |
| CertTools | 用于生成、配置、加密和管理MindIE服务化的证书与密钥。 |
| Daemon | 在Linux/Unix系统中，一类脱离控制终端、在后台长期运行的系统服务进程。 |
| DataFlow | 用于描述完整的计算流。 |
| DCMI | Davinci Card Management Interface，设备管理接口。 |
| DDP | Distributed Data Parallel，分布式数据并行。 |
| DDR | Double Data Rate，双倍数据速率。 |
| DECS | Device-Edge-Cloud Synergy，端边云协同。 |
| DL | Deep Learning，深度学习。 |
| DMA | Direct Memory Access，直接内存访问。 |
| DP | Data Parallelism，数据并行。 |
| DPC | Distributed Parallel Client，分布式并行客户端。 |
| DRAM | Dynamic Random Access Memory，动态随机存储器。 |
| DSL | Domain Specific Language，领域专用语言。 |
| DSCP | Differentiated Services Code Point，区分服务编码点。 |
| DVPP | Digital Vision Pre-Processing，数字视觉预处理。 |
| ECC | Error Checking and Correction，错误检查和纠错技术。 |
| eMMC | Embedded Multimedia Card，多媒体存储卡。 |
| Epoch | 数据集的一次完整遍历。 |
| EULA | End User License Agreement，最终用户许可协议。 |
| ESN | Equipment Serial Number，设备序列号。 |
| EndPoint | 推理服务化协议和接口封装，兼容Triton/OpenAI/TGI/vLLM第三方框架接口。 |
| EP | Expert Parallelism，专家并行。 |
| Faiss | Facebook开源的向量相似性搜索和聚类的库。 |
| FEC | Forward Error Correction，前向纠错编码。 |
| FFT | Fast Fourier Transform，快速傅里叶变换。 |
| FFTS | Function Flow Task Scheduler，函数流任务调度。 |
| Flash Attention | Flash Attention融合算子，一种应用于模型加速的具有IO感知的精确注意力算法。 |
| FLOPS | Floating-Point Operations Per Second，每秒所执行的浮点运算次数。 |
| FP Point | Forward Propagation Point，训练网络迭代轨迹正向算子的开始位置。 |
| FUSE | Filesystem in Userspace，用户空间文件系统。 |
| GDAT | Gradient Auto Tuning，梯度自动调优。 |
| GDB | GNU Debugger，GNU工程调试器。 |
| GE | Graph Engine，图引擎。 |
| Global Memory/GM | 设备端的主内存，AI Core的外部存储。 |
| gRPC | Google Remote Procedure Call，Google远程过程调用协议。 |
| GRPO | Group Relative Policy Optimization，群体相对策略优化。 |
| HCC | Huawei Compiler Collection，华为编译器。 |
| HCCL | Huawei Collective Communication Library，华为集合通信库。 |
| HCCP | Huawei Collective Communication adaptive Protocol，集合通信适配协议。 |
| HCCS | Huawei Cache Coherence System，华为缓存一致性系统。 |
| HDC | Host-Device Communication，主机设备通信。 |
| HDK | Hardware Developer Kit，硬件开发工具包。 |
| HDR | High Dynamic Range，高动态范围。 |
| HPA | Horizontal Pod Autoscaler，Pod水平自动扩缩。 |
| HPO | Hyperparameter Optimization，超参数优化。 |
| ICS | Intellectual Collaborative Service，智能协同服务。 |
| IOPS | Input/Output Operations Per Second，每秒输入/输出的运算次数。 |
| IPC | IP Camera，网络摄像机。 |
| ISP | Image Signal Processing，图像信号处理。 |
| ISV | Independent Software Vendor，独立软件开发商。 |
| JDK | Java Development Kit，Java开发工具包。 |
| JPEGD | JPEG Decoder，JPEG图像解码器。 |
| JPEGE | JPEG Encoder，JPEG图像编码器。 |
| KMC | Key Management CBB，密钥管理组件。 |
| KMC | Key Management Center，密钥管理系统。 |
| Kullback-Leibler Divergence | KL散度算法。精度比对算法之一。 |
| Kubernetes | 用于自动部署、扩展和管理容器化应用程序的开源系统。 |
| KASLR | Kernel Address Space Layout Randomization，内核地址空间布局随机化。 |
| L0A Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的左矩阵。 |
| L0B Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的右矩阵。 |
| L0C Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的结果。 |
| L1 Buffer | AI Core内部物理存储单元，空间相对较大。 |
| L2 Cache | Level 2 Cache，二级缓存。 |
| LLDP | Link Layer Discovery Protocol，链路层发现协议。 |
| LLM | Large Language Model，大语言模型。 |
| Local Memory | AI Core的内部存储。 |
| Loss | 损失，预测值与实际值的偏差。 |
| LTO | Link Time Optimization，链接时优化。 |
| MAC | Media Access Control，媒体接入控制。 |
| Max Absolute Error | 最大绝对误差算法。精度比对算法之一。 |
| Max Relative Error | 最大相对误差算法。精度比对算法之一。 |
| MCU | Micro Controller Unit，微控制器单元。 |
| Mean Absolute Error | 平均绝对误差算法。精度比对算法之一。 |
| Mean Relative Error | 平均相对误差算法。精度比对算法之一。 |
| MemFS | Memory File System，内存文件系统。 |
| MindIE | Mind Inference Engine，昇腾推理引擎。 |
| MindFormers | MindSpore Transformers，基于MindSpore框架的大模型全流程套件。 |
| MindIO | 内存缓存系统，可以提升训练Checkpoint读写速度。 |
| MinIO | 基础对象存储服务组件。 |
| MLP | Multilayer Perceptron，多层感知器。 |
| MoE | Mixture-of-Experts，混合专家系统。 |
| msDebug | 算子调试。 |
| msKPP | 算子设计，算子理论性能建模和模板库算子性能调优工具。 |
| msProf | 算子调优，提供上板和仿真的性能数据采集方式。 |
| msproftx | msprof tool extension，MindStudio系统调优工具扩展。 |
| msSanitizer | 异常检测，算子异常检测工具。 |
| MTE | Memory Transfer Engine，内存传输引擎。 |
| MTE1 | Memory Transfer Engine 1，AI Core的数据传递引擎。 |
| MTE2 | Memory Transfer Engine 2，AI Core的数据传递引擎。 |
| MTE3 | Memory Transfer Engine 3，AI Core的数据传递引擎。 |
| MTU | Maximum Transmission Unit，最大传输单元。 |
| MindIE SD | Mind Inference Engine Stable Diffusion。 |
| MindIE Turbo | 昇腾推理引擎加速插件库。 |
| MindIE Motor | 面向LLM PD分离推理的请求调度框架。 |
| MindIE LLM | Mind Inference Engine Large Language Model，大语言模型推理组件。 |
| MLA | Multi-head Latent Attention，多头潜在注意力。 |
| MTP | Multi-Token Prediction，多Token预测。 |
| NCS | Neural Compute Server，神经计算服务器。 |
| NIC | Network Interface Controller，网络接口控制器。 |
| NLP | Natural Language Processing，自然语言处理。 |
| NN | Neural Network，神经网络。 |
| NPU | Neural-Network Processing Unit，神经网络处理器单元。 |
| NUMA | Non-Uniform Memory Access，非一致性内存访问。 |
| NVMe | Non-Volatile Memory Express，非易失性内存主机控制器接口规范。 |
| OM | offline model，离线模型。 |
| ONNX | Open Neural Network Exchange，开放神经网络交换。 |
| OOM | Out Of Memory，内存不足。 |
| OP | 算子（Operator，简称OP），是深度学习算法中执行特定数学运算或操作的基础单元。 |
| OPAT | Operator Auto Tuning，算子自动调优。 |
| OpenPGP | Open Pretty Good Privacy，开放优良保密协议。 |
| OPP | Operator Package，算子库。 |
| OS | Operating System，操作系统。 |
| OS | Optimizer State，优化器状态。 |
| OCI | Open Container Initiative，开放容器计划。 |
| OM Adapter | 将MindIE的心跳、告警、资源信息和日志等上报至外部告警管控平台。 |
| PCIe | Peripheral Component Interconnect Express，高速外围组件互联。 |
| PCB | Printed Circuit Board，印刷电路板。 |
| PFC | Priority-based Flow Control，基于优先级的流量控制。 |
| PMU | Performance Monitor Unit，性能监视单元。 |
| PNGD | PNG Decoder，PNG图像解码器。 |
| Pod | Kubernetes中可以创建的最小部署单元。 |
| PP | Pipeline Parallelism，流水线并行。 |
| PWM | Pulse Width Modulation，脉冲宽度调制。 |
| QAT | Quantization-Aware Training，量化感知训练。 |
| RDMA | Remote Direct Memory Access，远程直接内存访问技术。 |
| Relative Euclidean Distance | 欧氏相对距离算法。精度比对算法之一。 |
| RoCE | RDMA over Converged Ethernet，RDMA融合以太网。 |
| Root Mean Square Error | 均方根误差算法。精度比对算法之一。 |
| Runtime | 为应用程序提供了针对昇腾AI处理器的内存管理、Device管理等功能。 |
| RAM | Random Access Memory，随机存取存储器。 |
| runC | 根据OCI标准创建并运行容器的client工具。 |
| RoPE | Rotary Position Embedding，旋转式位置嵌入。 |
| RAS | Reliability、Availability和Serviceability。 |
| Scalar | AI Core上的标量计算单元。 |
| SDMA | System Direct Memory Access，系统直接内存访问技术。 |
| SiP | Ascend Signal Processing Boost，信号处理加速库。 |
| SGAT | SubGraph Auto Tuning，子图自动调优。 |
| SPI | Serial Peripheral Interface，串行外设接口。 |
| SP | Sequence Parallelism，序列并行。 |
| SRAM | Static Random Access Memory，静态随机存储器。 |
| SwiGLU | Swish-Gated Linear Units，Swish门控线性单元激活函数。 |
| SIMD | Single Instruction, Multiple Data，单指令多数据。 |
| SSL | Secure Sockets Layer，安全套接层。 |
| Standard Deviation | 标准差算法。精度比对算法之一。 |
| STARS | System Task and Resource Scheduler，系统任务和资源调度器。 |
| TCP | Transmission Control Protocol，传输控制协议。 |
| TDP | Thermal Design Power，散热设计功耗。 |
| Tensor | Tensor张量是算子计算数据的容器，是N维数据结构。 |
| TFT | Training Fault Tolerance，训练容错框架。 |
| TIK | Tensor Iterator Kernel，张量嵌套内核。 |
| TGI | Text Generation Inference，文本生成推理。 |
| TLS | Transport Layer Security，传输层安全性协议。 |
| TP | Tensor Parallelism，张量并行。 |
| Triton | Triton Inference Server，开源的推理服务软件。 |
| TTP | Try To Persist，临终Checkpoint保存。 |
| TPOT | Time per output token，每个输出token的延迟（不含首个token）。 |
| TTFT | Time to first token，首Token延迟。 |
| UCE | Uncorrectable Memory Error，不可纠正内存错误。 |
| Unified Buffer | AI Core内部存储单元，主要用于矢量计算。 |
| Unified Bus | 灵衢总线。 |
| UDF | User Defined Function，用户自定义功能。 |
| UUID | Universally Unique Identifier，通用唯一识别码。 |
| UT | Unit Test，单元测试。 |
| UDP | User Datagram Protocol，用户数据报协议。 |
| URMA | Unified Remote Memory Access，统一远端内存访问。 |
| vcjob | Volcano Job，Kubernetes中的Volcano任务。 |
| VDEC | Video Decoder，视频解码器。 |
| VENC | Video Encoder，视频编码器。 |
| Vector | AI Core上的Vector计算单元，负责执行矢量运算。 |
| vLLM | 开源的大语言模型推理加速框架。 |
| VPC | Vision Preprocessing Core，视觉预处理核。 |
| Watchdog | 看门狗，一种硬件装置，用于监视连续运行的系统是否正常。 |
| ZeRO | Zero Redundancy Optimizer，零冗余优化器。 |
| 带宽 | 网络中传输线路或通道能够承载的传输频率的范围。 |
| 单算子比对 | 精度比对工具里Tensor比对的一种方式。 |
| 管理面 | 健康状态信息接口所处的平面。 |
| 邻接表 | 一种用于表示图的数据结构。 |
| LoRA | Low-Rank Adaptation，低秩自适应。 |
| 片上内存 | 集成在微处理器芯片上的存储器。 |
| 昇腾虚拟化实例 | 通过资源虚拟化技术将1个NPU切分成若干个vNPU实例。 |
| 业务面 | 推理等业务接口所处的平面。 |
| 整网比对 | network-wide comparison，精度比对工具里Tensor比对的一种方式。 |

## 产品名术语（soc/arch 映射）

**数据来源**：[产品与AI处理器映射关系](https://gitcode.com/cann/ops-math/wiki/产品与AI处理器映射关系)

| 产品型号 | npu_soc_version | NPU_ARCH |
|----------|-----------------|----------|
| Ascend 960PR&960DT系列产品 | Ascend 960 | - |
| Ascend 960PR系列产品 | Ascend 960 | - |
| Ascend 960DT系列产品 | Ascend 960 | - |
| Ascend 950PR&950DT系列产品 | Ascend 950 | 3510 |
| Ascend 950PR系列产品 | Ascend 950 | 3510 |
| Ascend 950DT系列产品 | Ascend 950 | 3510 |
| Atlas A3系列产品 | Ascend 910_93 | 2201 |
| Atlas A2系列产品 | Ascend 910B | 2201 |
| Atlas A3训练系列产品 | Ascend 910_93 | 2201 |
| Atlas A2训练系列产品 | Ascend 910B | 2201 |
| Atlas A3推理系列产品 | Ascend 910_93 | 2201 |
| Atlas A2推理系列产品 | Ascend 910B | 2201 |
| Atlas 200I/500 A2推理产品 | Ascend 310B | 3002 |
| Atlas推理系列产品 | Ascend 310P | 2002 |
| Atlas推理系列产品AI Core | Ascend 310P AIC | 2002 |
| Atlas推理系列产品Vector Core | Ascend 310P AIV | 2002 |
| Atlas训练系列产品 | Ascend 910 | 1001 |
| IPV350 | Ascend035 | - |

## 其它中文术语

**数据来源**：[术语表](https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/technical_appendix/concepts_and_terms/glossary.md)

| 术语/缩略语 | 含义 |
|---|---|
| A1 | AscendC::TPosition::A1代表设备上用于矩阵计算的逻辑内存，用于存放左矩阵，物理存储对应AI Core的L1 Buffer。 |
| A2 | AscendC::TPosition::A2代表设备上用于矩阵计算的逻辑内存，用于存放小块左矩阵，物理存储对应AI Core的L0A Buffer。 |
| AddrReg | Address Register（地址寄存器），是用于存储地址偏移量的寄存器。 |
| AI Core | AI处理器的计算核，负责执行矩阵、矢量计算密集的任务。 |
| AIC | 在AI Core分离模式下，一组Cube Core和Vector Core组合中的Cube Core。 |
| AIV | 在AI Core分离模式下，一组Cube Core和Vector Core组合中的Vector Core。 |
| Ascend IR | Ascend Intermediate Representation，AI处理器专用的、用于表达计算流程的抽象数据结构。 |
| B1 | AscendC::TPosition::B1代表设备上用于矩阵计算的逻辑内存，用于存放右矩阵，物理存储对应AI Core的L1 Buffer。 |
| B2 | AscendC::TPosition::B2代表设备上用于矩阵计算的逻辑内存，用于存放小块右矩阵，物理存储对应AI Core的L0B Buffer。 |
| Block | AI Core的逻辑核，一个Block表示一个AI Core的逻辑核。 |
| BlockID | 以0为起始的AI Core逻辑编号。 |
| Broadcast | 广播，一种张量操作机制。 |
| C1 | AscendC::TPosition::C1代表设备上用于矩阵计算的逻辑内存，用于存放Bias（偏置）数据。 |
| C2 | AscendC::TPosition::C2代表设备上用于矩阵计算的逻辑内存，用于存放小块Bias数据。 |
| Cache Line | 缓存中的最小数据单位。 |
| Core | 拥有独立Scalar计算单元的计算核。 |
| CO1 | AscendC::TPosition::CO1代表设备上用于矩阵计算的逻辑内存，用于存放小块矩阵计算结果。 |
| CO2 | AscendC::TPosition::CO2代表设备上用于矩阵计算的逻辑内存，用于存放矩阵计算结果。 |
| Compute | Ascend C算子编程范式中典型的三个阶段之一，负责完成计算任务。 |
| CopyIn | Ascend C算子编程范式中典型的三个阶段之一，负责将待计算数据从Global Memory搬运到Local Memory。 |
| CopyOut | Ascend C算子编程范式中典型的三个阶段之一，负责将计算结果从Local Memory搬运到Global Memory。 |
| Core ID | AI Core核的物理编号。 |
| Cube | AI Core上的Cube计算单元，负责执行矩阵运算。 |
| Cube Core | 矩阵计算核，专注于矩阵计算。 |
| DataBlock | 矢量计算指令处理的数据单元，大小通常为32字节。 |
| DCache | Data Cache，数据缓存。 |
| Device | 安装了昇腾AI处理器的硬件设备。 |
| Dim3 | 用于定义单个线程块中三维线程结构的数据类型。 |
| DMA | Direct Memory Access，直接内存访问单元。 |
| DoubleBuffer/DB | 双缓冲，并行领域常用的优化方式。 |
| Elementwise | 元素级操作是对张量的每个元素独立进行的操作。 |
| Fixpipe | AI Core中负责将矩阵计算结果从L0C Buffer搬运到Global Memory的单元。 |
| Fixpipe Buffer | AI Core内部物理存储单元。 |
| Global Memory/GM | 设备端的主内存，AI Core的外部存储。 |
| GlobalTensor | 存放Global Memory全局数据的Tensor。 |
| Host | 指与设备端Device相连接的服务器。 |
| ICache | Instruction Cache，指令缓存。 |
| InferShape | 算子shape推导，仅在GE图模式时才使用。 |
| ISASI | Instruction Set Architecture Special Interface。 |
| 核函数（Kernel） | 核函数（Kernel），是Device设备上执行的并行函数。 |
| Kernel Launch | 将核函数（Kernel）程序提交至硬件进行启动执行的过程。 |
| L0A Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的左矩阵。 |
| L0B Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的右矩阵。 |
| L0C Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的结果。 |
| L1 Buffer | AI Core内部物理存储单元，空间相对较大。 |
| L2 Cache | 二级缓存。 |
| Lane | Warp中的每个线程称为Lane。 |
| LCM | Local Cache Memory，代表临时共享的UB空间。 |
| Local Memory | AI Core的内部存储。 |
| LocalTensor | 存放AI Core中Local Memory本地数据的Tensor。 |
| Mask | 用于控制矢量计算指令每次Repeat内参与计算的元素。 |
| MaskReg | 掩码寄存器，是一个256位的寄存器。 |
| Membase | Membase是指基于内存的架构。 |
| MTE1 | Memory Transfer Engine 1，AI Core的数据传递引擎。 |
| MTE2 | Memory Transfer Engine 2，AI Core的数据传递引擎。 |
| MTE3 | Memory Transfer Engine 3，AI Core的数据传递引擎。 |
| NC1HWC0 | 一种五维数据格式。 |
| NCHW | 按照[Batch, Channels, Height, Width]的排列顺序存储特征图数据。 |
| ND | 普通格式，N维张量。 |
| NHWC | 按照[Batch, Height, Width, Channels]的排列顺序存储特征图数据。 |
| NPU | Neural-Network Processing Unit，神经网络处理器单元。 |
| numBlocks | 参与计算的逻辑AI Core核数。 |
| OP | 算子（Operator，简称OP），是深度学习算法中执行特定数学运算或操作的基础单元。 |
| OpType | 算子类型，一类算子的统称。 |
| Pipe | Ascend C编程范式核心概念之一。 |
| Preload | 在计算任务开始前，预先将必要的指令或数据加载到缓存中。 |
| Reduce | 减维操作，用于减少多维张量的维度。 |
| RegTensor | 矢量数据寄存器，Reg矢量计算基本单元。 |
| Regbase | Regbase是指基于寄存器的架构。 |
| Repeat | 矢量计算指令执行一次，读取8个DataBlock数据进行计算。 |
| Repeat Stride | 矢量计算指令循环执行时，下一次Repeat起始数据地址与当前Repeat起始数据地址之间的DataBlock个数。 |
| Repeat Times | 矢量计算指令循环执行的次数。 |
| Scalar | AI Core上的标量计算单元。 |
| SIMD | Single Instruction, Multiple Data，一条指令同时对多个数据进行相同的操作。 |
| SIMT | Single Instruction, Multiple Threads，一条指令被多个线程并行执行。 |
| SPMD | Single-Program Multiple-Data，一种并行程序设计模型。 |
| SuperKernel | SuperKernel是一种算子的二进制融合技术。 |
| Tensor | Tensor张量是算子计算数据的容器，是N维数据结构。 |
| Thread Block | 线程块，一个线程块最大支持2048个线程。 |
| Tiling | Tiling指数据的切分和分块。 |
| TilingData | TilingData指数据切分和分块的相关参数。 |
| TilingFunc | 算子工程提供的在Host侧计算Tiling的默认函数。 |
| TilingKey | 用来区分核函数（Kernel）不同版本的特例实现。 |
| TPosition | Ascend C管理不同层级的物理内存时，用一种抽象的逻辑位置来表达各级别的存储。 |
| TSCM | AscendC::TPosition::TSCM表示L1 Buffer空间对应的逻辑内存。 |
| UnalignRegForLoad | 非对齐寄存器，用作缓冲区来优化UB和RegTensor之间连续不对齐地址访问的开销。 |
| UnalignRegForStore | 非对齐寄存器，用作缓冲区来优化UB和RegTensor之间连续不对齐地址访问的开销。 |
| Unified Buffer/UB | AI Core内部物理存储单元，主要用于矢量计算。 |
| VECCALC | Vector Calculation，代表设备上用于矢量计算的逻辑内存。 |
| VECIN | Vector Input，代表设备上用于矢量计算的逻辑内存。 |
| VECOUT | Vector Output，代表设备上用于矢量计算的逻辑内存。 |
| Vector | AI Core上的Vector计算单元，负责执行矢量运算。 |
| Vector Core | 矢量计算核，专注于矢量计算。 |
| VF | Vector Function（向量函数）是由标量计算单元调用的一组连续的向量指令。 |
| VL | Vector Length，RegTensor的位宽，通常取值为256Byte。 |
| Warp | 每个线程块被切分成多个Warp，Warp是执行相同指令的线程集合。 |
| Workspace | 指一个预分配的、临时使用的Global Memory内存。 |
| CPU域调试 | Ascend C提供的一种孪生调试方法。 |
| 基本块 | 一次计算需要的典型数据块大小。 |
| 静态Tensor编程 | 静态Tensor编程方式，避免了TPipe内存管理初始化过程。 |
| 核函数（Kernel）直调 | 一种简单直接的核函数（Kernel）调用方式。 |
| NPU域调试 | Ascend C提供的一种孪生调试方法，指基于NPU仿真软件或NPU硬件调试。 |
| Tiling下沉 | 将Tiling计算下沉至Device侧的AI CPU上执行。 |
| 分离模式 | AI Core的一种工作模式。 |
| 孪生调试 | Ascend C提供的算子调试方法。 |
| 流水任务 | Ascend C编程范式是一种流水线式的编程范式。 |
| 连续模式 | 使用Mask控制矢量计算时，可选择的模式之一。 |
| 耦合模式 | AI Core的一种工作模式。 |
| 融合算子 | 融合算子由多个独立的小算子融合而成。 |
| 算子入图 | 算子入图指通过GE图模式运行算子。 |
| 算子原型 | 算子原型是算子的抽象描述。 |
| 通算融合算子 | 融合集合通信任务和计算任务的算子。 |
| Reg矢量计算 | Reg矢量计算API是面向RegBase架构开发的API。 |
| 逐比特模式 | 使用Mask控制矢量计算时，可选择的模式之一。 |
| 自定义算子工程 | Ascend C提供的、基于CMake组织编译的算子工程。 |
