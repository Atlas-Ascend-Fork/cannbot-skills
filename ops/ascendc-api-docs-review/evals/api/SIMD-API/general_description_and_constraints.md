# 通用说明和约束<a id="simd_api_general_description_constraints"></a>

## 通用约束

### 通用地址对齐约束<a id="alignment_requirements"></a>

AI Core上的存储单元用于存储矢量计算、矩阵计算的源操作数和目的操作数，各类存储单元的对齐要求如[表2](#alignment_requirements_table)所示，因此Ascend C API操作数的起始地址对齐要求应与这些存储单元的对齐要求保持一致。**需要注意的是，如果接口中已明确说明操作数起始地址对齐要求，则以具体API中的说明为准。**

**表2** 不同存储单元的常见对齐要求

<a id="alignment_requirements_table"></a>

| 存储位置 | 常见对齐要求 |
| --- | --- |
| Global Memory | 无对齐要求 |
| UB | 32Byte对齐 |
| L1 Buffer | 32Byte对齐 |
| L0A Buffer/L0B Buffer | 512Byte对齐 |
| L0C Buffer | 64Byte对齐 |
| BiasTable Buffer | 64Byte对齐 |
| Fixpipe Buffer | 64Byte对齐 |


### 通用地址重叠约束<a id="address_overlap_constraints"></a>

使用高维切分计算接口时，为了节省地址空间，可以使源操作数和目的操作数使用同一段存储空间。使用地址重叠时，需要满足以下约束：

- 单次迭代内，源操作数与目的操作数必须完全重叠，不支持部分重叠。
- 多次迭代间，不支持前序迭代的目的操作数与后序迭代的源操作数重叠。例如，第N次迭代的目的操作数是第N+1次迭代的源操作数时，第N次迭代可能改写后续迭代仍需读取的源数据，导致计算结果不符合预期。
- 对于部分双目计算类接口，当数据类型为half、int32_t或float时，可在满足接口特定条件的情况下支持前序迭代的目的操作数与后序迭代的源操作数重叠。该重叠仅限于目的操作数与第二个源操作数重叠，且`src1RepStride`或`dstRepStride`必须为0；具体支持的接口以对应API文档为准。
- 多次迭代间，不支持前序迭代的目的操作数与后序迭代的目的操作数重叠。前序迭代写入的数据可能被后续迭代覆盖，导致计算结果不符合预期。

### 原子操作

原子操作用于多个执行单元或多个核并发访问同一Global Memory位置的场景。普通写入可能发生读改写覆盖：多个执行单元先后读取相同旧值，再分别写回结果，后写入的结果会覆盖先写入的结果。原子操作把指定位置的读-修改-写过程作为一个不可分割的操作，避免并发更新相互覆盖。

原子操作包括以下两种类型：

- 数据搬运随路原子操作：作用于后续写入Global Memory的数据搬运。
- Scalar原子操作：直接对指定Global Memory地址执行加、减、最大值、最小值、交换或比较交换。

### 数据依赖与同步

AI Core中的数据搬运、矢量计算和矩阵计算由不同的硬件流水线执行，同一核内的各流水线以及不同核之间的指令都可能异步执行。例如，从GM搬入UB的数据通常由MTE2流水线写入，后续矢量计算由Vector流水线读取；不同核之间也可能通过Global Memory或片上存储交换数据。即使相关接口在源码中按先后顺序调用，后续操作也可能在前序数据写入完成前开始执行。因此，存在两类同步：

- 同一AI Core内不同流水线之间存在数据依赖时，需要通过核内同步建立执行先后关系；
- 不同核之间存在数据依赖时，需要通过核间同步建立执行先后关系。

## 通用说明

### 所需头文件和库文件<a id="header_and_library_requirements"></a>

按所用API类别包含公共头文件。若具体API另有头文件或链接要求，应遵循该接口的说明。头文件中未在API资料中公开的接口，不作为对外接口使用。

**表6** 各类API的头文件和链接说明

| API类别 | 常用入口头文件 | 说明 |
| --- | --- | --- |
| C API | `${INSTALL_DIR}/asc/include/c_api/asc_simd.h` | 除试验接口外，可通过该入口包含接口。 |
| Tensor API | `${INSTALL_DIR}/asc/include/tensor_api/tensor.h` | 统一入口及与C API的配合方式见Tensor API概述。 |
| 基础API | `${INSTALL_DIR}/asc/include/kernel_operator.h` | 接口头文件位于`${INSTALL_DIR}/asc/include/basic_api`目录。 |
| 高阶API | `${INSTALL_DIR}/asc/include/kernel_operator.h` | 接口头文件位于`${INSTALL_DIR}/asc/include/adv_api`和`${INSTALL_DIR}/asc/include/tiling`目录。<br>使用配套Host Tiling接口时，需要链接`libtiling_api.a`。 |

> [!NOTE]说明
> `${INSTALL_DIR}`请替换为CANN软件安装后文件存储路径。以root用户安装为例，安装后文件默认存储路径为：`/usr/local/Ascend/cann`。

### 数据存储位置的描述方式

本小节按C API、Tensor API、基础API和高阶API的顺序说明各类API对数据存储位置的描述方式：

- C API直接通过`__gm__`、`__ubuf__`、`__cbuf__`、`__ca__`、`__cb__`和`__cc__`等地址空间限定符表达位置；
- Tensor API由Tensor的`location`、Layout和搬运原子对象共同确定访问粒度；
- 基础API通常通过`LocalTensor`、`GlobalTensor`或Layout描述位置和范围，调用者仍须保证底层地址满足硬件要求；
- 高阶API通常基于基础API的Tensor和Layout描述位置和范围，具体以接口说明为准。

#### C API：地址空间限定符

C API通常直接使用带地址空间限定符的指针表达操作数所在的存储位置。

**表7** C API常用地址空间限定符

| 地址空间限定符 | 物理存储位置 | 说明 |
| --- | --- | --- |
| `__gm__` | Global Memory | 设备端的主内存，AI Core的外部存储，用于存储大规模数据，但需要优化访问模式以提升性能。 |
| `__ubuf__` | Unified Buffer（UB） | AI Core内部存储单元，主要用于矢量计算。 |
| `__cbuf__` | L1 Buffer | AI Core内部物理存储单元，空间相对较大，通常用于缓存矩阵计算的输入数据。矩阵计算的输入一般需要从GM搬运到L1 Buffer，然后分别搬运到L0A Buffer和L0B Buffer。 |
| `__ca__` | L0A Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的左矩阵。 |
| `__cb__` | L0B Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的右矩阵。 |
| `__cc__` | L0C Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的结果。 |
| `__fbuf__` | Fixpipe Buffer | AI Core内部物理存储单元，通常用于存储Fixpipe搬运过程中所需的量化参数等数据。 |

#### Tensor API：location

如表8所示，Tensor API通过`location`枚举标记Tensor或指针的物理存储位置。

**表8** Tensor API物理存储位置

| location | 物理存储位置 | 说明 |
| --- | --- | --- |
| `location::gm` | Global Memory | 设备端的主内存，AI Core的外部存储，用于存储大规模数据，但需要优化访问模式以提升性能。 |
| `location::ub` | Unified Buffer（UB） | AI Core内部存储单元，主要用于矢量计算。 |
| `location::l1` | L1 Buffer | AI Core内部物理存储单元，空间相对较大，通常用于缓存矩阵计算的输入数据。矩阵计算的输入一般需要从GM搬运到L1 Buffer，然后分别搬运到L0A Buffer和L0B Buffer。 |
| `location::l0a` | L0A Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的左矩阵。 |
| `location::l0b` | L0B Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的右矩阵。 |
| `location::l0c` | L0C Buffer | AI Core内部物理存储单元，通常用于存储矩阵计算的结果。 |
| `location::bias` | BiasTable Buffer | 偏置存储，AI Core内部物理存储单元，通常用于存储矩阵计算所需的Bias（偏置）数据。 |
| `location::fixbuf` | Fixpipe Buffer | AI Core内部物理存储单元，通常用于存储Fixpipe搬运过程中所需的量化参数等数据。 |

#### 基础API和高阶API：TPosition

`TPosition`是基础API和部分高阶API使用的逻辑存储位置类型。常见取值及其物理映射见表9，同一逻辑位置在不同产品上的物理映射可能不同。
