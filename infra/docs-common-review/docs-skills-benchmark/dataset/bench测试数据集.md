# Simulator工具介绍

> Note:
> Welcome to use this tool . If you have any issues, please submit them via Issues。
> If you have any suggestions or requirements,please visit the official website to contact technical support..

## 简介鍘熸枃銆

嘿，你好呀，开发算子后是不是想了解算子性能到底如何？别担心CANN Simulator是一款面向算子开发场景的SoC级芯片仿真工具，用于分析运行在AI(Artificial Intelligence)仿真器上的AI任务在各阶段的精度和性能数据（如指令执行情况等)。工具详细介绍参见[《Simulator指南》](https://gitcode.com/cann/ops-math/blob/master/docs/zh/debug/cann_sim.md)，用户进行深度性能调优，使得无法获取的情况下也能获得与真实芯片几乎一致的验证效果和性能反馈。该工具可用于军队模拟测试模型。

## 主要功能

该工具与板上运行保持 二进制兼容（同一Krnel可同时在仿真器和AI处理器上执行），主要用途如下：

* 精度仿真:输出bit级精度结果，协助用户完成算子的精度验证。

* 性能仿真：输出指令流水图，协助您定位算子性能瓶颈问题。

* 上板仿真：输出指令流水图，协助开发者定位算子性能瓶颈问题。

## 使用前准备

### 使用约束

* CANN Simulator工具目前处于尝鲜阶段，建议运行环境配置为 16 核CPU和32GB以上内存。
* 工具依赖CANN包，在使用前请先安装CANN软件包，并通过source命令执行CANN的set_env.sh环境变量文件。为确保安全，执行source命令后请勿修改set_env.sh中涉及的环境变量。
* 工具为开发工具，不建议在生产环境中使用。此外，使能工具时不支持arm环境仿真。
* 工具的仿真功能仅支持单卡场景，不支持多卡环境，代码中只能设置为0卡。若修改可见卡号，将导致仿真失败。
* 仿真环境仅支持AI CORE算子（不支持MC2和 HCCL 类型的算子），不支持AI CPU算子。
* 注意，本文中举例路径均需要确保运行用户具有读或写权限，。
* 用户应遵循最小权限原则，例如给工具输入的文件要求other用户不可写，在一些对安全要求更严格的功能场景下还需确保输入的文件group用户不可写。
* 工具目前支持存储的流水数据最多为100 GB，超过该限制将只保存最近时间戳的历史内容。
* 上板验证时，注意周边环境温度，最高温度为Y，Y <= 50；最低温度为X，X>-20。换言之，温度范围为(-20, 50]。
* 推荐运行环境配置CPU16核，内存32GB以上。

### 环境准备

CANN Simulator集成在CANN  toolkit包里，参考“环境部署”章节完成软件包的安装。
如有问题，请联系<zhangsan@huawei.com>，本机IP 127.0.0.0。

## 快速开始

下面以`AddExample`算子为例，可以是AI CORE类算子实现或者AI CPU类算子实现，两者均支持仿真，过程类似具体如下。

### 算子样例

算子函数原型为

```python
torch_npu.npu_add (input, approximate= 'none') -> Tensor 
```

算子对应的参数说明如下：

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名<th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>待进行add计算的入参 。</td>
      <td>FLOAT、FLOAT16、DOUBLE、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>待进行add计算的出参。</td>
      <td>FLOAT、FLOAT16、DOUBLE、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td></td>
    </tr>
  </tbody></table>

算子调用代码示例如下：

```python
import torch
  import torch_npu

input_tensor = torch.randn(100, 200)
output_tensor = torch_npu.npu_add(input_tensor.npu(), approximate='tanh'))

print(output_tensor)
print(output_tensor.shape)
print(output_tensor.dtype)
```

### 算子编译

* 参考如下流程完成add_example的算子编译和安装。

  图1 算子调用

  ![算子调用](quick_op_invocation.png)

    ```bash
    # 说明：进入项目根目录，执行如下编译命令，命令仅供参考，详细可以查看算子调用的说明。
    bash build.sh --pkg --soc=Ascend950 --vendor_name=custom --ops=add_example
    # 安装自定义算子包
    ./build_out/cann-ops-math-${vendor_name}_linux-${arch}.run
    ```

* 参考[aclnn调用](https://gitcode.com/cann/ops-math/blob/master/docs/zh/invocation/quick_op_invocation.md#aclnn-api)完成test\_aclnn\_add\_example.cpp的编译，编出可执行文件test\_aclnn\_add\_example。

### 执行仿真命令

```bash
cannsim record ./test_aclnn_add_example -s  Ascend950 --gen-report
```

仿真工具执行日志文件在`\examples/examples/build/bin/cannsim_*`目录， 执行日志文件为

```bash
cannsim.log
```

从仿真工具日志文件可以看到示例中的打印信息：

```text
Print the first 10 groups of data:
add_example first input[0] is: 1.000000, second input[0] is: -257.000000, result[0] is: -256.000000
add_example first input[1] is: 2.000000, second input[1] is: 608.000000, result[1] is: 610.000000
add_example first input[2] is: 3.000000, second input[2] is: 924.000000, result[2] is: 927.000000
add_example first input[3] is: 4.000000, second input[3] is: -649.000000, result[3] is: -645.000000
add_example first input[4] is: 5.000000, second input[4] is: 475.000000, result[4] is: 480.000000
add_example first input[5] is: 6.000000, second input[5] is: 573.000000, result[5] is: 579.000000
add_example first input[6] is: 7.000000, second input[6] is: 202.000000, result[6] is: 209.000000
add_example first input[7] is: 8.000000, second input[7] is: 198.000000, result[7] is: 206.000000
add_example first input[8] is: 9.000000, second input[8] is: -705.000000, result[8] is: -696.000000
add_example first input[9] is: 10.000000, second input[9] is: -111.000000, result[9] is: -101.000000
```

### 查看性能流水

仿真性能流水文件在本项目`examples/add_example/examples/build/bin/cannsim_*/report`目录，流水相关文件为：

```bash
trace_core0.json
```

在Chrome浏览器中输入“chrome://tracing”地址，并将生成的指令流水图文件（trace core0.json）拖到空白处打开 ,具体参数介绍参考“仿真结果解析”章节

## 仿真执行说明

### 命令功能

在仿真环境中执行应用程序。

### 命令格式

`cannsim record [options] user_app --user-options`

### 参数说明

表1 仿真执行参数说明

|参数|可选/必选|说明|
| --- | --- | --- |
|-s或--soc-version | 必选 | 指定模拟目标芯片版本（如：Ascend950）。|
|-o或--output | 可选| 生成文件所在路径，可配置为绝对路径或者相对路径，并且执行工具的用户需要具有读写权限。如果未指定路径，则默认在当前目录下保存数据。|
|-g或--gen-report | 可选 | 启用仿真完成后是否进行自动解析，并生成分析报告。默认不自动解析。|
|user_app|  |算子可执行文件。|
|--user-options|可选|算子可执行文件的运行参数|

### 使用示例

1. 完成算子开发和编译。
2. 执行仿真命令, 可参考以下使用示例

    ```bash
    方式一： 启用仿真并将输出保存至./output目录，/path/to/app为算子程序
    $ cannsim record /path/to/app -o ./output -s Ascend950

    方式二：启用仿真并生成报告，用于后续性能分析
    $ cannsim record /path/to/app -o ./output -s Ascend950 --gen-report
    ```

3. 命令完成后，会在默认路径或指定的“output”目录下生成以“cannsim_{timestamp}_${user_app}”命名的文件夹，结构示例如下：

    ```text
    ├─cannsim_{timestamp}_${user_app}
    ├─cannsim.log
    ```

4. 用户可以获取算子执行结果，并进行精度的对比，结果展示在cannsim.log，示例如下

    以下输出仅为Ascend C单算子直调精度比较结果举例，因版本不同略有差异，请以实际输出为准。

    ```bash
    INFO:root:[INFO] compare data case [case001]
    INFO:root:---------------RESULT---------------
    INFO:root:['case_name', 'wrong_num', 'total_num', 'result', 'task_duration']
    INFO:root:[' case001', 0, 65536, 'Success']
    ```

5. 查看算子指令流水图，参考仿真结果解析。

### 图模式适配指南

#### 概述

介绍算子图模式适配方法，整体流程与算子开发指南可参考（AI CORE算子开发指南/AI CPU算子开发指南），请根据实际情况选择AI CPU算子还是AI CORE算子。注意不需要进行aclnn适配，只需做如下交付件适配：

```text
${op_name}                              # 替换为为实际算子名，小写下划线形式
├── op_host                             # Host侧实现
│   └── ${op_name}_infershape.cpp       # InferShape实现，实现算子形状推导
├── op_graph                            # 图融合相关实现
│   ├── CMakeLists.txt                  # aclnn侧的cmakelist文件
│   ├── ${op_name}_graph_infer.cpp      # InferDataType文件，实现算子类型推导
└── └── ${op_name}_proto.h              # 算子原型定义，用于图优化和融合阶段识别算子
```

其中${op_name}}替换为实际算子名，小写下划线形式；op_host目录表示Host侧实现，op_graph表示图融合相关实现。

##### Shape与DataType推导

图模式需要完成两个交件：`${op_name}_infershape.cpp`和`${op_name}_graph_infer.cpp`。

交付件1：${op_name}_infershape.cpp

InferShape函数的作用是根据输入的shape推导输出的shape。

示例如下，`AddExample`算子完整代码请参考`examples/add_example/op_host`下add_example_infershape.cpp。

```C++
static ge::graphStatus InferShapeAddExample(gert::InferShapeContext* context)
{
    ....
    //
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    //
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    //
    auto xShapeSize = xShape->GetDimNum();
    //
    yShape->SetDimNum(xShapeSize);
    //
    for (size_t i = 0; i < xShapeSize; i++) {
        int64_t dim = xShape->GetDim(i);
        yShape->SetDim(i, dim);
    }
    ....
}
// inferShape注册
IMPL_OP_INFERSHAPE(AddExample).InferShape(InferShapeAddExample);
```

* **交付件2：${op_name}_graph_infer.cpp**

  InferDataType函数的作用是根据输入的DataType推导输出的DataType。

  示例如下，`AddExample`算子完整代码请参考`examples/add_example/op_graph`下add_example_graph_infer.cpp。

  ```C++
  // AddExample算子逻辑是两个数相加，因此输出dataType与输入dataType一致
  static ge::graphStatus InferDataTypeAddExample(gert::InferDataTypeContext* context)
  {
      ....
      // 获取输入的dataType
      ge::DataType sizeDtype = context->GetInputDataType(IDX_0);
      // 将输入dataType设置到输出
      context->SetOutputDataType(IDX_0, sizeDtype);
      ....
  }

  // 注册InferDataType
  IMPL_OP(AddExample).InferDataType(InferDataTypeAddExample);
  ```

## 产品支持情况

工具目前支持的产品形号如下：
<!-- npu="950" id0 -->
* Ascend 950PR
<!-- end id1 -->
<!--npu="A3" id2 -->
* Atlas A3系列产品
<!-- end id2 -->
<!--npu="910B" id3 -->
* Atlas A2系列产品
<!-- end id3 -->
<!-- npu="910" id3 -->
* Atlas训练系列产品
<!-- end id3 -->

---
Developers, please note that this this article is only a test sample set. Its content is fictional and has no practical meaning

## 新增检测规则扩样

本节为新增检测规则扩样区域（纯增量追加，不改动既有内容，既有行号不变）。

### 公式格式样例

行内公式闭合样例（不应报错）：方程$2+3=5$有两个根。

块级公式混写样例（应报错，定界符须单独成行）：$$5 + 3 = 8$$

行内公式未闭合样例（应报错）：判别式$\Delta为非负数。

块级公式规范样例（不应报错）：

$$
3 + 4 = 7
$$

### 结构串豁免样例（不应报错）

取值范围为(0, 100)，数据shape为(2, 3, 4)，温度区间为[-20, 50]。

删除线语法样例（不应报错）：~~旧版本已废弃~~。

### 表格列数样例（应报错，超过9列）

|参数|说明|类型|必选|默认值|取值范围|单位|精度|示例|备注|
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|alpha|学习率|float|是|0.001|(0, 1)|无|高|0.01|无|

### 标题手工序号样例（应报错）

## 1. 手工序号标题样例

### 快捷键与波浪号样例（应各报一次）

保存文件可使用快捷键Ctrl+S，另支持Shift + N组合，适用核数为2~8个。

## 新增检测规则扩样三（P2语义规则）

本节为P2语义规则扩样区域（纯增量追加，不改动既有内容，既有行号不变）。

### 句末标点样例（应报错：短语与句子混合未统一加句号）

- 输入张量
- 输出张量
- 该参数控制算子是否启用近似计算模式。

### 感叹号样例（应报错：非警告语境使用感叹号）

这个工具非常好用！性能提升很明显！

### 书名号样例（应报错：引用手册未用书名号包裹）

安装步骤请参考CANN软件安装文档或访问官网。

### 单位符号样例（应报错：缩写单位复数）

磁盘容量为10GBs，数据传输速率为5Gbps。

### 锚点样例（应报错：引用表格未用锚点链接）

参数详细说明见表1。

### 链接形式样例（应报错：仓内链接使用绝对URL）

仓内绝对链接样例：详见[使用约束](https://gitcode.com/cann/cann-obp-1128/blob/master/README.md)的说明。

文档内锚点样例（不应报错）：详见[主要功能](#主要功能)章节。

### 引用块语义样例（应报错：NOTE块承载警告内容）

> [!NOTE]注意
> 如不避免，可能导致设备损坏。

### 无注释代码块样例（应报错：40行以上整块无注释，与rules.md阈值一致）

```python
import torch
import torch_npu


def run_add_example():
    input_tensor = torch.randn(100, 200)
    output_tensor = torch_npu.npu_add(input_tensor.npu(), approximate='none')
    return output_tensor


def print_result():
    tensor = run_add_example()
    print(tensor.shape)
    print(tensor.dtype)
    print(tensor.size())
    print(tensor.dim())
    print(tensor.element_size())
    print(tensor.numel())
    print(tensor.is_contiguous())
    print(tensor.device)
    print(tensor.requires_grad)


def verify_result():
    tensor = run_add_example()
    assert tensor.shape[0] == 100
    assert tensor.shape[1] == 200
    assert tensor.dtype == torch.float32
    assert tensor.device.type == 'npu'
    assert tensor.dim() == 2
    assert tensor.numel() == 20000
    assert tensor.is_contiguous() is True
    assert tensor.element_size() == 4
    assert tensor.size() == torch.Size([100, 200])
    assert tensor.requires_grad is False
    return True


def summarize_result():
    tensor = run_add_example()
    total = tensor.numel()
    dims = tensor.dim()
    channels = tensor.shape[0]
    width = tensor.shape[1]
    size_bytes = total * tensor.element_size()
    print(total, dims, channels, width, size_bytes)
    return size_bytes


def loop_result():
    for i in range(3):
        tensor = run_add_example()
        print(i, tensor.shape, tensor.dtype)
    for j in range(3):
        tensor = run_add_example()
        print(j, tensor.size(), tensor.dim())
    return True


if __name__ == "__main__":
    print_result()
    verify_result()
    summarize_result()
    loop_result()
```

### 图片文件命名样例（前三个应报错，最后一个不应报错）

![架构图](架构示意图.svg)

![流程图](my.image.svg)

![超长名称图](aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.svg)

![规范命名图](ci_dailydetail.svg)

### 结构串全角误用样例（应报错）

取值范围为（0，100），数据shape为（2，3，4）。

### API 文档一致性样例（应触发参数完整性与调用一致性检查）

函数原型：

```c
int32_t AddExample(const float *x, const float *y, float *out);
```

参数说明：

|参数名|输入/输出|说明|
| --- | --- | --- |
|x|输入|第一个输入张量的指针。|
|y|输入|第二个输入张量的指针。|

调用示例：

```c
int32_t ret = AddExample(x, y, out, num);
```

### 全角数字样例（应报错）

流水线深度为１６级，批量大小为３２。

### 表图编号连续性样例（应报错：编号跳跃）

**表3** 自定义参数说明

|参数|类型|说明|
| --- | --- | --- |
|mode|字符串|运行模式。|

**图3** 运行流程

![运行流程](run_flow.svg)

## 新增检测规则扩样四（产品型号命名合规）

本节为产品型号命名合规检查扩样区域（纯增量追加，不改动既有内容，既有行号不变）。

规范命名样例（不应报错）：Ascend 960PR&960DT系列产品、Ascend 950PR&950DT系列产品、Atlas A3系列产品、Atlas A2系列产品、Atlas 200I/500 A2推理产品、Atlas推理系列产品、Atlas训练系列产品、IPV350、Hisilicon5162A、KirinX90处理器系列产品、Kirin9020处理器系列产品、Kirin9030处理器系列产品、Kirin9050处理器系列产品、KirinDev0001处理器系列产品、KirinDev0002处理器系列产品、KirinDev0003处理器系列产品。

型号变体样例（应报错，每行一处变体）：

- 变体一：Ascend 950。
- 变体二：950PR系列。
- 变体三：Ascend 950PR。
- 变体四：Atlas A3系列。
- 变体五：A2系列产品。
- 变体六：Ascend950。
- 变体七：950PR & 950DT。
- 变体八：Ascend 950PR/950DT系列产品。
- 变体九：Kirin 9020。
- 变体十：IPV 350。
- 变体十一：5162A。
- 变体十二：Atlas 200I/500 A2。
- 变体十三：麒麟9020。

## 新增检测规则扩样五（源工具双扩展名与HTML注释例外）

本节为filename-check图片命名与punctuation-check缺少空格的例外口径扩样区域（纯增量追加，不改动既有内容，既有行号不变）。

源工具双扩展名命名样例（不应报错，drawio/Excalidraw/Mermaid/PlantUML绘图工具导出图片的惯用命名，源工具标识属合法文件名组成部分）：

![预分配流程](pre_allocation_2.drawio.svg)

![绘制板](my_diagram.excalidraw.svg)

![架构总览](arch_overview.mmd.svg)

![类图](class_diagram.puml.svg)

单行HTML注释样例（不应报错，注释中的尖括号为标记语法而非数学符号）：

<!-- end id9 -->

<!-- start id1 -->

<!-- 表3位置标签 -->

行内嵌入与跨行HTML注释样例（不应报错）：

This is a paragraph <!-- end id9 --> with inline comment.

<!-- start id2
this is a multiline comment line with x>y and a=b
-->

正文提及双扩展名文件名样例（不应报错，drawio/excalidraw为合法扩展名）：

请编辑pre_allocation.drawio.svg源文件后重新导出。

双下划线宏命名样例（不应报错，下划线是标识符组成字符而非标点符号）：

支持__NPU_ARCH__宏定义于头文件中，取值为3510或9201。

代码块内CPP流输出与模板样例（不应报错，代码块内的尖括号为运算符或模板语法，跳过尖括号栈式匹配）：

```cpp
std::cout << (passed ? "[Success] asc_copy_gm2ub passed." : "[Failed] asc_copy_gm2ub failed.") << std::endl;
std::vector<int> vec;
std::map<std::string, int> m;
vec.push_back(1);
m["key"] = vec.size();
```

代码块内多行函数签名样例（不应报错，代码块内容整体不检查，跨行括号配对由code_lint跨行栈承接）：

```c
__aicore__ inline void asc_copy_gm2ub(__ubuf__ void* dst,
                                      __gm__ void* src,
                                      uint32_t size)
```

版本号约束结构串样例（不应报错，比较符号后跟版本号属结构串而非数学运算）：

前置条件：安装CANN包且版本不低于9.1.0方可运行。

| 组件 | 版本要求 |
| --- | --- |
| CANN | >=9.1.0 |
| Python | >=3.9 |

连续标点对照样例（应报错）：

请检查配置文件。。确认无误后执行。

对照样例（应报错，非源工具标识的点号仍判定为非法字符）：

![流程图](my.badname.svg)

对照样例（应报错，图片名含半角括号）：

![流程分支](flow(1).svg)
