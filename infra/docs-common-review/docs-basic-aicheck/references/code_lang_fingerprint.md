# 代码语言指纹表【判定依据与正反例】

本文件是"代码段正确性检查"子项 7（语言标识与语法匹配）的**判定依据锚点**：子项 7 的指纹命中、歧义剔除与保守不报范围均以本表为准，**表外特征一律保守不报**。本文件在 SKILL.md 步骤 1.2 随子项 7 的筛选结果按需读取。

## 1. 判定方向（不对称原则）

C 是 C++ 的子集（C 代码基本可由 C++ 编译器编译），因此判定**不对称**：

| 代码块标注语言 | 代码实际语法 | 判定 |
| ---- | ---- | ---- |
| C | 使用 C++ 独有指纹（见第 3 节） | 问题 |
| C++ | 纯 C 写法 | **不判定**（子集关系，合法） |
| Python | 使用 C/C++ 互斥指纹（见第 4 节） | 问题 |
| C / C++ | 使用 Python 互斥指纹（见第 4 节） | 问题 |
| 表外语言（java/go/rust/js/ts 等） | 任意 | 不判定（指纹表未覆盖，保守不报） |
| 输出类标识（text/plain/log/json/yaml/ini/diff 等） | 任意 | 不检查（非可执行代码） |
| 无语言标识 | 任意 | 不检查（无判定基准） |

## 2. 语言标识归一化

围栏信息字符串（```c、~~~cpp）与 HTML `<code class="language-cpp">` / `class="lang-cpp"` 中的语言标识按下表归一后再判定；**标识归一后不属于下表任何一族时按表外语言处理（不判定）**：

| 归一族 | 匹配的标识写法（大小写不敏感） |
| ---- | ---- |
| C | `c` |
| C++ | `c++`、`cpp`、`cc`、`cxx`、`hpp` |
| Python | `python`、`py`、`python3`、`py3` |
| 不检查 | `text`、`plain`、`log`、`json`、`yaml`、`yml`、`ini`、`diff`、`bash`、`sh`、`shell`、`console`、`output`、`bash output`、空标识 |

## 3. C++ 独有指纹（标注 C 的代码块命中即候选问题）

以下语法特征在 C（C99/C17）中不存在或无法通过编译，标注 C 的代码块**非注释行**命中任一指纹即为候选问题：

1. **命名空间**：`std::` 限定、`namespace <名> {`、`using namespace`、`using std::`。
2. **C++ 标准库头文件**：`#include <iostream>`、`<vector>`、`<map>`、`<string>`、`<memory>`、`<algorithm>`、`<functional>`、`<utility>`、`<array>`、`<list>`、`<set>` 等 STL 头。
3. **流对象与流语法**：`cout`、`cin`、`cerr`、`endl`（与 `<<`/`>>` 流插入组合出现时高置信）。
4. **类与面向对象**：`class <名> {` 类定义、访问修饰符 `public:`/`private:`/`protected:`、`virtual`、`friend`、构造/析构函数、`this->`、`operator` 重载定义。
5. **模板**：`template <typename T>`、`template <class T>`。
6. **引用语义**：引用形参/返回（`int& x`、`Type&` 作形参或返回类型；注意与位与运算 `a & b`、取地址 `&x` 区分，区分不清时保守不报）。
7. **动态内存**：`new <类型>` 表达式、`delete <指针>` 表达式（注意 C 中 `new`/`delete` 可作普通标识符，如 `new_size`，见第 5 节歧义处理）。
8. **异常**：`try`/`catch`/`throw`。
9. **lambda**：`[捕获](参数)` 形式。
10. **类型推导与范围 for**：`auto x = ...`（变量定义处）、`for (auto x : 容器)`。
11. `nullptr`（C23 前无，CANN 文档语境按 C99/C17 判定为 C++ 特性）。

## 4. Python/C 互斥指纹（双向判定）

标注 Python 的代码块命中左列指纹、或标注 C/C++ 的代码块命中右列指纹，即为候选问题：

| Python 代码块内的 C/C++ 指纹 | C/C++ 代码块内的 Python 指纹 |
| ---- | ---- |
| `#include` 预处理指令 | `def <名>(...)`: 函数定义 |
| `int main(...)` 等 C 函数签名 + `{}` 块 | `import <模块>` / `from <模块> import` |
| 类型声明语句（`int x = ...;`、`char*`、`float`/`double` 声明） | `self.` 成员访问 |
| 行尾分号（多行密集出现，辅助信号，不单独定案） | `elif` |
| `printf`/`fprintf`/`memcpy`/`malloc` 等 C 标准库调用 | `print(...)` 作为语句（与 C 的 `printf` 区分） |
| 指针语法（`*x` 解引用、`&x` 取地址、`Type*` 声明） | `len(` 作为内建调用 |
| `for (i = 0; ...)` 三段式 for | `class <名>:` 冒号类定义 |

## 5. 伪指纹与歧义处理（命中也不得报告）

**一、C99/C17 合法语法——不得作为 C++ 指纹**（标注 C 命中以下特征不报）：

1. `//` 行注释（C99 起合法）。
2. `bool`/`true`/`false`（`#include <stdbool.h>`，C99 合法）。
3. `stdint.h` 类型：`uint8_t`/`int32_t`/`int64_t` 等（C 标准库）。
4. 语句中间声明变量（C99 合法）。
5. `inline`、`restrict`（C99 关键字）。
6. C 标准头：`stdio.h`/`stdlib.h`/`string.h`/`math.h`/`stddef.h`/`stdint.h`/`stdbool.h`。
7. `struct`/`typedef struct`/`enum`/`union`/`const`/`static`/`extern`/`volatile`/`sizeof`（两语言共有核心语法）。

**二、标识符巧合——歧义指纹保守不报**：

C 允许将 C++ 关键字用作普通标识符（C89 起合法）。以下情形属于合法 C 代码，命中指纹也不报，判定时须逐字核对语义：

- `int new_size = 0;`（`new` 是标识符前缀，非 new 表达式）。
- `int class_id = 1;` / `char *template_name;`（作普通变量名，非定义语句）。
- `delete_file(path);`（普通函数调用，非 delete 表达式）。

区分依据：指纹须以**语法结构形态**命中（`new <类型>`、`class <名> {`、`delete <指针>;`），仅词面出现不算命中。

**三、仅注释内提及不报**：

代码本体未使用、仅出现在注释中的他语言特性（如 C 代码块注释写"如需 C++ 版本可使用 std::vector"）不判定。

## 6. 正反例

### 反例1 - 标注 C++ 含纯 C 写法（不报，子集合法）

```cpp
#include <stdio.h>
int main(void) {
    printf("hello\n");
    return 0;
}
```

**标注 C++、内容为纯 C：C 是 C++ 子集，合法代码，不报。**

### 反例2 - C 代码块命中伪指纹（不报，C99 合法）

```c
// 初始化配置
bool ret = true;    /* C99 stdbool，合法 */
int32_t count = 0;  /* stdint.h 类型，合法 */
```

**`//` 注释、`bool`、`int32_t` 均为 C99 合法语法，不作 C++ 指纹，不报。**

### 反例3 - 标识符巧合（不报）

```c
int new_size = 0;
int class_id = 1;
```

**`new_size`/`class_id` 为普通标识符，非 `new` 表达式或 `class` 定义，不报。**

### 反例4 - 注释内提及（不报）

```c
/* 本示例为 C 版本，C++ 版本可使用 std::vector */
int arr[10] = {0};
```

**`std::vector` 仅出现在注释中，代码本体未使用，不报。**

### 正例1 - 标注 C 使用 C++ 语法（报）

```c
#include <iostream>
int main() {
    std::cout << "hello" << std::endl;
    return 0;
}
```

**标注 C 但使用 `<iostream>` 头与 `std::cout` 流语法（C++ 独有指纹 2、3），C 编译器无法编译，报语言标识与语法不匹配。**

### 正例2 - 标注 C 使用类与模板（报）

```c
template <typename T>
class MyContainer {
public:
    T data;
};
```

**标注 C 但使用 `template`/`class` 定义（C++ 独有指纹 4、5），报语言标识与语法不匹配。**

### 正例3 - 标注 Python 使用 C 语法（报）

```python
#include <stdio.h>
int main(void) {
    printf("hello\n");
    return 0;
}
```

**标注 Python 但内容为完整 C 程序（`#include`、`int main`、`printf` 互斥指纹），报语言标识与语法不匹配。**

### 正例4 - 标注 C 使用 Python 语法（报）

```c
def process_data(items):
    for item in items:
        print(item)
```

**标注 C 但使用 `def`/`print` Python 语法（互斥指纹），报语言标识与语法不匹配。**
