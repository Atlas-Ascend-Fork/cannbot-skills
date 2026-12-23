# check_npu_tags_removed.py（NPU 排除标签删除完整性检查）

检查指定目录下需要排除的 NPU 标签是否已被 `remove_npu_tags.py` **完全删除**。
用于产品内容删除执行后的完备性自检 / 幂等验证，可直接作为 CI 门禁使用。

## 功能

- 排除标签从 ditaval JSON 文件读取（**手动指定**，如 `tests/ditaval.json`）：取
  `npu` 列表中 `action` 为 `exclude` 的项的 `val`（`val` 支持逗号分隔的多类型，
  按出现顺序去重）；
- 递归扫描目标目录下全部 `.md` 文件（或检查单个 `.md` 文件），用
  `remove_npu_tags.py` 同一套起始标签正则检查残留起始标签的类型列表中
  是否仍含排除标签，**检查口径与删除逻辑完全一致**；
- 只读检查，**不修改任何文件**，不联网（标签范围全部来自 JSON 显式指定）。

检出范围（与 `remove_npu_tags.py` 的删除语义对应）：

| 场景 | 是否计为残留 |
| --- | --- |
| 类型列表仅含排除类型的整块未删 | 是 |
| 混合类型列表改写不彻底（仍含排除类型） | 是 |
| 嵌套子块含排除类型未删 | 是 |
| 纯 include 类型的标签块 | 否（删除工具本就不处理） |

不在检查范围：起始标签格式不匹配（空格等差异与删除工具同样不识别）、无类型
信息的孤立结束标记、npu 标签之外的普通文本。

## 用法

需与 `remove_npu_tags.py`、`update_links.py` 位于同一目录（通过 import 复用其
正则与工具），从任意位置执行均可。

```bash
python3 check_npu_tags_removed.py <ditaval.json> [-d <目录|文件>]
```

| 参数 | 是否可选 | 说明 |
| --- | --- | --- |
| `json` | 必填（位置参数） | ditaval JSON 文件（如 `tests/ditaval.json`），取 `action=exclude` 的 `val` 项为检查目标 |
| `-d, --dir` | 可选 | 目标目录（递归全部 `.md`）或单个 `.md` 文件，默认 `<仓库根>/docs/zh` |

ditaval JSON 格式示例：

```json
{
    "name": "ditaval",
    "npu": [
      {"val": "950", "action": "include"},
      {"val": "x90", "action": "exclude"},
      {"val": "9030", "action": "exclude"}
    ]
}
```

上例的检查目标为 `x90`、`9030`。

检查目标以 ditaval 的 `exclude` 集合为准，须与执行 `remove_npu_tags.py` 删除时实际
使用的标签范围（`--npu` 显式指定或在线获取的缺省范围）**保持一致**，否则结果不具
对账意义：范围偏小则漏报，偏大则把本就不打算删除的类型误报为残留。

## 输出

- **stdout**（结果输出）：
  - 已完全删除：输出 `true`，退出码 0；
  - 存在残留：输出 `false`，随后同步输出未完全删除标签的清单，退出码 1。清单按
    文件与行号排序，每条格式：`- <文件>:<行号> <起始标记原文> (残留: <类型>)`，
    起始标记原文即残留起始标签的完整注释原文（含 `npu="类型列表"` 属性与
    `id数字` 标识、按标准间距），文件路径相对 `-d` 目标根显示（Windows 跨盘符等
    无法取相对路径时回退绝对路径）。
- **stderr**（过程信息）：`[INFO]` 排除标签个数与清单、扫描文件数。
- **退出码**：`0` 已完全删除；`1` 存在残留；`2` 参数/环境错误（JSON 文件不存在、
  JSON 格式错误、缺少 `npu` 列表、无 `exclude` 项、目标不存在、目标不是 `.md`
  文件）。
- **输出编码**：跟随运行环境的区域设置（中文 Windows 重定向/管道默认 GBK，Linux 通常
  UTF-8），清单行含中文。程序解析清单行时请设 `PYTHONIOENCODING=utf-8` 以获得确定的
  UTF-8 输出；仅依赖退出码与首行 `true`/`false`（纯 ASCII）则不受编码影响。

示例（存在残留）：

```
$ python3 check_npu_tags_removed.py tests/ditaval.json -d docs/zh
false

未完全删除标签清单 (共 3 处):
- aclnn/Add.md:7 <!-- npu="x90,9030" id2 -->...<!-- end id2 --> (残留: x90, 9030)
- aclnn/Add.md:11 <!-- npu="950,x90" id3 -->...<!-- end id3 --> (残留: x90)
- ascendc/Softmax.md:17 <!-- npu="kirin1" id5 -->...<!-- end id5 --> (残留: kirin1)
$ echo $?
1
```

示例中每条以省略号连接起始标记及其配对的结束标记，完整示意所指向的标签块；
实际清单仅输出起始标记原文（不含结束标记与块内容）。

完全删除时仅输出一行 `true`（退出码 0），可直接以退出码作 CI 门禁判断。
