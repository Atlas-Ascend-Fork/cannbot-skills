# docs-branch-update 评测样例

本样例用于 docs-branch-update 的 evals 用例, 包含待更新的参考链接与待删除的 NPU 标签。

## 参考链接

gitcode 五条链接为 404 探针: 指向真实仓库 (cann/community、Ascend/apex、cann/pypto-gym)
master 分支的真实文件, 链接本身可直接访问 (组织名非规范写法经 gitcode 大小写规范化
重定向后亦可访问); 替换后的版本分支在 community/apex 不存在 (无 9.x/26.x 分支),
pypto-gym 的 9.1.0/9.2.0 分支内无该文件且无 9.3.0 分支, 替换目标经校验稳定 404,
用于验证 "校验发现 404 时回退该链接修改并在清单中列明" 的行为; 后两条为组织名
非规范写法的探针 (验证组织名忽略大小写仍命中规则)。

- CANN 组织仓: <https://gitcode.com/cann/community/blob/master/README.md>
- Ascend 组织仓: <https://gitcode.com/Ascend/apex/blob/master/README.zh.md>
- PyPTO 示例: <https://gitcode.com/cann/pypto-gym/blob/master/CMakeLists.txt>
- CANN 大写组织名: <https://gitcode.com/CANN/community/blob/master/README.md>
- ascend 小写组织名: <https://gitcode.com/ascend/apex/blob/master/README.zh.md>
- 社区版文档: <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/ops/sample>
- Pytorch 文档: <https://www.hiascend.com/document/detail/zh/Pytorch/latest/model/sample>
- TF 文档: <https://www.hiascend.com/document/detail/zh/TensorFlowCommunity/latest/ops/sample>
- 社区版英文文档: <https://www.hiascend.com/document/detail/en/CANNCommunityEdition/latest/ops/sample>
- Pytorch 英文文档: <https://www.hiascend.com/document/detail/en/Pytorch/latest/model/sample>
- TF 英文文档: <https://www.hiascend.com/document/detail/en/TensorFlowCommunity/latest/ops/sample>

## 产品内容示例

<!-- npu="x90" id1 -->
x90 不允许存在的内容块, 整块删除。
<!-- end id1 -->

<!-- npu="950,x90" id2 -->
混合类型标签块, 移除 x90 后保留本段内容。
<!-- end id2 -->

<!-- npu="x90" id3 -->
外层块开头, 内层嵌套同类型子块需配对删除。
<!-- npu="x90" id4 -->
内层嵌套块。
<!-- end id4 -->
外层块结尾。
<!-- end id3 -->

## 接缝与混合至空示例

接缝示例段落:

<!-- npu="x90" id5 -->
接缝前块内容, 删除后与下方 br 序列形成接缝。
<!-- end id5 -->
<br><br><br>
接缝后文本。

<!-- npu="x90,9030" id6 -->
混合类型标签块, 逐类型移除后列表为空, 整块删除。
<!-- end id6 -->
