# 范式资料维护

每个范式提供独立的场景判定、算法模型和实现约束。现有结构参考 [Broadcast](broadcast/patterns.md)、[Reduction](reduction/patterns.md) 与 [Contraction](contraction/patterns.md)。[Quantization](quantization/patterns.md) 是量化知识路由而非独立范式：挂在主范式上，不自带模板体系，结构差异见 [paradigm-dev-rules.md](paradigm-dev-rules.md) §7.1。

修饰范式（Stateful）与补充范式（MaskPredicate）的结构差异见 [paradigm-dev-rules.md](paradigm-dev-rules.md) §7 及其 patterns.md 头部的定位声明。

修饰范式 [NumericalStable](numerical_stable/patterns.md) 与 [DynamicShape](dynamic_shape/patterns.md) 向主范式叠加数值稳定化或值依赖契约，不接管主范式流程；结构约定见 [paradigm-dev-rules.md](paradigm-dev-rules.md) §7。

## 开发规则

范式文档的命名、目录、章节骨架与设计契约见 [paradigm-dev-rules.md](paradigm-dev-rules.md)。

## 组织方式

- `patterns.md`：场景判定、语言选择和主题索引。
- `generic/`：语言中立的算法、形状与轴处理、切分、资源和同步模型。硬件层次实例须注明所选布局和能力条件。
- `adapters/<lang>/`：具体语言的能力映射、API 约束、实现方法与可选参考源码。adapter 承接已选算法和参数。
- `common/`：跨范式的公共知识。

只创建有实际内容且能从索引到达的文档。文档按主题拆分；范式与场景名称使用真实名称。

## 注册与校验

1. 在 `routes.yaml` 的 `routes.paradigms` 中登记范式名称和入口路径；入口相对于本 Skill 根目录。
2. 在入口中列出已支持的语言。没有适配层时提供通用算法并标明待确认的语言能力；需要配套运行时或同步时精确引用其事实源，不复制映射。
3. 有参考实现时在 `example-routes.yaml` 按范式和语言登记其真实路径。**阶段性参考实现可例外不登记**——例如仅供性能优化阶段查阅、与教学实现同属一条数据流的性能版（`conv/forward/adapters/ascendc/example/perf/`），不登记以免每次范式命中都重复注入；此类目录须在对应适配层 `index.md` 的阅读路径与消费规则中写明确切入口，并在其 README 开头声明不登记的原因。
4. 检查索引目标存在、内部链接可达，且未知语言不会退回其他语言的实现。
5. 从本 Skill 根目录运行 `python3 -m unittest discover -s tests -v` 验证示例解析和索引行为。
