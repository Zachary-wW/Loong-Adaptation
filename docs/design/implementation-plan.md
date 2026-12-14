# 架构与边界

Loong-Adaptation 把一次 LoongForge 模型适配拆成准备、冻结、执行和验收。业务方法放在 Skill 中，退出状态和恢复交给 Clawo，模型差异留在 recipe 或候选快照中，正式结论只由独立 Judge 根据受保护证据产生。

## 设计目标

- 让 Agent 从真实源码和真实配置开始工作，不依赖文件名猜测训练入口。
- 让 BASE、候选、环境和比较规则在执行前冻结，执行后可以重新校验。
- 让模型入口、采集器和阈值保持可替换，公共层不随模型数量增长。
- 让失败修复绑定当前候选和当前证据，旧的 PASS 不会自动继承。
- 让每次运行留下可以离线审阅的任务、候选、原始产物和回执。

## 系统层次

| 层 | 负责 | 不负责 |
| --- | --- | --- |
| `goal/` | 只读检查、问题记录、确定性任务生成 | 启动训练、冻结任务、签发回执 |
| `task/` | 契约校验、BASE、Freeze、TARGET 证据 | 编辑候选、判断业务是否修复 |
| `goal/workflow/` | Clawo 编排、候选快照、路由和恢复 | 复制 Clawo 状态机、启动模型训练 |
| `judge/` | Functional、Data、Numerics、Integrity、Final Contract | 修改候选、启动 collector 或 GPU |
| `scripts/delivery/` | 回放已有证据，在临时副本验证补丁并生成交付目录 | 执行证据包代码、改写工作树、重新验收 |
| `skills/` | 适配、精度和 Eval 的领域方法 | 写入某个模型的默认入口或阈值 |
| `recipes/` | 一个模型的环境、入口、采集和判据 | 被公共模块导入或按模型名分支 |

仓库外还依赖任务所有者提供的 Python 环境、模型权重、数据集、GPU、容器、sandbox、调度器和受保护存储。这些设施是运行前提，不是本仓库自动提供的默认能力。

## 目录约定

`goal/` 放任务生成入口和 Clawo 编排。子包 `goal/workflow/` 负责运行与恢复，`task/` 和 `judge/` 分别负责证据采集和独立验收。离线回放与打包工具放在 `scripts/delivery/`。运行时从仓库根目录使用 `python3 -m goal.workflow` 和 `python3 -m scripts.delivery`。

公共测试统一放在 `tests/`，按 Task、Judge、Workflow 和跨模块集成分组。模型测试随 `recipes/<model>/tests/` 一起维护。新增公共测试无需修改 `scripts/test.sh`。本地检查输出和交付回放按运行编号归入 `runs/`，审计日志放入 `.audit/`，两者都不提交。

## 数据流

```text
基础模型输入
  -> inspection.json + questions.yaml
  -> owner-reviewed analysis
  -> task.yaml + task.sha256
  -> Task preflight
  -> BASE
  -> FrozenTask
  -> Clawo Workflow
  -> Skill adaptation / precision
  -> Judge receipts
  -> Final Contract
  -> Candidate patch + raw evidence + delivery report
```

`goal inspect` 只读。它记录输入摘要、源码候选、环境观察、资产摘要和需要所有者决定的字段。`goal formulate` 重新校验这些身份，用现有 Task Schema 生成 `task.yaml`，并在输出中明确 `formal_acceptance: false`。

`task prepare` 使用真实 BASE 入口。冻结记录包含契约、输入摘要、环境、启动参数、样本计划、原始 BASE 产物、比较规则、预算和生成的 `GOAL.md`。已有输出目录不复用。

Workflow 只在实际运行中绑定冻结任务、当前候选、Judge 和受保护 Runtime。修改后的候选获得新的快照和身份。每轮修复消耗一次 `max_repair_rounds` 额度，失败类型决定回到哪个 Skill。

## 权威记录

| 记录 | 所有者 | 关键内容 |
| --- | --- | --- |
| `inspection.json` | `goal` | 输入身份、源码发现、环境、资产和问题 |
| `task.yaml` / `formulation.json` | `goal` | 已校验任务和准备元数据 |
| `FrozenTask` | `task` | 已发布 BASE、契约摘要和完整产物清单 |
| `run.json` | Runtime | 当前候选、活动 attempt、Judge 与 Workflow 绑定 |
| Candidate snapshot | Runtime | 不可变文件树和有效启动配置 |
| Workflow state | Clawo | 节点、路由、会话、恢复和运行级 Contract |
| `receipt.json` | Judge | 检查、候选、attempt、原始产物和判定 |
| TARGET record | `task target` | GPU guard、collector、原始产物和候选指纹 |
| Delivery manifest | `delivery` | 输入、输出和交付工具的可复核摘要 |

状态只保存在权威记录中。Handoff、报告和 `WORK_LOG.md` 从这些记录派生，避免用重复状态推测进度。

## Task 契约

Task 支持 `train`，`training` 保留为别名。冻结阶段为 `adaptation` 和 `precision`，必选检查为 `functional`、`data`、`numerics`、`integrity` 和 `final_contract`。

契约固定以下事实：

- 原生训练入口、工作目录、参数占位符和环境白名单。
- BASE 与 TARGET 解释器、环境清单和版本化资产。
- seed、精度、微批、world size、梯度累积、optimizer、scheduler 和 step window。
- 每个 rank 的样本 ID、顺序和分片。
- 指标含义、比较规则、BASE/TARGET 次数和容差。
- GPU 数、GPU-hours、墙钟、BASE 次数和修复轮数。
- 相对转换、写入范围、冻结输出和不可变输入之间的边界。

路径、摘要、未知字段、重复 YAML key、预算和正式证据模式都不能由候选自行放宽。`local_fixture` 只允许零 GPU 和 `formal_acceptance: false`。正式 TARGET 证据必须由 `task target` 从 v2 `official_base` freeze 生成。

## 适配与精度

`model-adaptation` 负责把 BASE 的 Dataset、Sampler、Transform、Network、Trainer 和分布式启动接入 TARGET。它需要证据说明实际命中哪个 Builder、Sampler 和训练入口，而不是只改配置字符串。

`precision-alignment` 从已冻结的输入、RNG、Forward/Loss、Backward、optimizer 和 scheduler 逐步定位最早差异。没有可比差异时不要求无意义修改，有差异时使用同一候选的完整回归。

适配阶段检查 Functional、Data、Integrity。精度阶段复核这三项并检查 Numerics。Functional 或 Data 的可修复 FAIL 回到适配。只有 Numerics FAIL 回到精度。完整性错误、过期或缺失证据、不可比、未运行和预算耗尽不能进入修复。

## Judge 与恢复

Judge 接收受保护 Runtime record 中的任务、候选和检查 ID。它读取冻结契约与受控产物，不接受命令行覆盖候选、入口或启动参数。

回执绑定当前候选、attempt、检查、Task freeze、Judge 源码摘要和原始文件摘要。候选变化后，旧回执保留为历史记录，不参与当前验收。Final Contract 只在当前候选的全部必选检查为 PASS 时发布。

Clawo 负责 Workflow 节点和会话恢复。Launcher 在提交 GPU 作业前持久化稳定键，恢复时先查询同一逻辑作业。查询结果不确定、作业状态冲突或清理未确认时阻塞，不重复提交。

## 证据边界

CPU 夹具可以验证 Schema、路径、路由、回执、过期和负例。它不能证明：

- GPU 设备、驱动、显存和网络可用。
- 容器挂载和真实数据可以读取。
- LoongForge TARGET 可以完成真实训练。
- TARGET 与 BASE 数值一致。
- 生产候选隔离、调度、身份和资源回收有效。

正式结论只来自当前候选在批准环境中产生的受保护 TARGET 证据，以及 Judge 对同一记录链的复核。

## 扩展新模型

新增模型时创建独立 `recipes/<model>/`，在其中放置入口、配置变换、样本和采集逻辑、指标映射、阈值、案例说明和测试。Recipe 可以引用自己的包名和模型名，公共模块只能通过契约消费它。

删除一个 recipe 后，`./scripts/test.sh core` 必须仍能通过。`./scripts/test.sh all` 自动发现所有 `recipes/*/tests/`，新增或删除 recipe 不修改测试脚本。

模型来源、固定版本、许可和探针记录见[参考源码与探针记录](source-review.md)。正式验收要求见[适配目标与验收边界](model-adaptation-goal.md)和[接口与验收协议](../contracts.md)。
