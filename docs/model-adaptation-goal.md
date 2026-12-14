# 交付通用模型训练适配 Agent

从冻结的 BASE 训练任务出发，让真实 Agent 使用 `model-adaptation` 和 `precision-alignment`，产出能在 LoongForge 实际训练的 TARGET。由独立 Judge 验收当前候选，不以 Agent 自报、流程结束或 CPU 夹具代替验收。首版完成 `train` 全流程，`training` 保留为别名。Eval、训练子 Scope、长训 checkpoint 恢复和跨模型 Benchmark 不在本 Goal 内。

遵守 [AGENTS.md](../AGENTS.md)、[实现方案](implementation-plan.md)和[验收协议](contracts.md)。以 GigaBrain 0.7 做真实验收，不以它定义公共流程。把入口、采集、指标语义和阈值留在 [GigaBrain 任务包](../recipes/giga-brain07/README.md)；换掉该任务包不修改核心代码。

## 只保留一个训练入口

| 所有者 | 负责的记录和动作 |
| --- | --- |
| Task | 预检、运行或绑定已批准的 BASE、发布和复核 `FrozenTask` |
| 两个训练 Skill | 编辑授权的候选路径；按 Judge 的失败证据定位并修复问题 |
| Clawo | 运行 Goal、Verifier、Router 和 Final Contract；保存节点、会话和运行状态；提供 `show`、`resume`、`cancel` |
| 薄接线 | 将冻结契约编成原生流程，交接当前候选、回执和剩余预算；只有 Clawo 表达不了的领域判定才写本地代码 |
| 可信执行环境和 Launcher | 固定候选快照、隔离运行、关联作业、恢复与清理资源 |
| 独立 Judge | 验证受控产物并写回执。Final Contract 只读取并复核已发布的回执，不启动训练 |

先核实所用 Clawo 版本。单个原生 `clawo goal` 的通用失败重试不能代替两种业务分流；若仍如此，使用原生 Workflow 的 Goal、Verifier 和 Router。复用现有 Task、Judge 和经过实测的 Clawo 接线。不要另写状态机、会话服务、调度器或一套业务 CLI。候选、冻结任务和受保护的回执各有一个权威记录，不复制一份状态来推测进度。

## 逐步验收

按 `A → B → C → D` 交付。每项留下可复跑命令和正反例证据。缺少外部条件时记录阻塞，完成可独立验证的工作，但不跳过验收标记 Goal 完成。

### A. 冻结可信训练任务

范围为 `task/`、任务配置和预检。沿用 Task CLI。预检双环境、入口、资产摘要、允许写入路径、训练窗口、比较规则和预算。BASE 使用实际入口并记录生效配置、实际样本、原始指标及必要产物。冻结后用 `verify` 复核。在隔离副本修改一个绑定输入，必须拒绝；缺少必需资产、权限或 BASE 证据，不得发布正式冻结。先保存原树测试基线，区分旧失败和本次回归。

### B. 在 Clawo 执行两个训练 Skill

范围为 `workflow/`、两个训练 Skill 的交接和相应用例。让真实 Agent 在独立候选工作区读取冻结要求和相应 Skill。先做训练注册、Dataset、Sampler、Model、Trainer 的适配，再由 Runtime 固定候选和实际启动配置。验收以下路径：

| 步骤 | 必须观察到的结果 |
| --- | --- |
| 适配 Gate | 独立 Judge 验证真实构建和训练路径，核对实际 Builder、Sampler、样本顺序和 Rank 分片。当前候选的 Functional、Data、Integrity 全部 PASS 后才进入精度阶段。 |
| 精度 Gate | `precision-alignment` 使用当前回执。若已对齐，不要求无意义改动；有可比差异时，从输入和 RNG、Forward 和 Loss、Backward 和 Optimizer 中定位最早分歧。当前候选须通过四项完整回归。用实际优化器更新及冻结的比较口径，不用舍入日志或步号交集补证。 |
| 修复分流 | 只有当前、已验证且预算允许的业务 FAIL 才能修复。Functional 或 Data 的可修复 FAIL 回适配，只有 Numerics FAIL 回精度。完整回归覆盖新候选，不能继承旧候选 PASS。用可控反例观察每条路由。 |
| 停止和恢复 | 完整性异常、过期或缺失证据、不可比、未运行、资源不明或预算耗尽不能推进。仅契约明确允许的瞬时基础设施错误可有限重试。Clawo 查看、恢复、取消同一 run；Launcher 先查同一提交键，不重复提交，取消后确认进程退出和资源释放。 |
| Final Contract | 只接受当前不可变候选和活跃尝试的完整 PASS 回执。分别验证旧候选、缺项、错误回执和跳过 Final 均不能成功。成功同时要求 `state=completed`、`outcome=verified`、`runContractVerdict.passed=true` 和相符的 Final 回执。 |

可先用 CPU 观察路由和失败行为，但用真实 Clawo Agent 验证两个现有 Skill 的读取和交接。不要为通过演示再造 Skill。

### C. 验收真实执行边界和 GigaBrain 训练

范围为 `judge/` 的可信执行绑定、已有 Launcher 接线和 `recipes/giga-brain07/`。先复用可用的隔离和 GPU 运行设施。候选不能写 BASE、冻结、Judge、回执或作业凭据；在非 GPU 环境先实测权限边界。正式模式不能仅靠一个配置标签开启。若现有设施无法证明隔离或回收，禁止正式启动。

按 [V2 BASE 流程](../recipes/giga-brain07/BASE-v2.md)在 `2816-docker` 确认源码、LoongForge 快照、数据、ckpt、容器环境及正式契约。`/ssd3/weizhihao/add-embodied-model/artifacts` 下的已有资产只读。批准的窗口、次数、GPU 数、墙钟、GPU-hours 和重试上限齐备后，才可在新运行目录启动。此文档不批准 GPU 用量。没有批准记录时不启动，不把 runbook 的建议值当批准；继续非 GPU 工作。

用本次冻结的 BASE 和真实 LoongForge TARGET 跑完短程训练。核对相同样本、训练口径、完成的 optimizer steps 和原始指标。按冻结的 GigaBrain V2 判据验收每个必选步的原始 `total_loss`，并确认两侧的真实产物。旧 V1 或 CPU 结果不能充当本次结果。留一组已知错误和纠正候选的对照；能用已保存的受控证据验证的反例不额外烧 GPU。验收至少一次实际作业的恢复不重提、取消后清理，并把必要的额外用量纳入批准额度。

### D. 收敛入口并提交证据

范围为入口、测试和文档。新路径具备等价回归后，移除被替代的分阶段原型入口和仅服务该入口的夹具，保留能证明契约的少量反例。交付一条正式训练命令和 Clawo 原生查看、恢复、取消命令。从仓库根运行 `./scripts/test.sh core` 和 `./scripts/test.sh all`。把 GigaBrain 任务包从隔离测试树移走后，核心测试仍须通过。

保存源码版本或树摘要、环境版本、批准预算、实际 GPU 消耗、运行 ID、作业 ID、冻结和候选摘要、原始产物路径、阶段回执和 Final 回执。对运行次数和开销先记录旧路径可比基线。新路径不得为重复检查或恢复重复提交同一逻辑作业，且不得超批准额度；CPU 耗时不充当 GPU 基线。正式隔离和 GPU 契约需经负责人确认，预检失败或缺少权限应报告具体证据，不改门槛来换 PASS。

所有必选阶段都有上述证据，且真实 GigaBrain TARGET 的同一候选通过正式 Final Contract，才将该 Goal 标为完成。
