# 上游参考与探针记录

本文记录固定上游源码和已有探针，用于解释设计依据。它不是本项目的正式验收证据。当前架构见[架构与边界](implementation-plan.md)，运行条件见 [GigaBrain 手册](../../recipes/giga-brain07/README.md)。

| 参考项目 | 固定提交 | 用法 |
| --- | --- | --- |
| [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/f55512babed53dbe80f81c76eebcbf94b439b44a) | `f55512babed53dbe80f81c76eebcbf94b439b44a` | Frame & Freeze、正确与错误对照、受保护的 Judge 和真实入口 |
| [Claw Orchestrator](https://github.com/Enderfga/claw-orchestrator/tree/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f) | `0bcd690ddfa4f67ad89a09f88ce47dbf264c982f` | Clawo 8.6.0，Workflow、Goal、Verifier、Resume 和 Evidence |
| [add-embodied-model](https://github.com/Zachary-wW/add-embodied-model/tree/16270e6bbea29d967740cbb2303b213e5a7201f7) | `16270e6bbea29d967740cbb2303b213e5a7201f7` | 模型适配、精度对齐、验证工具和历史语义 |
| [LoongForge](https://github.com/baidu-baige/LoongForge/tree/d117ed99f3d65bdfbd057c21f36e99c2b95b0919) | `d117ed99f3d65bdfbd057c21f36e99c2b95b0919` | 本轮训练源码调查快照，不代表实际验收时的 Docker checkout |

## RBA 的冻结与数值验收

RBA 先跑可复现的基线，再冻结验收。其 `goal/clawo/run.sh` 把 Judge 文件摘要带入 Contract 参数，`accept.py` 验收后可追加真实训练路径检查。这些做法对应本项目的冻结和候选绑定流程。RBA 的性能门槛和统计规则依据同框架优化任务，本项目需要冻结跨框架训练语义、参数映射和判定规则。仓库根目录未发现许可证文件，采用方法参考。直接复用代码前核对授权。 [方法文档](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/docs/methodology.md) · [Contract 构建](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/goal/clawo/run.sh) · [数值工具](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/f55512babed53dbe80f81c76eebcbf94b439b44a/numerics)

## Clawo 的能力和集成边界

- Workflow 节点恢复采用至少一次执行。Goal 节点支持传入 `threadId` 和从检查点恢复。跨阶段线程交接和回退由 Workflow 集成测试覆盖。 [Workflow 参考](https://github.com/Enderfga/claw-orchestrator/blob/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f/skills/references/workflow.md)
- Command Check 默认按 `exit == 0` 判定。Router 可读取节点成败和成功节点的结构化输出。命令的非零退出会使该 Check 失败，领域状态需通过正式回执传递。 [Command Check](https://github.com/Enderfga/claw-orchestrator/blob/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f/src/verify/runner.ts#L93-L115) · [Router 条件](https://github.com/Enderfga/claw-orchestrator/blob/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f/skills/references/workflow.md#routing-is-not-an-expression-language)
- Contract Fingerprint 记录命令及其参数等声明。Task 冻结准备工具、声明的探针和环境清单等输入。Runtime 在启动时另行绑定 Judge 和 Workflow 摘要。 [Fingerprint 定义](https://github.com/Enderfga/claw-orchestrator/blob/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f/skills/references/verification.md#L343-L362)

### 8.6.0 本地探针

在独立临时目录安装 npm 发行包 `@enderfga/claw-orchestrator@8.6.0`，使用 Node.js 22.23.3 运行。探针用 `RunKernel` 和默认 Verifier、Router，Command Check 运行 Node 子进程返回指定退出码。含 Agent 终点的探针用空操作执行器。该实验未调用模型。 [上游内核用例](https://github.com/Enderfga/claw-orchestrator/blob/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f/src/__tests__/kernel/engine.test.ts)

| 场景 | state | outcome | runContractVerdict.passed |
| --- | --- | --- | --- |
| 最终命令 exit 0 | completed | verified | true |
| 最终命令 exit 2、3 或 4 | failed | refuted | false |
| 路由跳过最终 Verifier，无阶段 PASS | failed | unverified | 缺失 |
| 路由跳过最终 Verifier，最后执行的阶段 Verifier PASS | failed | verified | 缺失 |
| 阶段 Verifier PASS 后跳过最终 Verifier，最后运行 Agent 夹具 | failed | unverified | 缺失 |
| 最终命令 exit 1，随后阶段 Verifier PASS | failed | refuted | false |

跳过最终 Verifier 的三个运行都报告 `the workflow declares an acceptance contract, but the run ended without running it`。最后运行阶段 Verifier 的场景保留了 `outcome=verified`。集成方需要核对最终运行状态、Final Contract 判定和当前候选的正式 `accept` 回执。部署前需通过 HTTP 提交相同场景并复测，固定实际包版本和校验值。 [上游完成条件](https://github.com/Enderfga/claw-orchestrator/blob/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f/skills/references/workflow.md#completion)

另用阶段 Verifier 失败、inline 路由谓词和原生 Router 做了分支探针。谓词夹具对业务 FAIL 返回 0，对 ERROR 和 NOT_RUN 返回 1。只有 FAIL 进入修复节点，三个用例最终都因 run-level Contract 失败而结束。正式回执的权限、身份绑定和长流程重放仍需生产环境验证。 [Router 实现](https://github.com/Enderfga/claw-orchestrator/blob/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f/src/kernel/nodes/router.ts) · [启动接口](https://github.com/Enderfga/claw-orchestrator/blob/0bcd690ddfa4f67ad89a09f88ce47dbf264c982f/src/embedded-server.ts#L1396-L1409)

## 现有 Skill 和 LoongForge 工具

| 证据 | 实施决定 |
| --- | --- |
| 原 `validate-loop` 要求 `registration` 和 `train_loss`，独立输入 checksum 可选；原 `run.py` 对 `pass` 和 `not_run` 都返回 0 | 复用检查意图和经验证的探针，不复用退出码作为验收。[验证规则](https://github.com/Zachary-wW/add-embodied-model/blob/16270e6bbea29d967740cbb2303b213e5a7201f7/plugins/add-embodied-model/skills/add-embodied-model/references/validate-loop.md) · [原验证入口](https://github.com/Zachary-wW/add-embodied-model/blob/16270e6bbea29d967740cbb2303b213e5a7201f7/plugins/add-embodied-model/skills/add-embodied-model/scripts/run.py#L424-L469) |
| `check_train_loss.py` 的 `--loss-tol` 对声明标量用 `<=` | 不直接用于 GigaBrain 的单指标严格 `< 0.01`，以任务声明为准。[比较实现](https://github.com/Zachary-wW/add-embodied-model/blob/16270e6bbea29d967740cbb2303b213e5a7201f7/plugins/add-embodied-model/skills/add-embodied-model/scripts/check_train_loss.py#L200-L298) |
| 旧 Rule 1 固定 XVLA 平铺目录。LoongForge `build_dataset_by_strategy` 对缺失或未知策略回退默认 Builder | 分开验证 Builder、Sampler 和实际样本，不能用配置字符串证明路径命中。[旧 Rule 1](https://github.com/Zachary-wW/add-embodied-model/blob/16270e6bbea29d967740cbb2303b213e5a7201f7/plugins/add-embodied-model/skills/model-adaptation/rules/01-dataset-sampling-alignment.md) · [Dataset Builder](https://github.com/baidu-baige/LoongForge/blob/d117ed99f3d65bdfbd057c21f36e99c2b95b0919/loongforge/embodied/data/datasets/dataset_builder.py) |
| GigaBrain [#305](https://github.com/baidu-baige/LoongForge/pull/305) 合入标准 `FinetuneTrainer` 和共享 `LeRobotV3Dataset`；[#331](https://github.com/baidu-baige/LoongForge/pull/331) 提供训练示例。LingBot [#211](https://github.com/baidu-baige/LoongForge/pull/211) 因 tensor-wise optimizer 与 teacher pipeline 扩展 Trainer | 优先复用已有组件，按实际模型决定扩展；示例默认 8 卡配置不是短程对照配方。 |
| [LoongForge 回归解析器](https://github.com/baidu-baige/LoongForge/blob/d117ed99f3d65bdfbd057c21f36e99c2b95b0919/tests/embodied/execution/metrics.py) 支持 stdout 回退和恢复时的重复步 | 参考结构化记录的格式；正式 Judge 须拒绝冲突或重复的必选证据，不能用舍入日志补全。 |

复用[固定版本的训练 Skill](https://github.com/Zachary-wW/add-embodied-model/tree/16270e6bbea29d967740cbb2303b213e5a7201f7/plugins/add-embodied-model/skills)时保留 Apache-2.0 许可信息。审查 `check_registration.py`、`check_train_loss.py`、`report.py` 和探针的输入、出处及反例。`guard-base-readonly.py` 只补充编辑器提示；正式路径用只读挂载或已有权限设施。

## 探针与当前测试的边界

以上记录以表中固定提交和 Clawo 8.6.0 为准。当前仓库的 [CPU 集成测试](../local-cpu-testing.md) 另行覆盖 Clawo Runner 启动、阶段路由、证据关联和中断恢复，使用替代的 Goal 执行器和设备夹具。真实 Agent、Linux 多用户隔离、GPU 作业回收和双环境训练仍需按部署验证。
