# 接口与验收协议

本文定义[系统架构](design/implementation-plan.md)和交付协议。当前支持 `train` Scope 的 `local_fixture` CPU 回执，以及受保护 `official_target` TARGET 证据路径。任务准备见[任务 CLI 参考](../task/README.md)，两个训练 Skill 的 CPU 实跑入口见[两阶段 CPU 训练](../goal/workflow/README.md#run-both-training-skills-on-cpu)。

GigaBrain 3.5B 曾在真实 8 卡环境完成历史 Final Contract。该记录只能按归档身份回放，当前交付复放为 `BLOCKED`，当前验收为 `NOT_PROVEN`。子 Scope、生产级多租户候选 Sandbox、集群调度和长训恢复不在当前范围。测试中的 fake bubblewrap、fake `nvidia-smi` 和 CPU collector 不证明 GPU 结果。Clawo 上游已观察行为见[参考源码与探针记录](design/source-review.md)。

## 流程和状态归属

```mermaid
flowchart LR
  I[任务输入] --> F[Prepare 与 Freeze]
  F --> W[Clawo Workflow]
  W --> M[适配与阶段 Gate]
  M --> P[精度修复与回归 Gate]
  P -->|同候选检查通过| J[Run-level Final Contract]
  J --> A[交付当前候选与证据]
  P -->|结构性问题| M
```

| 权威记录 | 所有者 | 内容 |
| --- | --- | --- |
| `TaskSpec` → `FrozenTask` | 可信任务准备侧 | 契约版本、Scope、双环境、入口与采集器、BASE、采集与比较规则、预算 |
| `RunBinding` | 可信 Runtime | `run_id`、`freeze_digest`、生效的 Workflow、Judge、采集器、证据模式与 Final Contract 版本 |
| Workflow Run | Clawo | 节点、路由、会话、检查点、运行状态与 Verifier Evidence |
| `CandidateBinding` | Runtime 与 Git | 不可变快照和有效启动配置 |
| Receipt | 独立 Judge | 实际检查结果与候选、任务、作业、原始产物的绑定 |
| `Attempt` / GPU Job | 调度器与 Launcher | 逻辑尝试、提交键、作业 ID、所属运行、状态和尝试目录 |
| Handoff | Runtime | 从以上记录派生的当前阶段、失败、预算、候选、证据和作业 |
| WORK_LOG | Agent | 实验和修复历史，供人工与新会话参考 |

Agent 可修改授权路径下的 TARGET、WORK_LOG 和 Debug 产物。正式检查使用 Runtime 固定的候选快照和命令。候选进程在独立执行环境内运行，写入尝试目录。Judge 通过受控采集通道读取产物并独占正式回执写权限。正式验收前绑定 TARGET 入口及参数，验证实际框架入口、候选路径和环境，验收期间禁止替换。冻结内容、回执目录和作业凭据由可信身份或集群权限保护。检查程序使用固定参数数组和环境白名单。

## Task Contract 与 Scope

GigaBrain 任务包会把 V3.1 输入绑定为 `train`，保留 `target_launch.status: pending_candidate`；输入和生成的 `task.yaml` 不同，见[运行手册](../recipes/giga-brain07/README.md)。`train` 为公开入口，`training` 为别名，先后运行适配和精度两个阶段。训练子 Scope 不在当前 CLI 中暴露；旧 `all` 不再作为新入口解释。Eval 与跨模型 Benchmark 不属于当前范围。

| Scope | 阶段 | 必选业务检查 |
| --- | --- | --- |
| `train` / `training` | 适配、精度 | Functional、Data、Numerics |
| `adaptation` | 适配 | Functional、Data |
| `precision` | 精度 | 既有 TARGET 功能前置检查、Functional/Data 回归、Numerics |
| `data` | 数据 | Data；按契约验证声明的数据要求 |

所有 Scope 还要求 Integrity 和 Final Contract。Prepare 展开并冻结 `required_checks`，其中每个 Check ID 唯一；按检查需要采集 BASE。旧记录按自身契约版本解释。子 Scope 通过不等于完整训练通过。

Prepare 验证路径、入口、环境、资产、授权写入边界、资源预算和 Scope 前置条件。声明须采集 BASE 时，使用真实入口记录生效的 batch、样本、seed、精度、optimizer、Scheduler、梯度累积和指标语义。模型专属启动及探针由任务侧绑定。缺必需输入或 BASE 证据不发布正式 freeze。用户批准改规则或参考输入时，创建新 freeze 并保留历史运行。

Task 原子发布 `freeze.json`、任务契约、BASE 产物清单和生成的 `GOAL.md`。`start` 通过 `RunBinding` 绑定实际 Judge 和 Workflow，不改已发布的 freeze。可信文件、候选工作树、作业产物和 Debug 目录按执行身份隔离。

## Candidate 和正式回执

Agent 提交候选供 Runtime 审核。Runtime 校验文件范围、工作树清单和 TARGET 启动定义，固定 Git 快照，并记录所有挂载的运行依赖及执行配置。正式 TARGET 证据必须由 Task 的 `target` 命令在冻结 BASE 上、用绑定到 Protected Runtime 的 collector、bubblewrap 和冻结的 GPU 分配生成，再由 Judge 读取；Judge 不启动 candidate 或 collector。GPU 列表长度必须同时等于 `budget.gpus` 和 `training.world_size`。候选版本或有效执行配置发生变化后，所有此前的正式 PASS 立即退出当前验收，历史仍可追溯。以完整输入身份命中已有正式 PASS 时复用回执。

候选身份由 Git 提交或树摘要、受控依赖清单、TARGET 环境和有效启动配置绑定。回执正文保存 `schema_version`、`task_id`、`run_id`、`scope`、`check_id`、`candidate_digest`、`freeze_digest`、`base_assets_digest`、`env_launch_digest`、`judge_digest`、`contract_digest`、`attempt_id`、`job_ids`、`evidence_kind`、`formal_acceptance`、`status`、诊断原因、指标与产物摘要。通过尝试 ID 将回执与 Clawo Evidence ID 关联。Command Check 结束后 Clawo 才生成 Evidence 时，Runtime 补写关联记录，正式回执内容保持不可变。

`local_fixture` 的每个回执，包括 Final Contract，都必须有 `formal_acceptance: false`。只有受保护 `official_target` 证据完成 Functional、Data、Numerics、Integrity 且 Final Contract 验收成功时，Judge 才写入 `formal_acceptance: true`。这个标志绑定 Task 发布的 `target-record.json`、候选快照、冻结契约和当前尝试；CPU 测试不会产生真实 GPU 结论。

以 `run + candidate + check + attempt` 作为提交键。Judge 持有该键的单写锁，校验产物后原子发布正文与摘要。恢复时校验已提交回执，补齐 Clawo 关联并返回原判定。显式重试创建新尝试，保留旧结果。Final Contract 以 Runtime 的当前候选和有效尝试为准，拒绝缺失、冲突、失效和跨版本回执。验收结论和运行状态落盘前核对候选仍为当前版本。

## Judge 命令协议

Judge 的目标入口为 `python -m judge verify --task-id ID --candidate-id ID --check-id ID` 和 `python -m judge accept --task-id ID --candidate-id ID`。命令只接收身份引用，其余输入由受保护的任务记录解析。`official_target` 模式在 `run.json` 中额外绑定 `target.path`、`target.record_sha256`、`target.candidate_id` 和 `target.candidate_fingerprint`。Runtime 显式绑定运行上下文，不猜最近一次运行。Debug 可共享底层工具，使用单独入口和输出目录，不发布正式回执。

| 状态 | 退出码 | 下一步 |
| --- | ---: | --- |
| PASS | 0 | 进入下一道 Gate |
| FAIL | 1 | 仅当前可修复的 FAIL 按诊断和预算返回相应 Skill |
| ERROR | 2 | 仅基础设施瞬时故障可有限重试，否则阻塞 |
| INCONCLUSIVE | 3 | 保留证据，补齐可比条件或交任务所有者决定 |
| NOT_RUN | 4 | 补跑必选检查或阻塞 |

可信 `start` 进程用 `POST /workflow/new` 提交 `{spec, cwd, runId}`，以 `spec.contract` 作为运行级 Contract。Clawo Command Check 使用默认 `expectExit=0`，正式检查为 required。阶段 Router 用 `node_succeeded` 区分前序 Gate 成败。失败分支由独立的 inline Verifier 调用可信路由谓词。谓词核对当前候选、检查和尝试；诊断和预算都满足才放行修复或允许的重试。路由谓词不产出验收 PASS。无匹配时保留诊断，由 Runtime 报告阻塞或失败。Agent 自报和 stdout 不作为放行依据。

Final Contract 只调用 `accept`，不新启 GPU；结单前复核候选仍有效。最终成功同时要求 Clawo `state=completed`、`outcome=verified`、`runContractVerdict.passed=true`，以及当前候选的正式 `accept` 回执。阶段 PASS 不能覆盖 Final Contract。Scope 未启用的检查不生成 `NOT_RUN`，必选检查缺项不能通过。

## 检查要求

- **Functional** 验证 Registry 和 typed schema，调用真实路径构建预期的 Dataset、Model 和 Trainer。候选自写 `PASS` 不构成证据。
- **Data** 核对实际命中的 Builder、Sampler、样本 ID、顺序和各 Rank 分片，包括未知策略静默回退。张量布局、归一化和输入 checksum 按任务声明检查。
- **Numerics** 对齐实际 optimizer step、Rank/聚合口径和声明的指标。每个必选键恰好出现一次，须有限且可比；不能以步号交集或舍入 stdout 补证。比较规则和采集次数分别由任务冻结，不由模型名或模式推导。无可比证据或判据则不能 PASS。GigaBrain 的专属规则见 [GigaBrain 任务包](../recipes/giga-brain07/BASE-v2.md#stop-for-gpu-authorization)。
- **Integrity** 验证冻结输入、脚本、快照与回执摘要，检查受控产物路径和身份；`official_target` 模式还重新验证 `target-record.json`、所有 raw artifact、`invocation.json`、候选指纹、collector/bubblewrap 摘要和 `gpu-guard.json`。Judge 不重跑 collector。真实训练路径与首次适配代码审查共同支撑候选可信度。

## GPU 作业与 Handoff

当前的正式 TARGET 路径由 Task 执行，而不是由 Judge 执行：`python -m task target --frozen RUN --binding BINDING --output NEW_EVIDENCE` 先调用 `check_gpu_launch` 写入 `gpu-guard.json`，再在 `GpuSandbox` 中运行 collector。Sandbox 只暴露绑定列表中的每个 `/dev/nvidia<N>` 和辅助 NVIDIA 控制节点，不共享网络、PID、IPC 或 UTS 命名空间，并提供独立的 `/proc` 和 `/dev/shm`；snapshot、collector、contract 和 assets 只读，输出目录可写。`CUDA_VISIBLE_DEVICES` 必须是逗号分隔的绑定列表，且列表长度等于 `budget.gpus` 与 `training.world_size`；宿主 `LD_LIBRARY_PATH` 条目保留后追加固定的 CUDA/torch/UCC/UCX/OpenMPI 路径。

Task 将 raw artifact、`invocation.json`、`gpu-guard.json` 和 `target-record.json` 原子发布为受保护证据；目录为 `0500`，文件为 `0400`，已有输出不复用。Judge 在 `official_target` 模式只读取并复核该证据，解析 `run.json.target`，核对 record、artifact、invocation、候选指纹和 GPU guard，不启动 candidate 或 GPU。`local_fixture` 仍只允许零 GPU、`formal_acceptance: false`，不能作为真实 TARGET 证据。

Launcher 在提交前持久化稳定键 `run + candidate + check + logical_attempt + side`。同一逻辑尝试恢复沿用原键，BASE/TARGET 用各自的 side。提交和查询使用调度器支持的幂等键或能唯一关联的稳定标签，且同一键由可信进程串行决策。作业 ID 和产物目录绑定任务、候选及尝试。

| 查询结果 | 恢复动作 |
| --- | --- |
| 作业运行中 | 重新关联并继续等待 |
| 已成功或失败 | 收集原产物，核对作业身份和清理状态 |
| 确认从未提交 | 以原键提交 |
| 查询超时、结果冲突或语义无法证明 | 阻塞，保留待核对状态 |

取消或超时后核查进程退出与资源释放。仅在旧尝试终止、故障可重试且预算允许时发起新尝试。Handoff 从 Clawo、Git、Judge 与 Launcher 查询权威记录，再渲染给既有或新会话。训练 checkpoint 恢复需要单独任务和对照实验，短程检查按作业恢复语义验收。
