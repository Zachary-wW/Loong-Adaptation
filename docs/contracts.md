# 接口与验收协议

本文定义[系统架构](design/implementation-plan.md)和交付协议。当前支持 `train` Scope 的 `local_fixture` CPU 回执，以及受保护 `official_target` TARGET 证据路径。任务准备见[任务 CLI 参考](../task/README.md)，两个训练 Skill 的 CPU 实跑入口见[两阶段 CPU 训练](../goal/workflow/README.md#run-both-training-skills-on-cpu)。

GigaBrain 3.5B 曾在真实 8 卡环境完成历史 Final Contract。该记录只能按归档身份回放，当前交付回放为 `BLOCKED`，当前验收为 `NOT_PROVEN`。子 Scope、生产级多租户候选 Sandbox、集群调度和长训恢复不在当前范围。测试中的 fake bubblewrap、fake `nvidia-smi` 和 CPU collector 不证明 GPU 结果。Clawo 上游已观察行为见[参考源码与探针记录](design/source-review.md)。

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
| `CandidateBinding` | Runtime | 不可变快照和有效启动配置 |
| Receipt | 独立 Judge | 实际检查结果与候选、任务、作业、原始产物的绑定 |
| `Attempt` / GPU Job | 调度器与 Launcher | 逻辑尝试、提交键、作业 ID、所属运行、状态和尝试目录 |
| Handoff | Runtime | 从以上记录派生的当前阶段、失败、预算、候选、证据和作业 |
| WORK_LOG | Agent | 实验和修复历史，供人工与新会话参考 |

Agent 可修改授权路径下的 TARGET、WORK_LOG 和 Debug 产物。正式检查使用 Runtime 固定的候选快照和命令。候选进程在独立执行环境内运行，写入尝试目录。Judge 通过受控采集通道读取产物并独占正式回执写权限。正式验收前绑定 TARGET 入口及参数，验证实际框架入口、候选路径和环境，验收期间禁止替换。冻结内容、回执目录和作业凭据由可信身份或集群权限保护。检查程序使用固定参数数组和环境白名单。

## Task Contract 与 Scope

当前 Task 只接受 `train` 和别名 `training`，统一冻结为 `train`。`adaptation` 和 `precision` 是阶段，`data` 是检查。Eval 与跨模型 Benchmark 不在此协议内。

| Workflow 阶段 | 必选检查 |
| --- | --- |
| 适配 | Functional、Data、Integrity |
| 精度 | Functional、Data、Numerics、Integrity |
| 运行级验收 | Final Contract 复核同一候选的全部检查回执 |

Prepare 校验路径、入口、环境、资产、授权写入范围、资源预算和训练设置，执行契约指定次数的 BASE 并冻结 `required_checks`。正式 TARGET 需要 `official_base` 冻结。更改规则或输入时创建新 freeze，保留历史运行。

新建任务固定使用 `task.schema_version: "2"`。分析文件、作业请求、Judge 回执等记录各自维护格式版本。旧冻结文件保留原始内容和工具摘要，使用生成时的源码校验。已有完整归档可按[交付回放说明](../scripts/delivery/README.md)离线核对。

GigaBrain 的所有者输入使用 `scope: all`。配方只生成 `train` 任务，按 [BASE 指南](../recipes/giga-brain07/BASE.md)显式指定步数和重复次数。

Task 原子发布 `freeze.json`、任务契约、BASE 产物清单和生成的 `GOAL.md`。`start` 通过 `RunBinding` 绑定实际 Judge 和 Workflow，不改已发布的 freeze。可信文件、候选工作树、作业产物和 Debug 目录按执行身份隔离。

## Candidate 和正式回执

任务生成时回读所有者输入，核对 TARGET 根目录、主目录和 `write_paths`，拒绝分析阶段增删路径。声明 `placement` 时，每个授权路径对应一个职责。预检记录授权范围以外的目录树摘要、注册文件结构和公共文件的类与模型分支。Workflow 在发布候选前检查目录职责，直接执行 TARGET 时也会在启动前复查。规则和自检命令见[代码落点检查](../task/README.md#placement-checks)。

声明 `placement` 的受管 Workflow 在每个 Goal 后单独执行落点检查。模型或数据实现错位、缺少模型实现、配置目录含不允许的文件、注册文件超出职责、共享代码混入专属逻辑均可在 `max_repair_rounds` 内回到适配阶段。检查器一次报告一个问题。回修和 Judge 失败共用次数与截止时间。越权修改、快照损坏、证据不一致等直接阻断。

被拒草稿不作为新候选发布，不触发 TARGET，也不签发 Judge 回执。受保护的 `handoff.json` 通过 `placement` 传递诊断，`candidate_id` 保留上一个快照身份。最终验收仍需当前候选通过落点检查和全部 Judge 检查。[RSI 建议](../scripts/rsi/README.md#代码落点回放)只影响 Agent 优先排查的内容。

正式 Workflow 在首个 Goal 前记录初始 TARGET 快照摘要 `baseline_snapshot_digest`。每个 Goal 完成后，Runtime 核对 `write_paths`，按路径、内容和规范化权限生成只读候选文件树。快照不包含根目录的 Git 元数据。候选变化后清除活动尝试和旧 TARGET 绑定，旧回执保留供追溯。

Task 的 `target` 命令根据冻结任务和受保护绑定执行 collector，GPU 列表长度必须同时等于 `budget.gpus` 和 `training.world_size`。正式模式下 Judge 只读受保护证据。回执通过 `run_binding_digest` 绑定当前运行记录，初始快照摘要参与该绑定。证据字段和权限见 [Judge 记录规范](../judge/README.md#protected-runtime-records)。Workflow 在账本中关联作业、检查尝试和 Clawo Evidence，Judge 回执中的 `job_ids` 保持为空。

`local_fixture` 的每个回执，包括 Final Contract，都必须有 `formal_acceptance: false`。只有受保护 `official_target` 证据完成 Functional、Data、Numerics、Integrity 且 Final Contract 验收成功时，Judge 才写入 `formal_acceptance: true`。这个标志绑定 Task 发布的 `target-record.json`、候选快照、冻结契约和当前尝试；CPU 测试不会产生真实 GPU 结论。

Judge 按 `run + candidate + check + attempt` 唯一定位回执。Judge 持有该键的单写锁，校验产物后原子发布正文与摘要。恢复时校验已提交回执，补齐 Clawo 关联并返回原判定。显式重试创建新尝试，保留旧结果。Final Contract 以 Runtime 的当前候选和有效尝试为准，拒绝缺失、冲突、失效和跨版本回执。验收结论和运行状态落盘前核对候选仍为当前版本。

## Judge 命令协议

Judge 的入口为 `python -m judge verify --task-id ID --candidate-id ID --check-id ID` 和 `python -m judge accept --task-id ID --candidate-id ID`。命令只接收身份引用，其余输入由受保护的任务记录解析。`official_target` 模式在 `run.json` 中额外绑定 `target.path`、`target.record_sha256`、`target.candidate_id` 和 `target.candidate_fingerprint`。Runtime 显式绑定运行上下文，不猜最近一次运行。诊断产物单独保存，不能发布为正式回执。

| 状态 | 退出码 | 下一步 |
| --- | ---: | --- |
| PASS | 0 | 进入下一道 Gate |
| FAIL | 1 | 仅当前可修复的 FAIL 按诊断和预算返回相应 Skill |
| ERROR | 2 | 阻塞并核查错误，当前 Workflow 不自动重试 |
| INCONCLUSIVE | 3 | 保留证据，补齐可比条件或交任务所有者决定 |
| NOT_RUN | 4 | 补跑必选检查或阻塞 |

可信 `start` 进程先保存绑定，再通过继承的私有通道启动该运行专属的 Node.js Runner，由 Clawo 的 `SessionManager.workflowStart(spec, {cwd, runId})` 启动内核，以 `spec.contract` 作为运行级 Contract。验证回调和回修指令通过受保护的 Unix socket 联系当前持有者。进程退出后可以读取原状态和证据，只有确认运行脱离后才能用原 ID 恢复。启动结果不确定时禁止重复提交。

Clawo Command Check 使用默认 `expectExit=0`，正式检查为 required。阶段 Router 用 `node_succeeded` 区分前序 Gate 成败。失败分支由独立的 inline Verifier 调用可信路由谓词。谓词核对当前候选、检查和尝试；诊断和预算都满足才放行修复。路由谓词不产出验收 PASS。无匹配时保留诊断，由 Runtime 报告阻塞或失败。Agent 自报和 stdout 不作为放行依据。

Final Contract 只调用 `accept`，不新启 GPU；结单前复核候选仍有效。最终成功同时要求 Clawo `state=completed`、`outcome=verified`、`runContractVerdict.passed=true`，以及当前候选的正式 `accept` 回执。阶段 PASS 不能覆盖 Final Contract。必选检查缺项时不能通过。

## 检查要求

- **Functional** 验证 Registry 和 typed schema，调用真实路径构建预期的 Dataset、Model 和 Trainer。候选自写 `PASS` 不构成证据。
- **Data** 核对实际 Builder、Sampler、样本 ID、顺序和各 rank 分片。Tensor 布局和内容校验可用于诊断，当前 Judge 未定义这两类扩展字段。
- **Numerics** 检查每个必选指标在每个 `(step, rank)` 的完整性和有限性。对 `comparison.rule.metric` 选中的指标，逐位置比较所有 BASE 与 TARGET 重复的组合，按 `inclusive` 使用 `<= atol` 或 `< atol`。缺失、重复或不可比的观测不能通过。
- **Integrity** 验证冻结输入、脚本、快照与回执摘要，检查受控产物路径和身份；`official_target` 模式还重新验证 `target-record.json`、所有 raw artifact、`invocation.json`、候选指纹、collector/bubblewrap 摘要和 `gpu-guard.json`。Judge 不重跑 collector。真实训练路径与首次适配代码审查共同支撑候选可信度。

## GPU 作业与 Handoff

冻结前用[资源探测](../task/README.md#discover-idle-gpus)在外部指定的范围内查找空闲设备。模型配方负责声明训练所需的设备数。显存下限来自同口径实测峰值加余量，或任务方提供的每卡需求。只有空闲观测时，容量结论为未知。探测结果不预留资源。使用探测结果绑定时，`base_launch.gpu_uuids` 按 rank 顺序保存物理设备标识，预检会拒绝映射变化。启动前仍需复查进程、利用率、UUID 和空闲显存。

当前的正式 TARGET 路径由 Task 执行，而不是由 Judge 执行：`python -m task target --frozen RUN --binding BINDING --output NEW_EVIDENCE` 先调用 `check_gpu_launch` 写入 `gpu-guard.json`，再在 `GpuSandbox` 中运行 collector。Sandbox 只暴露绑定列表中的每个 `/dev/nvidia<N>` 和辅助 NVIDIA 控制节点，不共享网络、PID、IPC 或 UTS 命名空间，并提供独立的 `/proc` 和 `/dev/shm`；snapshot、collector、contract 和 assets 只读，输出目录可写。`CUDA_VISIBLE_DEVICES` 必须是逗号分隔的绑定列表，且列表长度等于 `budget.gpus` 与 `training.world_size`；宿主 `LD_LIBRARY_PATH` 条目保留后追加固定的 CUDA/torch/UCC/UCX/OpenMPI 路径。

Task 将 raw artifact、`invocation.json`、`gpu-guard.json` 和 `target-record.json` 原子发布为受保护证据；目录为 `0500`，文件为 `0400`，已有输出不复用。Judge 在 `official_target` 模式只读取并复核该证据，解析 `run.json.target`，核对 record、artifact、invocation、候选指纹和 GPU guard，不启动 candidate 或 GPU。`local_fixture` 仍只允许零 GPU、`formal_acceptance: false`，不能作为真实 TARGET 证据。

正式 TARGET 使用一个作业采集候选的全部训练观测。提交键绑定 `run_id`、`candidate_id`、快照摘要、确定性 `attempt_id` 和 `side=target`。Workflow 在提交前持久化请求，恢复时按原键查询。CPU 调度夹具另按检查和活动尝试分配键。BASE 在 Prepare 中执行，不经过 TARGET bridge。

Workflow 为正式 TARGET 计算 GPU 余额时，扣除冻结 BASE 摘要中的实际 GPU 用量和当前运行已提交 TARGET 作业的用量。失败作业已经消耗的 GPU 时间同样计入。GPU 小时和秒按十进制核算。恰好用完时允许收集已有结果，禁止再提交。跨运行的额外用量由任务所有者在新预算中扣除。

Bridge 默认沿用协议 1，对外按整秒向上取整。显式配置 `target_bridge.protocol` 为字符串 `2` 时，Bridge 返回小数秒并保证按键互斥、持久保存和幂等提交。仅协议 2 可在提交意图已落盘、尚未收到作业 ID、没有产物且权威查询确认未提交时重放同一请求。目录存在但作业状态丢失时阻塞。

| 查询结果 | 恢复动作 |
| --- | --- |
| 作业运行中 | 重新关联并继续等待 |
| 已成功或失败 | 收集原产物，核对作业身份和清理状态 |
| 没有已知作业且权威查询确认未提交 | 在剩余预算内以原键提交 |
| 查询超时、结果冲突或语义无法证明 | 阻塞，保留待核对状态 |

取消或超时后核查进程退出与资源释放。已知作业消失、失败或清理未确认时阻塞。重启不能绕过这些限制。受管理的候选若修后仍产生相同的失败回执，Workflow 保留回执和剩余额度，状态显示候选未变动并停止重复回修。同一阶段、同一证据的交接使用 Clawo 的已提交事件重放，响应丢失后重试仍只入队一次。训练 checkpoint 恢复需要单独任务和对照实验，短程检查按作业恢复语义验收。
