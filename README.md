# ModelAdapter-Agent

ModelAdapter-Agent 是面向 LoongForge 的模型适配工作流初版。目标是冻结训练任务，依次执行模型适配和精度对齐，由 Clawo 管理执行和会话状态，由独立 Judge 验收当前候选。

三个 Skill 是项目的业务逻辑。`task/`、`workflow/` 和 `judge/` 只提供执行、恢复和验收胶水。GigaBrain 是第一个可选案例，不是核心依赖。

当前版本可以在 CPU 夹具上用真实 Agent 执行两阶段 `train`，也可以在绑定的 GPU 分配（单卡或多卡）上运行受保护的 `official_target` 检查。GigaBrain 的 3-step、8 卡 BASE/TARGET 已通过正式 Judge 验收，`formal_acceptance: true`；生产级多用户隔离和集群调度仍不在当前范围。

## 初版范围

| 能力 | 状态 |
| --- | --- |
| `train` / `training` 任务契约 | 已实现 `preflight`、`prepare`、`verify` |
| GigaBrain 0.7 可选任务包 | CPU 样本计划和绑定、8 卡 `official_target` 采集与正式 Judge 验收已完成；已从默认核心测试中拆出 |
| 领域 Skills | `train` 依次运行 `model-adaptation` 和 `precision-alignment`，使用当前候选和 Judge 回执交接 |
| Clawo 8.6.0 | 原生 Workflow 执行 Goal、Gate 和修复分流；Clawo 管理状态和恢复 |
| 独立 Judge | 已实现 Functional、Data、Numerics、Integrity、回执和 Final Contract |
| 正式 GPU 执行 | 已实现 `task target`、支持 GPU 列表的 `GpuSandbox` 和 `official_target` 回执；Judge 只读取受保护证据，不启动 GPU |
| 真实 GigaBrain TARGET | 已通过。`target-formal-v8b` 对 `base-v5` 的 8 卡 × 3 步 raw `total_loss` 均严格 `< 0.01` |
| 生产级候选隔离 | 已有 GPU 分配级 bubblewrap 沙箱和完整性校验；多租户、集群调度和独立运行身份仍待接入 |
| VLA Eval 和跨模型 Benchmark | 不纳入初版 |
| `adaptation`、`precision`、`data` 子 Scope | 目标设计已定义，初版代码只支持 `train` |

## 快速开始

安装 Python 依赖：

```sh
python3 -m pip install -r requirements.txt
```

要验证两个训练 Skill 的交接，运行[两阶段 CPU 训练](workflow/README.md#run-both-training-skills-on-cpu)。示例需要已配置的 Agent 引擎，只产生 CPU 夹具回执。

运行完整 CPU 测试：

```sh
WORKFLOW_CLAWO_PACKAGE=/path/to/node_modules/@enderfga/claw-orchestrator \
  ./scripts/test.sh all
```

不设置 `WORKFLOW_CLAWO_PACKAGE` 时，Workflow 的 HTTP 集成用例会跳过。CPU 测试不能证明 GPU、真实 TARGET 或正式验收。

只运行不依赖 GigaBrain 的核心测试：

```sh
./scripts/test.sh core
```

GigaBrain 任务准备从 [GigaBrain 0.7 运行手册](recipes/giga-brain07/README.md) 开始。先在 `2816-docker` 中核对源码、资产、环境和 GPU 预算，再创建新的运行目录。GigaBrain 只作为案例使用，目标是不作为核心测试或安装依赖。

## 目录

| 路径 | 职责 |
| --- | --- |
| `skills/` | 领域 Skills 的唯一来源 |
| `task/` | Task 契约、Preflight、Freeze 和 BASE 执行 |
| `workflow/` | 生成 Clawo 流程，固定候选并交接检查结果 |
| `judge/` | 独立检查、回执和 Final Contract |
| `recipes/` | 可选的模型任务包；核心代码不导入 |
| `testing/` | 跨模块共享的 CPU 夹具 |
| `docs/` | 架构、协议和测试文档 |
| `scripts/` | 运行和测试入口 |

`.agents/skills/*` 是指向 `skills/*` 的符号链接，供 Codex 发现项目 Skill。编辑时修改 `skills/` 下的源文件。

运行产物写到仓库外的独立目录，或写到已忽略的 `runs/`。不要提交冻结结果、日志、作业产物和候选快照。

## Skills（业务逻辑）

| Skill | 用途 |
| --- | --- |
| `model-adaptation` | 将 BASE 的 Dataset、Network 和 Trainer 适配到 TRANSPLANT |
| `precision-alignment` | 对齐输入、Forward/Loss、Backward/Optimizer，并定位数值差异 |
| `vla-model-eval-adapter` | 将模型接入 LoongForge Eval。初版不执行 Eval |

三个领域 Skill 是产品主体。模型入口、指标映射和阈值留在对应的 `recipes/<model>/` 任务包。模型特化内容不能写进公共 Task、Workflow 或 Judge。

## 常用入口

| 入口 | 用途 |
| --- | --- |
| [Task CLI](task/README.md) | 生成和校验冻结任务 |
| [Workflow](workflow/README.md) | 执行两个训练 Skill，查看、恢复和取消运行 |
| [Judge](judge/README.md) | 执行独立检查并发布回执 |
| [本地 CPU 测试](docs/local-cpu-testing.md) | 安装、运行和排查 |
| [实现方案](docs/implementation-plan.md) | 目标架构、阶段和验收 |
| [交付 Goal](docs/model-adaptation-goal.md) | 通用训练流程和正式验收的完成条件 |
| [接口协议](docs/contracts.md) | Task、Candidate、Receipt、Job 和 Handoff 的目标协议 |
| [源码记录](docs/source-review.md) | 上游源码、复用决定和探针边界 |

## 证据边界

CPU 夹具通过只证明当前源码在 CPU 环境中的行为。它不证明：

- GigaBrain 真实 BASE 已冻结
- LoongForge TARGET 与 BASE 数值等价
- GPU 调度、Sandbox 或正式回执可用
- 候选已通过正式验收

这些结论必须来自对应环境中的真实运行和受保护证据。
