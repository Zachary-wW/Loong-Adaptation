# ModelAdapter-Agent

ModelAdapter-Agent 是一个面向 LoongForge 的模型适配工作流。它把模型适配、精度对齐和 Eval 接入拆成可复用的领域 Skill，用 Clawo 管理 Agent 执行、会话和恢复，用独立 Judge 验收当前候选。

GigaBrain 0.7 是可选案例，不是核心依赖。公共 Task、Workflow、Judge 和 Skill 不包含模型名分支；模型入口、资产、采集器和阈值放在 `recipes/<model>/`。

## 工作方式

```text
任务输入
  -> Task 预检与冻结
  -> Clawo Workflow
  -> 模型适配 Skill
  -> 精度对齐 Skill
  -> 独立 Judge 检查
  -> Final Contract
```

Task 负责冻结可复现的 BASE、采集规则和预算。Workflow 负责编排和交接，不在本地重新实现状态机。Judge 只读取当前候选和受保护证据，不把 Agent 自报当作验收结论。

## 安装

需要 Python 3.10 或更高版本。

```sh
python3 -m pip install -r requirements.txt
```

CPU Workflow 集成测试还需要 Node.js 22 和固定版本的 Clawo。运行真实 Goal 还需要已配置的 Agent 引擎。

- `@enderfga/claw-orchestrator@8.6.0`
- Codex 或其他受支持的 Agent 引擎

Linux 上如果要验证 CPU 进程隔离，还需要 operator 提供的 `bubblewrap`。

## 快速开始

运行核心测试：

```sh
./scripts/test.sh core
```

运行包含 GigaBrain 案例的完整测试：

```sh
./scripts/test.sh all
```

运行 Clawo HTTP 集成测试时，设置固定的 Clawo 包路径：

```sh
WORKFLOW_CLAWO_PACKAGE=/path/to/node_modules/@enderfga/claw-orchestrator \
  ./scripts/test.sh all
```

CPU 测试不启动真实 GPU，也不产生正式验收。真实 TARGET 必须由 Task 在绑定的 GPU 分配和隔离环境中执行，再由 Judge 读取受保护证据。

## 常用入口

| 入口 | 用途 |
| --- | --- |
| `python3 -m task` | 校验、冻结和运行 Task；支持 `prepare`、`preflight`、`verify`、`target` |
| `scripts/run.sh` | Task 命令的便捷包装 |
| `python3 -m workflow` | 启动、查询和恢复 Clawo Workflow |
| `python3 -m judge` | 执行独立检查和发布回执 |
| [Task 参考](task/README.md) | Task 契约、Preflight、Freeze 和 TARGET 证据 |
| [Workflow 参考](workflow/README.md) | 两阶段 CPU 训练、Clawo Goal 和恢复 |
| [Judge 参考](judge/README.md) | 检查类型、回执和 Final Contract |
| [本地 CPU 测试](docs/local-cpu-testing.md) | 安装、运行和排查 |
| [验收协议](docs/contracts.md) | Task、Candidate、Receipt 和 Handoff 协议 |
| [GigaBrain 案例](recipes/giga-brain07/README.md) | 如何准备和验证一个真实模型案例 |

Task 的典型入口：

以下命令假设已经有合法的 `task.yaml` 和可写运行目录。

```sh
python3 -m task preflight --task task.yaml --output preflight
python3 -m task prepare --task task.yaml --output frozen
python3 -m task verify --frozen frozen
```

Workflow 的典型入口：

```sh
python3 -m workflow start --root RUN_ROOT --run-id RUN_ID \
  --frozen FROZEN --config WORKFLOW_CONFIG
python3 -m workflow status --root RUN_ROOT --run-id RUN_ID
python3 -m workflow resume --root RUN_ROOT --run-id RUN_ID
```

Judge 的典型入口：

Judge 从受保护运行记录读取上下文。执行前设置 `MODELADAPTER_JUDGE_ROOT` 和
`MODELADAPTER_RUN_ID`，不要在命令行传入候选路径或启动参数。

```sh
python3 -m judge verify --task-id TASK_ID --candidate-id CANDIDATE_ID --check-id CHECK_ID
python3 -m judge accept --task-id TASK_ID --candidate-id CANDIDATE_ID
```

完整参数、文件布局和受保护记录要求见对应参考文档。

## 目录

| 路径 | 职责 |
| --- | --- |
| `skills/` | 领域 Skill 的唯一来源 |
| `task/` | Task Schema、Preflight、Freeze、BASE 和 TARGET 执行 |
| `workflow/` | Clawo Workflow、候选快照、重试和恢复胶水 |
| `judge/` | Functional、Data、Numerics、Integrity 和 Final Contract |
| `recipes/` | 可选的模型案例包；核心代码不导入 |
| `testing/` | 共享 CPU 测试夹具，不是生产入口 |
| `docs/` | 用户指南、协议和设计文档 |
| `scripts/` | 测试和 Task 便捷入口 |

`.agents/skills/*` 是指向 `skills/*` 的发现链接。编辑时修改 `skills/` 下的源文件。

## Skills

| Skill | 用途 |
| --- | --- |
| `model-adaptation` | 把 BASE 的 Dataset、Network 和 Trainer 适配到目标框架 |
| `precision-alignment` | 对齐输入、Forward/Loss、Backward/Optimizer 和数值差异 |
| `vla-model-eval-adapter` | 把模型接入 LoongForge Eval；当前运行时默认不执行 Eval |

三个 Skill 是业务主体。模型特化内容放在 `recipes/<model>/`，公共 Task、Workflow 和 Judge 不按模型名分支。

## 边界

- `local_fixture` 是本地和 CI 证据，始终是零 GPU、`formal_acceptance: false`。
- `official_target` 必须来自 Task 发布的受保护 TARGET 证据；Judge 只读取和校验，不启动训练。
- 生产级多租户隔离、集群调度和长训 checkpoint 恢复不在当前仓库的运行范围内。
- 模型权重、检查点、日志、运行目录和 `.audit/` 不进入仓库。
- GigaBrain 的资产路径和 GPU 预算由案例环境提供，不作为公共默认值。

## 设计文档

- [实现方案](docs/design/implementation-plan.md)
- [交付 Goal](docs/design/model-adaptation-goal.md)
- [源码调研记录](docs/design/source-review.md)
- [验收协议](docs/contracts.md)

## 许可证

本项目使用 Apache License 2.0。Skill 的来源和第三方许可信息见 [NOTICE](NOTICE) 与 [skills/README.md](skills/README.md)。
