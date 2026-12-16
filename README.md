# Loong-Adaptation

Loong-Adaptation 帮助把已经在原生框架中训练的具身模型迁移到 LoongForge。它固定原训练任务，引导 Codex 修改目标代码，再由 Judge 检查当前候选能否训练、是否使用相同样本、数值是否对齐。

Agent 可以提出改动和修复问题，但不能用自己的完成报告代替验收。最后结论来自受保护运行记录和原始产物。

当前版本聚焦 `train`。它提供数据集与采样、模型与 Trainer、数值比较和正式 TARGET 证据链路。Eval 接入、长训 checkpoint 恢复、生产级调度和跨模型 Benchmark 不在这个版本内。

## 适用场景

- 一个模型已经能在原生框架中训练，现在需要在 LoongForge 中跑通相同训练语义。
- 迁移后的 Dataset、Sampler、Model、Trainer 或数值结果需要独立检查。
- 多个会话或多个 Agent 需要交接同一候选、失败证据和剩余预算。
- 发布前需要一份能追溯源码、环境、候选、作业和回执的交付目录。

## 工作结果

一次完整适配会留下以下可复核结果。

| 结果 | 内容 |
| --- | --- |
| 检查记录 | 实际源码、配置、环境、资产、候选训练入口和待确认问题 |
| 冻结任务 | `task.yaml`、BASE 契约、样本计划、比较规则、预算和 `GOAL.md` |
| 候选 | 只包含授权写入的模型入口、数据适配、Trainer 调整和收敛改动 |
| Judge 回执 | Functional、Data、Numerics、Integrity 和 Final Contract 的当前结论 |
| 交付目录 | 报告、逐值比较、候选补丁、来源清单和可移植证据包 |

## 真实 8 卡历史结果

GigaBrain 0.7 是当前已归档的真实案例。结果来自 2026-12-13 的 8 卡 LoongForge A2D 短程训练，不是仿真结果。

| 项目 | 历史记录 |
| --- | --- |
| 模型 | GigaBrain 0.7 3.5B A2D |
| 训练窗口 | 3 个 optimizer step，8 个 rank |
| 比较 | BASE 与 TARGET 各 1 次，共 24 个 `(step, rank)` 位置 |
| 指标 | `abs(TARGET.total_loss - BASE.total_loss) < 0.01` |
| 最坏差 | `0.0037395420951843`，位置 `[2, 2]` |
| Judge | Functional、Data、Numerics、Integrity 和 Final Contract 历史 PASS |

离线回放复核了归档中的数值和 Judge 回执。归档缺少完整候选快照、部分冻结输入和补丁到候选的独立映射，因此该归档的交付状态是 `BLOCKED`，当前验收状态是 `NOT_PROVEN`。

案例的覆盖范围限于 A2D 短程训练。历史数据探针只验证了 rank 0。归档中的 `samples.json` 和 `effective.json` 含有从契约复制的计划值，不能证明所有训练进程实际使用了这些样本和配置。非 rank 0 的指标来自保留六位小数的训练日志。Eval、性能分析、长训和断点恢复没有被这份结果覆盖。GPU、容器、调度、存储和作业清理由任务运行环境提供，不由本仓库承诺。

## 在 Codex 中开始

在 Linux GPU 主机上打开 Codex，把下面的路径换成本次任务的真实绝对路径，然后粘贴提示。它会先做只读预检，在获得契约和预算批准后继续完成适配、Judge 验收和 delivery。

```text
使用 Loong-Adaptation（https://github.com/Zachary-wW/Loong-Adaptation）把这个模型接入 LoongForge。
把仓库克隆到我指定的独立目录，准备期间不要修改原始源码和共享资产。

原生源码仓库：/absolute/path/to/native-model-source
LoongForge 目标仓库：/absolute/path/to/LoongForge
BASE Python：/absolute/path/to/base-env/bin/python
TARGET Python：/absolute/path/to/target-env/bin/python

先只读检查仓库提交、真实训练入口和配置、两套环境、权重、数据、tokenizer、GPU、磁盘、可写范围和已有 sandbox 或 scheduler。只询问源码和环境无法回答的决定，选项要基于你实际找到的证据。

再运行 `python3 -m goal inspect`，按 `goal/templates/FORMULATOR_BRIEF.md` 完成分析并运行 `python3 -m goal formulate`。先把任务、未解决问题和预算交给我确认。我批准这个任务和 GPU 预算后，继续完成 BASE 冻结、模型适配、精度检查、Judge 验收、必要修复和 delivery 交付，不要停在计划或只给建议。没有明确批准时不要启动 GPU，不要修改共享资产，不要发送外部消息，也不要声称正式验收通过。
```

提示中的顺序很重要。Codex 先观察仓库、环境、资产和资源，再构造 `inspection.json`。没有预检证据时，不要填训练命令、样本 ID、阈值或预算。

## 手动快速开始

准备 Python 3.10 或更新版本，并从仓库根目录运行。

```sh
python3 -m pip install -r requirements.txt
./scripts/test.sh core
```

现有部署继续使用 `MODELADAPTER_*` 环境变量。项目改名保留了这些接口和已归档的记录格式。

先写一个只描述事实的基础输入。路径换成当前环境中的真实位置。

```yaml
model: my-model
base_paths:
  - /path/to/native-model-source
transplant_path: /path/to/LoongForge
landing_dir: loongforge/embodied
scope: train
ckpt: /path/to/checkpoint
datasets:
  - /path/to/dataset
tokenizer: /path/to/tokenizer
base_env: /path/to/base-env/bin/python
target_env: /path/to/target-env/bin/python
training_config: /path/to/native-model-source/configs/train.yaml
gpu_count: 8
```

将上述输入保存为 `model-input.yaml`，在新的本地运行目录中保存检查和分析结果。

```sh
python3 -m goal inspect \
  --input model-input.yaml \
  --output runs/001/inspection
```

成功时命令退出 `0`，并生成以下文件。

```text
runs/001/inspection/
  inspection.json
  questions.yaml
  analysis.template.yaml
  FORMULATOR_BRIEF.md
```

按 `questions.yaml` 和 `FORMULATOR_BRIEF.md` 完成分析后，生成经过 Task Schema 校验的契约。

```sh
python3 -m goal formulate \
  --inspection runs/001/inspection \
  --analysis analysis.yaml \
  --output runs/001/formulation
```

成功时会生成 `task.yaml`、`task.sha256`、`formulation.json` 和 `ADAPTATION_BRIEF.md`。此时只完成准备，没有运行 BASE、TARGET 或 GPU，`formal_acceptance` 仍为 `false`。

由任务所有者复核契约、预算、输入和清理方式。把 `FROZEN_DIR` 设为本次冻结使用的全新受保护目录绝对路径，再运行预检与冻结。

```sh
python3 -m task preflight \
  --task runs/001/formulation/task.yaml \
  --output "$FROZEN_DIR"

python3 -m task prepare \
  --task runs/001/formulation/task.yaml \
  --output "$FROZEN_DIR"
```

`preflight` 校验拟发布路径，不创建冻结目录，也不启动训练。预检通过后，`prepare` 按契约执行 BASE，成功后才发布不可变 freeze。命令、字段和证据边界见 [Task 参考](task/README.md) 与 [接入指南](docs/onboarding.md)。

## 适配与验收

```text
源码与资产
  -> goal inspect
  -> 完整分析与 task.yaml
  -> Task preflight / BASE freeze
  -> 模型适配
  -> 适配检查（Functional、Data、Integrity）
  -> 精度对齐
  -> 精度检查（Functional、Data、Numerics、Integrity）
  -> Final Contract
  -> Candidate + Receipts + Delivery
```

1. **冻结**。Task 确认入口、双环境、资产摘要、训练窗口、比较规则和预算。BASE 必须来自真实入口，缺输入时不发布正式 freeze。
2. **适配**。Agent 只在授权 TARGET 路径内实现模型入口、数据集、采样、Trainer 和启动配置。外部候选不改 BASE、冻结记录、Judge 或凭据。
3. **检查**。Functional 核对真实对象构建，Data 核对实际 Builder、Sampler、样本顺序和分片，Numerics 使用冻结指标比较 BASE 与 TARGET。
4. **修复**。只有当前候选的 Functional 或 Data 可修复 FAIL 回到适配，Numerics FAIL 回到精度。旧候选 PASS 不继承。
5. **交付**。Judge 对同一候选发布当前回执，`accept` 复核全部检查。`delivery` 读取冻结任务、受保护 TARGET、Judge run 和候选补丁，生成可移植报告。

CPU 夹具回执始终带 `evidence_kind: local_fixture` 和 `formal_acceptance: false`。只有受保护 `official_target` 证据上的 Final Contract 可以签发正式验收。

## Workflow 与 Judge 命令

零 GPU 夹具使用 `local_fixture`。正式训练需要 `official_base` 冻结、独立身份和 [TARGET bridge 配置](goal/workflow/README.md#formal-target-workflow)。分用户部署使用 `transport: stdio`，Judge 和 launch 分别保管私有证据。启动、查询和恢复时使用同一个绝对路径 `RUN_ROOT` 和同一个 run ID。

分阶段 Workflow 自动启动本次运行的 Clawo 进程，无需 `clawo serve`。使用 Node.js 22 和固定的 Clawo 8.6.0。在 `WORKFLOW_CONFIG` 中设置 `clawo_package` 的绝对路径，也可以通过 `WORKFLOW_CLAWO_PACKAGE` 提供。新配置需移除 `clawo_url` 和 `token_file`。历史运行仍使用启动时的源码和环境。

```sh
python3 -m goal.workflow start \
  --root RUN_ROOT \
  --run-id RUN_ID \
  --frozen "$FROZEN_DIR" \
  --config WORKFLOW_CONFIG

python3 -m goal.workflow status --root RUN_ROOT --run-id RUN_ID
python3 -m goal.workflow resume --root RUN_ROOT --run-id RUN_ID
```

`status` 用于查询现有运行。仅在运行已脱离且尚未结束时使用 `resume`。要取消运行，使用 `python3 -m goal.workflow cancel --root RUN_ROOT --run-id RUN_ID`，随后核实终态和资源释放。Workflow 自动调用 Judge。单独复核时，先将 `MODELADAPTER_JUDGE_ROOT` 和 `MODELADAPTER_RUN_ID` 设为受保护的根目录和运行 ID，确保 Runtime 已绑定当前检查的 attempt。

```sh
python3 -m judge verify \
  --task-id TASK_ID \
  --candidate-id CANDIDATE_ID \
  --check-id CHECK_ID

python3 -m judge accept \
  --task-id TASK_ID \
  --candidate-id CANDIDATE_ID
```

详细参数、记录布局和恢复规则见 [Workflow 参考](goal/workflow/README.md)、[Judge 参考](judge/README.md) 和 [验收协议](docs/contracts.md)。

## 生成交付目录

`delivery export` 读取已有的 freeze、受保护 TARGET、Judge run 和候选补丁。`TARGET_EVIDENCE_DIR` 取自该 Judge run 的 `run.json` 中的 `target.path`。回放不会导入证据包代码或启动训练。提供 `--baseline` 与 `--snapshot` 时，工具只在临时副本中应用补丁。命令退出码 0 表示报告已发布，交付是否就绪看标准输出 JSON 的 `status` 字段。

```sh
python3 -m scripts.delivery export \
  --frozen "$FROZEN_DIR" \
  --target "$TARGET_EVIDENCE_DIR" \
  --judge-run JUDGE_RUN_DIR \
  --patch CANDIDATE.patch \
  --baseline INITIAL_TARGET_SNAPSHOT \
  --snapshot CANDIDATE_SNAPSHOT \
  --metadata REVIEW_METADATA.json \
  --output runs/001/delivery
```

`--baseline` 指适配开始前的 LoongForge 工作树快照，`--frozen` 提供原生 BASE 证据。正式 Workflow 将初始摘要写入 `run.json.baseline_snapshot_digest` 并绑定到 Judge 回执。可从同一 Judge run 的 `snapshots/c-<baseline_snapshot_digest>/` 取得初始快照，从 `snapshots/<current_candidate.candidate_id>/` 取得 `--snapshot`。

交付时先校验初始摘要，再在临时副本中应用补丁，核对文件内容、路径和可执行位。完整候选还须匹配 TARGET 指纹及 Judge 快照摘要。旧记录缺少起点摘要时仍可回放，交付状态保持 `BLOCKED`。

## 接入新模型

模型相关内容放在一个独立的 `recipes/<model>/` 任务包中。

```text
recipes/my-model/
  README.md                 # 环境、入口、资产和已知限制
  AGENTS.md                 # 可选的案例级操作说明
  task.template.yaml        # 生成的契约形状，不是可运行任务
  launch.py                 # 候选侧启动或采集入口
  collector.py              # 该模型的受控产物采集
  tests/                    # CPU 夹具和契约测试
```

公共模块只通过任务契约加载案例结果。`recipes/` 可以引用模型名、包名、阈值和专属入口，`task/`、`judge/`、`goal/workflow/`、`goal/` 和 `scripts/delivery/` 不导入案例代码，也不按模型名分支。

完整的接入顺序、检查点和本文档中没有覆盖的环境细节见 [新模型接入](docs/onboarding.md)。

## 测试

```sh
./scripts/test.sh core
```

核心测试覆盖 Task、Judge、Workflow、Goal、Delivery 和基础夹具。它可以在移除所有 recipe 后运行。

```sh
./scripts/test.sh all
```

完整模式先运行核心测试，再自动发现 `recipes/*/tests/`。新增 recipe 不需要修改测试脚本。Clawo Runner 测试还需要 Node.js 22 和固定的 `@enderfga/claw-orchestrator@8.6.0`。

```sh
WORKFLOW_CLAWO_PACKAGE=/path/to/node_modules/@enderfga/claw-orchestrator \
  ./scripts/test.sh all
```

CPU 测试不启动 Agent、GPU 或真实训练。Linux 上的 namespace 测试可选设置 `MODELADAPTER_TEST_BWRAP`。详见 [本地 CPU 测试](docs/local-cpu-testing.md)。

## 仓库结构

接入模型时先看 [接入指南](docs/onboarding.md)、[领域 Skill](skills/README.md) 和对应的 `recipes/<model>/`。公共命令从仓库根目录执行。

```text
goal/       任务生成与 Clawo 编排（workflow/）
task/       BASE 冻结与 TARGET 证据采集
judge/      独立验收与回执
skills/     适配、精度和 Eval 方法
recipes/    模型配置、采集器和专属测试
scripts/    命令脚本与离线交付工具（delivery/）
tests/      公共测试和 CPU 夹具
docs/       接入与验收指南
```

| 环节 | 入口 | 主要产物 |
| --- | --- | --- |
| 生成任务 | [`python3 -m goal`](goal/) | 输入清单、待确认问题、任务契约 |
| 采集与冻结 | [`python3 -m task`](task/README.md) | BASE 冻结记录、TARGET 原始证据 |
| 编排适配 | [`python3 -m goal.workflow`](goal/workflow/README.md) | Clawo 运行、候选快照和修复记录 |
| 独立验收 | [`python3 -m judge`](judge/README.md) | 各项检查和最终回执 |
| 回放与交付 | [`python3 -m scripts.delivery`](scripts/delivery/README.md) | 比较报告、补丁和证据清单 |

从旧版迁移时，Workflow 和 Delivery 的模块名分别改为 `goal.workflow` 和 `scripts.delivery`，原有子命令和参数沿用。运行中的作业绑定原入口路径和源码摘要，请在原 checkout 完成。新部署需同步更新 [TARGET bridge](goal/workflow/README.md#formal-target-workflow) 的启动模块与文件路径。

`.agents/skills/` 只提供发现链接，修改 Skill 时编辑 [`skills/`](skills/README.md)。本地输出按运行编号存入 `runs/`，核查日志放入 `.audit/`，两处都由 Git 忽略。正式证据使用独立受保护目录。

## 范围与限制

- BASE 和 TARGET 的真实 GPU 执行依赖任务所有者提供的机器、容器、资产和批准预算。
- 候选隔离、正式 scheduler、集群身份、断点恢复和资源回收需要在部署环境中单独验证。
- `local_fixture` 可以验证路由、契约和失败行为，不能证明真实训练成功。
- 历史回执只说明归档记录的身份和内容。当前结论必须绑定当前源码树、当前环境和当前候选。
- 本项目采用 Apache License 2.0。第三方来源和许可见 [NOTICE](NOTICE) 与 [Skills 说明](skills/README.md)。

## 文档

- [新模型接入](docs/onboarding.md)
- [验证与证据](docs/validation.md)
- [架构与边界](docs/design/implementation-plan.md)
- [适配目标](docs/design/model-adaptation-goal.md)
- [接口与验收协议](docs/contracts.md)
- [本地 CPU 测试](docs/local-cpu-testing.md)
- [上游参考与探针](docs/design/source-review.md)
- [GigaBrain 0.7 案例](recipes/giga-brain07/README.md)
