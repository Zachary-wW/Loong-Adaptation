# 从参考代码到适配报告

从仓库根目录执行命令。可先用[本地 CPU 测试](local-cpu-testing.md)检查开发环境。真实训练前，需由任务所有者确认契约、GPU 预算、不可变输入、全新输出目录和清理方式。

## 在 Codex 中开始

先确定训练命令在哪里执行。用户可以沿用自己的机器分配和连接工具，项目无需保存连接凭据或集群配置。

| Codex 在哪里运行 | 如何执行下面的命令 |
| --- | --- |
| 已进入 GPU 主机、容器或调度器分配的作业环境 | 直接在该环境的仓库根目录执行。 |
| Mac 等控制端 | 通过已有 MCP、SSH 或其他获准工具，在指定的远端环境执行。每次调用都要确认目标和工作目录，避免在控制端探测 GPU 或解析远端路径。 |

可用下面的只读命令核对执行位置、代码版本和可见 GPU。示例检查一张卡，实际数量以本次任务为准。多台机器可由现有工具分别调用，设备列表不能跨机器拼接。

```sh
pwd
git rev-parse HEAD
python3 -m task.resources --gpus 1
```

未指定显存要求时，`idle_only` 只表示观察到空闲设备。显存核对见[资源探测](../task/README.md#discover-idle-gpus)。连接中断后，先在原环境按运行标识查询作业和产物，状态不明时不要重复提交。

把下方提示中的路径换成**执行环境中的绝对路径**。远程使用时，写明已配置的工具、目标和工作目录。完整的 Clawo Workflow 仍需在启动 Workflow 的环境中配置 Agent 引擎、隔离和作业管理能力。

```text
使用 Loong-Adaptation（https://github.com/Zachary-wW/Loong-Adaptation）把这个模型接入 LoongForge。
执行位置：<当前 GPU 环境，或通过指定工具进入的远端目标>
项目目录：<执行环境中的 Loong-Adaptation 仓库根目录>
复用指定的项目目录。准备期间不要修改原始源码和共享资产。

原生源码仓库：/absolute/path/to/native-model-source
LoongForge 目标仓库：/absolute/path/to/LoongForge
BASE Python：/absolute/path/to/base-env/bin/python
TARGET Python：/absolute/path/to/target-env/bin/python

先只读检查仓库提交、真实训练入口和配置、两套环境、权重、数据、tokenizer、GPU、磁盘、可写范围和已有 sandbox 或 scheduler。只询问源码和环境无法回答的决定，选项要基于你实际找到的证据。

再运行 `python3 -m goal inspect`，按 `goal/templates/FORMULATOR_BRIEF.md` 完成分析并运行 `python3 -m goal formulate`。先把任务、未解决问题和预算交给我确认。我批准任务和 GPU 预算后，按选定范围执行。开发回归核对 BASE 与 TARGET 的实际样本、逐步 loss、耗时和吞吐，记录改动与未验证项。正式验收还需核实隔离与作业管理能力，从 BASE 冻结开始，完成适配、Judge 检查、必要修复及交付。只有当前候选取得正式 accept 回执后才能声明验收通过。没有明确批准时不要启动 GPU、修改共享资产或发送外部消息。
```

提示中的顺序很重要。Codex 先观察仓库、环境、资产和资源，再构造 `inspection.json`。没有预检证据时，不要填训练命令、样本 ID、阈值或预算。

## 手动快速开始

准备 Python 3.10 或更新版本，并从仓库根目录运行。下方示例假定使用新的运行目录。

```sh
python3 -m pip install -r requirements.txt
./scripts/test.sh core
mkdir -p runs
```

现有部署继续使用 `MODELADAPTER_*` 环境变量。项目改名保留了这些接口和已归档的记录格式。

先写一个只描述事实的基础输入。以下示例使用拆分后的目录布局。按实际 checkout 修改 `landing_dir` 和其他路径，并和任务所有者逐项确认 `write_paths`，GPU 数量以批准的预算为准。

```yaml
model: my-model
task_id: my-model-train
evidence_kind: official_base
base_paths:
  - /path/to/native-model-source
transplant_path: /path/to/LoongForge
landing_dir: loongforge/models/embodied/my_model
write_paths:
  - loongforge/models/embodied/my_model
  - WORK_LOG.md
placement:
  model_key: my_model
  paths:
    loongforge/models/embodied/my_model: model
    WORK_LOG.md: log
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

将上述输入保存为执行环境中的 `runs/model-input.yaml`，在新的运行目录中保存检查和分析结果。

```sh
python3 -m goal inspect \
  --input runs/model-input.yaml \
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

按 `questions.yaml` 和 `FORMULATOR_BRIEF.md` 将分析结果保存为 `runs/001/analysis.yaml`，再生成经过 Task Schema 校验的契约。

```sh
python3 -m goal formulate \
  --inspection runs/001/inspection \
  --analysis runs/001/analysis.yaml \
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

`preflight` 校验拟发布路径，不创建冻结目录，也不启动训练。预检通过后，`prepare` 按契约执行 BASE，成功后才发布不可变 freeze。命令、字段和证据边界见 [Task 参考](../task/README.md) 与 [接入指南](onboarding.md)。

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

零 GPU 夹具使用 `local_fixture`。正式训练需要 `official_base` 冻结、独立身份和 [TARGET bridge 配置](../goal/workflow/README.md#formal-target-workflow)。分用户部署使用 `transport: stdio`，Judge 和 launch 分别保管私有证据。启动、查询和恢复时使用同一个绝对路径 `RUN_ROOT` 和同一个 run ID。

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

详细参数、记录布局和恢复规则见 [Workflow 参考](../goal/workflow/README.md)、[Judge 参考](../judge/README.md) 和 [验收协议](contracts.md)。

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

报告的变更说明、日志计时识别规则、可选性能数据和回放命令见 [Delivery 参考](../scripts/delivery/README.md)。
