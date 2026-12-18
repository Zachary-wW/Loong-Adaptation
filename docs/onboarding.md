# 新模型接入

这份指南用于把一个已经在原生框架中训练的模型接入 LoongForge。命令都从仓库根目录运行。示例路径、GPU 数和窗口必须换成本次任务的真实值，不应直接复制为批准预算。

## 开始前

先由任务所有者准备好以下事实。无法确定时保留为阻塞问题，不要用猜测值继续。

| 类别 | 需要确认 |
| --- | --- |
| 源码 | BASE 目录、真实训练入口、配置文件、工作目录、实际参数和框架版本 |
| TARGET | LoongForge 候选目录、允许写入路径、目标入口和不允许修改的路径 |
| 环境 | BASE 与 TARGET Python 可执行文件、版本、容器或 manifest |
| 资产 | 权重、数据集、tokenizer、归一化统计和只读挂载位置 |
| 训练语义 | seed、精度、微批、world size、梯度累积、optimizer、scheduler 和 step window |
| 比较 | 指标定义、BASE/TARGET 次数、绝对差规则、容差和样本覆盖 |
| 资源 | GPU 列表和数量、最小空闲显存、墙钟、GPU-hours、修复轮数和清理方式 |
| 存储 | 新运行目录、受保护 freeze、Judge root、日志和 checkpoint 空间 |

让 Codex 先做只读预检，再写基础输入。预检必须覆盖仓库与提交、入口候选、配置、双环境、资产、GPU 和磁盘。若 GPU、sandbox、调度器或证据目录由部署环境管理，记录提供方和接口，不把假设写成仓库默认值。

## 1. 写基础输入

基础输入只放可以从环境核实的事实。下面的字段名与 `goal inspect` 的输入保持一致。示例采用旧版 LoongForge 目录。拆分布局请按实际模块调整 `landing_dir` 和 `write_paths`，可参考[手动快速开始](quickstart.md#手动快速开始)。

```yaml
model: my-model
task_id: my-model-train
evidence_kind: official_base
scope: train

base_paths:
  - /data/src/native-model
transplant_path: /data/work/LoongForge
landing_dir: loongforge/embodied/model/my_model
write_paths:
  - loongforge/embodied/model/my_model
  - WORK_LOG.md
placement:
  model_key: my_model
  paths:
    loongforge/embodied/model/my_model: model
    WORK_LOG.md: log

ckpt: /data/assets/checkpoint
datasets:
  - /data/assets/dataset
tokenizer: /data/assets/tokenizer
training_config: /data/src/native-model/configs/train.yaml

base_env: /data/envs/base/bin/python
target_env: /data/envs/target/bin/python
gpu_count: 8
```

`gpu_count` 是数量，不是设备列表。单次运行的设备绑定由后续 TARGET binding 提供。`training` 和 `budget` 可以在基础输入中补充，也可以由完整分析按 Task Schema 填写。

## 2. 只读检查

示例把本地准备和交付文件放在 `runs/001/`，每次运行换一个新编号。正式冻结、TARGET 和 Judge 证据使用部署方指定的独立受保护目录。

```sh
python3 -m goal inspect \
  --input model-input.yaml \
  --output runs/001/inspection
```

命令成功时退出 `0`，标准输出是结果 JSON。输出目录包含：

| 文件 | 用途 |
| --- | --- |
| `inspection.json` | 输入、源码、环境和资产的事实记录 |
| `questions.yaml` | 阻塞或非阻塞问题 |
| `analysis.template.yaml` | 与当前 Task Schema 对齐的分析起点 |
| `FORMULATOR_BRIEF.md` | Codex 完成分析时必须遵循的说明 |

`status` 为 `READY_FOR_ANALYSIS` 时表示没有阻塞问题。`NEEDS_INPUT` 时先处理 `questions.yaml`，不要通过手写字段绕过检查。

检查期间应打开真实入口、配置、Dataset、Sampler、Trainer 和启动脚本。区分训练入口与 eval、export、demo 和测试入口。源码扫描只能缩小范围，不能替代人工或 Agent 阅读。

## 3. 完成分析并生成任务

复制 `analysis.template.yaml`，按 `FORMULATOR_BRIEF.md` 填满契约。保持 `base_paths`、`transplant_path`、checkpoint、datasets、tokenizer 和解释器路径为检查时的事实。补充：

- 真实 `base_launch` 及其参数占位符，`target_launch` 使用 `pending_candidate` 并声明框架和入口约束。
- BASE/TARGET 环境 manifest 与版本化资产。
- 实际训练语义、指标语义和比较规则。
- GPU、次数、墙钟、GPU-hours 和修复轮数。
- 对阻塞问题的回答，以及预算和契约的 owner review 记录。

模型入口、采集器、配置变换和阈值放到 recipe 或待修改候选中。公共 `task/`、`judge/`、`goal/workflow/`、`goal/` 和 `scripts/delivery/` 不增加模型分支。

```sh
python3 -m goal formulate \
  --inspection runs/001/inspection \
  --analysis analysis.yaml \
  --output runs/001/formulation
```

输出目录包含：

```text
runs/001/formulation/
  task.yaml
  task.sha256
  formulation.json
  ADAPTATION_BRIEF.md
```

`formulation.json` 中的 `formal_acceptance: false` 和 `execution_performed: false` 是预期值。`task.sha256` 是该次任务生成的身份记录，不等于运行验收。

## 4. 复核、预检与冻结

任务所有者先复核 `task.yaml`、`formulation.json`、待确认问题、预算和清理方式。将 `FROZEN_DIR` 设为尚不存在的受保护输出目录绝对路径。

```sh
python3 -m task preflight \
  --task runs/001/formulation/task.yaml \
  --output "$FROZEN_DIR"
```

`preflight` 校验任务、路径、环境、入口、资产、预算和 GPU inventory，不启动训练，也不创建输出目录。

预检通过且已获批准后，使用相同任务和输出路径执行 BASE。

```sh
python3 -m task prepare \
  --task runs/001/formulation/task.yaml \
  --output "$FROZEN_DIR"
```

`prepare` 从真实 BASE 入口采集冻结身份、样本计划、原始指标和产物。失败时不会发布 freeze，会保留 staging 目录和 `failure.json`。成功后可复核：

```sh
python3 -m task verify --frozen "$FROZEN_DIR"
```

CPU 夹具只能使用 `evidence_kind: local_fixture` 和 `--allow-fixture`。它不执行真实 BASE，也不能作为正式运行。

## 5. 确定候选改动范围

使用正式 Workflow 时，保留未适配的 LoongForge 工作树供 `start` 记录初始快照。随后由 Goal 在 Task 授权的 TARGET 写入路径内实施改动。常见改动包括：

- 框架注册和真实训练入口。
- Dataset Builder、Sampler、Transform、Collator 和分片。
- Network、Module Tree、weight loading 和 loss 映射。
- Trainer、optimizer、scheduler 和梯度累积。
- 候选内的实际样本观测和指标记录。受信任的 collector 由 Runtime 在启动前单独绑定，候选不能修改。

每次改动记录目的、实际命中的对象和复跑命令。`WORK_LOG.md` 可以提供人工交接，但它的 PASS 文字不是 Judge 证据。

模型专属说明放在 `recipes/<model>/README.md`。需要独立操作规则时，在该 recipe 中增加 `AGENTS.md`，根目录只保留通用边界。

## 6. 运行检查

正式 Workflow 使用新的 run ID、Judge 私有根目录绝对路径和[已配置的 TARGET bridge](../goal/workflow/README.md#formal-target-workflow)。先核对 Node.js 22、Clawo 8.6.0 包目录、私有运行目录、collector、写入范围和两个角色的证据目录。Workflow 在首次 Goal 前创建 `run.json` 并记录初始快照，随后按当前候选自动绑定 TARGET 和 Judge 尝试。

分阶段 Workflow 自动启动本次运行的 Clawo 进程，无需 `clawo serve`。使用 Node.js 22 和固定的 Clawo 8.6.0。在 `WORKFLOW_CONFIG` 中设置 `clawo_package` 的绝对路径，也可以通过 `WORKFLOW_CLAWO_PACKAGE` 提供。新配置需移除 `clawo_url` 和 `token_file`。历史运行仍使用启动时的源码和环境。

```sh
python3 -m goal.workflow start \
  --root RUN_ROOT \
  --run-id RUN_ID \
  --frozen "$FROZEN_DIR" \
  --config WORKFLOW_CONFIG
```

同一运行用以下命令观察和恢复。

```sh
python3 -m goal.workflow status --root RUN_ROOT --run-id RUN_ID
python3 -m goal.workflow resume --root RUN_ROOT --run-id RUN_ID
```

只对已脱离的非终态运行使用 `resume`。要取消运行，使用 `python3 -m goal.workflow cancel --root RUN_ROOT --run-id RUN_ID`，随后核实终态和资源释放。Workflow 自动调用 Judge。以下命令供独立复核使用，要求 Runtime 已在受保护目录中绑定当前候选、TARGET 和检查尝试。

```sh
export MODELADAPTER_JUDGE_ROOT=/path/to/protected/judge-root
export MODELADAPTER_RUN_ID=run-id

python3 -m judge verify \
  --task-id task-id \
  --candidate-id candidate-id \
  --check-id functional

python3 -m judge accept \
  --task-id task-id \
  --candidate-id candidate-id
```

检查 ID 还包括 `data`、`numerics` 和 `integrity`。`accept` 只复核当前候选的必选回执，不启动训练。退出码和回执含义见[验证与证据](validation.md)。

## 7. 生成正式 TARGET 证据

使用正式 Workflow 时由 bridge 自动调用 Task，无需重复运行下面的命令。独立运行 Task 时，先确认批准的 GPU 分配、剩余预算、受保护 sandbox 和作业清理路径。把 `TARGET_EVIDENCE_DIR` 设为新的受保护输出目录绝对路径。Judge 只读已发布的 TARGET 证据。

```sh
python3 -m task target \
  --frozen "$FROZEN_DIR" \
  --binding "$PWD/target-binding.json" \
  --output "$TARGET_EVIDENCE_DIR"
```

运行前确认：

- freeze 是 `schema_version: "2"` 且 `evidence_kind: official_base`。
- GPU 列表长度等于 `budget.gpus` 和 `training.world_size`。
- collector、sandbox、候选快照、挂载资产和输出目录已由 Runtime 审阅。
- 当前使用量没有超过任务所有者批准的额度。

成功后输出包含 `target-record.json`、`invocation.json`、`gpu-guard.json` 和 collector 的原始产物。随后把该证据路径、record 摘要和候选指纹写入受保护 `run.json`，再执行 Judge。

## 8. 交付

Workflow 结束后单独执行交付命令。先读 `report/adaptation-report.md`，正文依次介绍参考资料、适配详情和对比测试。机器核验细节见同目录的 JSON。工具从冻结任务提取输入，从已核验快照的 `WORK_LOG.md` 读取 Agent 按模块记录的改动。显式传入的 `migration.changes` 优先。两边的训练日志完整且单位可核对时，工具自动展示逐步耗时和全局吞吐。稳态性能和峰值显存需另有配对测量，详见[交付说明](../scripts/delivery/README.md#reader-facing-report)。

从冻结任务、受保护 TARGET、Judge run 和候选补丁生成可移植目录。使用 Workflow 时，`TARGET_EVIDENCE_DIR` 取自受保护的 `run.json` 中的 `target.path`。

```sh
python3 -m scripts.delivery export \
  --frozen "$FROZEN_DIR" \
  --target "$TARGET_EVIDENCE_DIR" \
  --judge-run JUDGE_RUN_DIR \
  --patch CANDIDATE.patch \
  --baseline INITIAL_TARGET_SNAPSHOT \
  --snapshot CANDIDATE_SNAPSHOT \
  --metadata review-metadata.json \
  --output runs/001/delivery
```

`--baseline` 指适配开始前的 LoongForge 工作树快照，`--frozen` 提供原生 BASE 证据。正式 Workflow 将初始摘要写入 `run.json.baseline_snapshot_digest` 并绑定到 Judge 回执。可从同一 Judge run 的 `snapshots/c-<baseline_snapshot_digest>/` 取得初始快照，从 `snapshots/<current_candidate.candidate_id>/` 取得 `--snapshot`。

交付时先校验初始摘要，再在临时副本中应用补丁，核对文件内容、路径和可执行位。完整候选还须匹配 TARGET 指纹及 Judge 快照摘要。旧记录缺少起点摘要时仍可回放，交付状态保持 `BLOCKED`。

输入来自已有归档时，也可以使用：

```sh
python3 -m scripts.delivery replay \
  --bundle ARCHIVE_ROOT \
  --metadata review-metadata.json \
  --output runs/001/replay
```

`delivery` 不导入证据包代码、不执行补丁内容，也不会启动训练。验证补丁需要初始 TARGET 快照和验收候选快照。工具在临时副本上调用 `git apply`，原生 BASE 只提供对照证据。发布成功仍可能是 `BLOCKED`，表示回放完成但证据不足。`READY` 还需要当前候选快照、冻结输入、已验证的补丁到候选映射和全部静态检查通过。

## 失败处理

| 现象 | 处理 |
| --- | --- |
| `goal inspect` 为 `NEEDS_INPUT` | 读取 `questions.yaml`，补充真实入口、环境或资产 |
| `formulate` 提示摘要变化 | 重新检查源码或资产，使用新 inspection，不复用旧记录 |
| `preflight` 或 `prepare` 退出 `2` | 保留 staging 和错误，核对路径、预算、GPU 或输入摘要 |
| 候选变化后旧回执为 PASS | 为当前候选创建新快照和 attempt，不继承旧 PASS |
| 作业提交状态不确定 | 先查询同一稳定键，核对作业和清理状态 |
| 当前证据不足 | 保留历史记录，不把 `local_fixture` 或回放结果升级为正式验收 |

更完整的记录格式、Runtime 保护条件和恢复规则见 [Task 参考](../task/README.md)、[Workflow 参考](../goal/workflow/README.md)、[Judge 参考](../judge/README.md) 和[验收协议](contracts.md)。
