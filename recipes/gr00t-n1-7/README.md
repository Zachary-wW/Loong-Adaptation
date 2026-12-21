# GR00T N1.7 配方

本配方面向单 LeRobot 数据集、单 rank、从 step 0 开始且梯度累积为 1 的原生训练窗口。配置提取、统计预检、样本计划、样本与 loss 观测及 BASE 产物导出均有独立接口。样本计划和原生入口须随各自增量进入同一受审代码包，才能完成绑定。

2026-12-20 的 M02 开发复测在单卡上启用 `torch.use_deterministic_algorithms(True, warn_only=False)` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，保留 FA2、BF16 autocast、FP32 参数存储、batch 32、累积 1、seed 42 和原生学习率调度。两次独立 BASE 与一次 TARGET 各完成 30 次优化器更新，960 个实际样本同序，TARGET 与两份 BASE 的逐步未舍入 `total_loss` 完全相同。

默认运行设置下，TARGET-03 与两份默认 BASE 的比较均在第 25、28、30 步超过本轮锁定容差。正式验收状态为 `NOT_PROVEN`。复测证据见 [Issue #3](https://github.com/Zachary-wW/Loong-Adaptation/issues/3#issuecomment-7874036893)。

## 复查当前 LoongForge 候选

从本仓库根目录执行，将 `CANDIDATE` 指向已复核的 LoongForge 工作树。示例的 `--print-argv` 输出实际启动会用的参数数组和白名单环境变量，启动计划可在 CPU 上检查。检查器核对冻结参数及唯一的 checkpoint、dataset 和输出目录绑定。加上 `--effective` 会核对冻结 YAML 内容，并用计划指定的 LoongForge Python 在无 GPU 环境调用实际 Torch 解析器。检查器比较合并后的训练、模型和数据配置及显式资产路径。只在已审阅的源码树和 Python 环境使用 `--effective`。资产身份沿用 Task 预检。

```sh
example="$CANDIDATE/examples/gr00t_n1_7/run_gr00t_n1_7_finetune.sh"
bash "$example" --print-argv --strict-deterministic --stop-step 30 |
  python3 -B recipes/gr00t-n1-7/check_candidate_plan.py --effective
bash "$example" --print-argv |
  python3 -B recipes/gr00t-n1-7/check_candidate_plan.py --default --effective
```

strict 示例设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，Policy 构造时启用 PyTorch 严格确定性。LoongForge Trainer 用 `--train-iters 30` 结束开发窗口，cosine 调度仍跨度 10,000 步、预热 500 步。普通启动沿用 10,000 次更新和原性能设置。示例继承操作者设置的 `CUDA_VISIBLE_DEVICES`，也保留用于无 GPU 检查的空值。

操作者可在启动命令末尾为 `data.relative_stats_path`、`data.modality_config_path`、`data.native_gr00t_root`、`data.cosmos_processor_path` 和 `model.model_name` 各传入一个 `key=/absolute/path`。检查器在本地核对显式路径及其类型。使用 `--strict-deterministic` 或 `--stop-step` 时，启动器只接受上述资产覆盖，并要求 4 个 worker。原生源码根使用显式 `data.native_gr00t_root` 或默认的 `/inputs/Isaac-GR00T`。`model.strict_determinism=true` 由 strict 启动命令添加。

实际复测前绑定已批准的 checkpoint、数据、Cosmos 处理器、原生根、模态和派生统计，使用从 step 0 开始的全新输出目录。候选从选中的 checkpoint 读取 `processor_config.json`、`statistics.json` 和 `embodiment_id.json`，数据的绝对统计来自 `meta/stats.json`，派生相对统计由 `data.relative_stats_path` 绑定。样本 ID 使用 LeRobot 元数据的 episode ID 和零基窗口起点，按既有[样本计划](PLAN.md)核对顺序。切换 Isaac-GR00T 源树时新开训练进程。

本地检查只证明启动配置。要验证此候选的 strict 训练结果，获批后用同一入口运行 30 次真实更新，按已冻结的 strict BASE 口径核对实际样本顺序和逐步 loss。上文的开发复测结果属于 2026-12-20 的候选，正式验收仍为 `NOT_PROVEN`。

## 准备顺序

1. 按[原生配置提取](CONFIG.md)生成配置目录。导出时使用随后要绑定的原生参考、checkpoint 和数据集。模态 Python 文件应是参考树内受审的文件。保留 `config.json`、`modality.json`、`provenance.json`，供计划和入口核对原生参数、路径与来源。
2. 用导出的 `modality.json` [检查数据集](#检查数据集)。原始相对统计含有 `__fingerprints__` 时，生成审查副本并由任务所有者批准派生目录。[临时数据集视图](DATASET.md)让原生工厂只回写私有元数据，载荷依赖操作者的只读挂载。
3. 按[计划命令](PLAN.md)用 `plan_samples.py` 在原生 Python 环境生成 CPU 样本计划。传入同一个配置目录、数据集、批准的派生目录（若有）及窗口步数，输出到输入之外的全新文件。把输出的 `sample_ids_by_rank` 原序填入 `training.sample_ids_by_rank`，保留重复 ID。计划仅给出期望顺序。[采样与 ID 约定](SAMPLES.md)
4. 依下文准备 Task 绑定。原生入口按[启动说明](LAUNCH.md)使用[样本身份](IDENTITY.md)和[原生训练观测窗口](WINDOW.md)，在训练调用中核对实际样本。窗口结束后通过 [BASE 观测接口](BASE.md)取得记录，按[产物规则](EVIDENCE.md)导出。

## 准备最窄 Task 绑定

### 首次检查

从 Loong-Adaptation 控制仓库运行 `python3 -m goal inspect --input "$OWNER_INPUT" --output "$INSPECTION"`。按[新模型接入指南](../../docs/onboarding.md#2-只读检查)查看 `questions.yaml` 和 `analysis.template.yaml`。以下值写入本次 owner 输入，训练范围填写 `scope: train`。

| 字段 | 本配方所需输入 |
| --- | --- |
| `base_paths` | 合包布局使用两个受信只读目录。一个是保留 `task/` 和 `recipes/gr00t-n1-7/*.py` 布局的最小执行包，含已审阅的两个入口、不含测试、凭据、资产或运行输出。另一个是与配置来源一致的原生 Isaac-GR00T 参考根目录。不要绑定整个 Loong-Adaptation 仓库。 |
| `ckpt`、`datasets`、`tokenizer` | 各用已批准的本地只读目录。只给一个数据集，inspection 会生成 `checkpoint`、`dataset`、`tokenizer` 三个资产名。这里的 `tokenizer` 指可离线读取的 `nvidia/Cosmos-Reason2-2B` 处理器目录。 |
| `training_config` 或 `config` | 指向 `prepare_config.py` 的整个输出目录。inspection 将此路径带入分析模板的 `assets.config`。 |
| `base_env`、`target_env` | 各自的实际 Python 可执行文件。分析阶段还须补齐版本和环境 manifest。 |
| `transplant_path`、`landing_dir`、`write_paths` | 目标工作区和 owner 授权的落点及写入范围。落点须落在授权写路径内。若任务使用 `placement`，在检查时由 owner 提供。M02 使用 `model_key: gr00t_n1_7` 和 `registration_value: Gr00tN1d7`，保留 LoongForge 的既有 family 字面值。 |

[启动说明](LAUNCH.md)的三目录拆分示例与这里的两目录合包任选一种。入口、cwd、`PYTHONPATH` 和 `base_paths` 列表须按所选布局一致填写。

绑定的目录树只接受普通文件和目录。Task 指纹会拒绝树内的符号链接和特殊文件，所以 Hugging Face 缓存中的符号链接快照与包含载荷链接的临时数据集视图均不能作为冻结资产。由操作者提供对应的只读实目录。冻结绑定指向原数据集，工厂临时视图在执行时创建。

`goal formulate` 继承 inspection 的 `base_paths`，校验原路径、顺序和摘要。漏掉执行包或原生参考时，补齐 owner 输入后重新检查。更新代码包或授权写入范围也要重新检查。

### 完成分析与预检

- 保留检查得到的 `checkpoint`、`dataset`、`tokenizer`。将完整导出目录绑定为 `assets.config`。有批准的派生统计时再添加 `assets.derived_stats`，指向同时含 `relative_stats.json` 和 `provenance.json` 的目录。入口只接收这四个目录资产和该可选派生目录。样本计划的有序 ID 进入训练字段。
- `base_launch.args` 用参数数组 `["--output-dir", "{output_dir}"]`。采用合包布局时，`base_launch.entrypoint` 指向执行包里的 `recipes/gr00t-n1-7/launch_native.py`，`cwd` 可用执行包根目录。`env.PYTHONPATH` 加入 `task/` 的绝对父目录，使入口可导入 `task`。入口、cwd 和 `PYTHONPATH` 的每个条目均须落在已绑定的 `base_paths` 中。仅使用标准产物时，必填的 `base_launch.artifacts` 填空数组。
- Task runner 用 `base_env.python` 启动入口，设置 `MODELADAPTER_CONTRACT`，并把每次已创建的独占尝试目录传给 `{output_dir}`。[原生入口](LAUNCH.md)在尝试目录内准备私有工作目录和只读 tokenizer 映射，按原生模型名离线解析。原生输出放在尝试目录的 `native/` 下，runner 直接在尝试目录核对 `effective.json`、`samples.json` 和 `metrics.jsonl`。
- 按同一原生配置和样本计划填写 `training`。窗口从 step 0 开始，单 rank、梯度累积 1，使用正数 `fork` worker、原生 `adamw_torch` 与 `cosine`。窗口步数与调度总步数分别记录，保留原生 warmup 和调度。[窗口约束](WINDOW.md) · [训练字段与产物](EVIDENCE.md)
- `total_loss` 是原生 BASE 的唯一必需指标，值取传给 `accelerator.backward` 的实参。owner 还须确认 BASE/TARGET 重复次数、绝对差阈值及是否包含边界、GPU 和显存下限、超时、累计预算、回修次数和清理路径。落点、预算与阈值按 M02 单独批准。正式 BASE 路径须在 `base_launch.env.CUDA_VISIBLE_DEVICES` 显式选择获批的单卡。

解答阻塞问题后，运行 `python3 -m goal formulate --inspection "$INSPECTION" --analysis "$ANALYSIS" --output "$FORMULATION"`。owner 审阅生成的 `task.yaml` 后，可用 `python3 -m task preflight --task "$FORMULATION/task.yaml" --output "$FROZEN_DIR"` 校验。各输出路径须为输入之外的全新位置。契约生成和预检属于准备阶段，真实 BASE 由另行批准的 Task Prepare 执行。正式 TARGET 仍为 `pending_candidate`，正式候选入口、受保护的 TARGET 绑定和正式验收均待完成。[Task 接口](../../task/README.md) · [验收协议](../../docs/contracts.md)

## 检查数据集

从 Loong-Adaptation 仓库根目录执行。将 `DATASET` 指向数据集根目录，将 `MODALITY_JSON` 指向配置提取导出的 `modality.json`。数据集须提供 `meta/info.json`、`meta/modality.json`、`meta/stats.json` 以及相对组所需的 `meta/relative_stats.json`。

```sh
python3 -B recipes/gr00t-n1-7/preflight.py \
  --dataset "$DATASET" --modality-config "$MODALITY_JSON"
```

检查通过时退出 0，并打印相对动作组及其 `[窗口长度, 组宽度]`。窗口取自 action 的 `delta_indices`，组宽度取自模态切片。检查覆盖使用到的平坦 state 和 action 列的统计数组、相对组的参考状态与六个统计字段，以及原生缓存所需的浮点列字段。逐元素检查 `std >= 0`、`min <= max` 和 `q01 <= q99`。

原生相对 EEF 的 `XYZ_ROT6D` 和 `XYZ_ROTVEC` 分别要求动作与参考状态宽度为 9 和 6。相对关节动作使用 `DEFAULT` 格式。齐次矩阵形式的相对 EEF 超出当前检查范围。命令只读 JSON 元数据。输入问题写入标准错误，退出码为 1。

`LeRobotEpisodeLoader.get_dataset_statistics()` 将 `relative_stats.json` 原样交给合并逻辑。原生 `merge_statistics()` 把每个顶层键当作统计组并读取 `mean`。`__fingerprints__` 因此会触发 `KeyError('mean')`。

## 生成审查副本

将 `DERIVED_DIR` 指向数据集之外尚不存在的目录，父目录须已存在。预检比较输出父目录及其祖先与数据集根目录的文件系统身份，可识别符号链接和大小写别名。

```sh
python3 -B recipes/gr00t-n1-7/preflight.py \
  --dataset "$DATASET" --modality-config "$MODALITY_JSON" \
  --derive-relative-stats "$DERIVED_DIR"
```

统计通过检查且含有 `__fingerprints__` 时，命令生成 `relative_stats.json` 和 `provenance.json`。派生统计保留各组的数值及组内附加字段。旁车记录移出的指纹元数据、四个数据文件和配置文件的路径与 SHA-256，以及派生文件的 SHA-256。遇到未知顶层键、无效统计或已存在的输出路径时拒绝派生。原件仅作读取，审查副本需要由任务所有者复核后另行绑定。

## 本地 CPU 验证

```sh
python3 -B -m unittest discover -s recipes/gr00t-n1-7/tests -v
./scripts/test.sh all
```

离线单测覆盖配置提取、统计预检、派生文件、样本顺序计划、样本 ID 传递与拆分，以及 loss 和完整观测窗口的核对。离线原生 CPU 诊断使用合成的两步输入、原生动作头和 Trainer、模拟 backward。诊断核对了逐步记录，并验证第二步误用首批时会被拒绝。该诊断未执行实际训练。
