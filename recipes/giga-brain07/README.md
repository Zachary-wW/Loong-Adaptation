# GigaBrain 0.7：任务准备与训练验证

本手册说明如何在一个已经准备好的 Docker 或训练环境中准备 GigaBrain 0.7 的 CPU 样本计划、Preflight 和正式 TARGET 证据。示例路径通过环境变量提供；资产、GPU 和预算由案例环境负责。

本配方按参考训练配置准备单机单卡或多卡任务。每卡 batch、训练步数、seed、优化器和学习率调度参数从已核对的配置读取。设备由[通用资源探测](../../task/README.md#discover-idle-gpus)或外部调度结果提供。按 [BASE 指南](BASE.md)绑定批准的训练步数和 BASE、TARGET 重复次数。历史 8 卡任务的来源、采集局限和回放结果见[验证指南](../../docs/validation.md#验证-gigabrain-历史结果)。

## 检查适配代码位置

先用已移除本次适配的目标源码查看框架目录和同类实现。命令只读，不需要 GPU。

```sh
python3 -B recipes/giga-brain07/framework_layout.py --target "$root/LoongForge"
```

`reference_packages` 列出同时具有模型、数据、配置和示例目录的同类实现。`paths` 列出配方识别的备选路径。绑定器只取所有者提供的 `landing_dir`、`extra_write_paths` 和配方约定的 `WORK_LOG.md`。主目录必须精确到模型包，无法识别的额外路径需要先审查配方。新任务会把职责写入 `task.yaml` 的 `placement`。

| 用途 | 拆分布局下的路径 |
| --- | --- |
| 模型和策略 | `loongforge/models/embodied/giga_brain07/` |
| 数据集、采样器和数据变换 | `loongforge/data/embodied/giga_brain07/` |
| 模型配置 | `configs/models/giga_brain07/` |
| 启动示例 | `examples/giga_brain07/` |
| 模型与数据注册 | 按需单独授权 `loongforge/models/catalog.py` 和 `loongforge/data/embodied/registry.py` |
| 公共代码 | 仅明确授权的共享文件，保留原有类清单，禁止新增本模型的条件分支 |

准备好候选后按[静态检查说明](../../task/README.md#placement-checks)自检。静态检查不能判断所有实现是否复用了框架能力，最终还需审查实际注册、构建和训练路径。

## 运行 CPU 测试

从仓库根目录运行。使用 Python 3.10 或更新版本，并在测试环境安装 `requirements.txt` 中的依赖。公共 Task 测试位于 `tests/task`，这里的循环只跑配方自身的检查。

```sh
set -e
for test_file in test_prepare_config.py test_giga07_sample_plan.py test_native_giga07.py test_stage_binding.py test_target_collector.py test_split_target.py; do
  env -u BASH_ENV -u ENV CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 \
    python3 -B -m unittest discover -s recipes/giga-brain07/tests -p "$test_file" -q
done
```

这些用例使用 CPU 夹具和模拟的 GPU 查询。通过只证明当前代码的夹具结果，不能证明容器资产可用或真实训练通过。

## 在容器内准备运行

在准备好的 Docker 或训练环境中核对源码压缩包的 SHA-256，然后解压并从源码根目录执行。下列命令使用同一个容器 shell。确认 BASE 与 TARGET 环境、LoongForge checkout 和挂载资产存在。将源码和挂载资产作为只读输入。运行目录需要足够空间保存原始日志和每次训练的 checkpoint。

```sh
set -eu
root="${MODELADAPTER_DOCKER_ROOT:?set MODELADAPTER_DOCKER_ROOT}"
artifacts="${MODELADAPTER_ARTIFACTS:?set MODELADAPTER_ARTIFACTS}"
base_python="$root/envs/base/bin/python"
target_python="$root/envs/target/bin/python"
run=$(mktemp -d "$root/giga07-run.XXXXXX")

cat > "$run/owner-input.yaml" <<EOF
model: giga-brain0.7
base_paths:
  - $artifacts/giga-brain-0
  - $artifacts/giga-train
  - $artifacts/giga-datasets
  - $artifacts/giga-models
transplant_path: $root/LoongForge
landing_dir: loongforge/models/embodied/giga_brain07
extra_write_paths:
  - loongforge/data/embodied/giga_brain07
  - configs/models/giga_brain07
  - examples/giga_brain07
scope: all
base_env: $base_python
target_env: $target_python
tokenizer: $artifacts/ckpt/paligemma-3b-pt-224
ckpt: $artifacts/ckpt/open-gigaai/GigaBrain-0.7-3.5B-Base
datasets: $artifacts/data/agibot-world/AgiBotWorldLerobot_v30/agibotworld/task_327
EOF
printf 'RUN=%s\n' "$run"
```

`owner-input.yaml` 需要十个基础字段，可选的 `extra_write_paths` 只填写本次获准修改的额外相对路径。绑定器保留落点和 WORK_LOG.md。涉及公共注册表、训练器或调度器的修改需提前明确写入范围。旧布局先检查注册文件和实际目录，主目录需精确到 `loongforge/embodied/model/giga_brain07`。

在 LoongForge `66fbd523` 布局上，采集器按 `models/embodied/registry.py` 选择引擎，检查注册适配器、策略符号和原生采样器，通过 torchrun 调用 `loongforge/train.py`。Functional 在 CPU 上调用 Trainer 的实际模型构建器，并核对构建出的注册模型和策略。该构建需要足够的主机内存，旧 split 配置在构建时会加载 `model.pretrained`。候选仍需按下文输出逐 rank 训练观测，原版示例脚本不提供本仓库的验收证据。`scope: all` 是这份输入的约定，绑定器会生成 `scope: train` 的任务。[任务模板](task.template.yaml)展示生成结果的结构。

接下来按 [BASE 绑定步骤](BASE.md#get-the-owner-inputs)运行采样和绑定命令，完成后回到下方预检。两个命令都会使用当前格式，无需指定版本。已有脚本仍可传 `--schema-version 2`。旧单步脚本需要补齐所有者输入、批准配置、步数和重复次数，并在新目录重新采样。

从参考脚本生成方案时，先按 [BASE 指南](BASE.md) 核对显式导出的环境变量。指定 `--world-size` 会同步更新原配置已声明的进程数和卡数。若原始配置互相矛盾、FSDP 参数与启动器不一致，或 sampler 使用了与训练不同的 seed，先解决差异再继续。外部提供的精度 JSON 也要经过同样的检查。

使用 `--allocation` 时保留资源探测的完整输出。绑定器会核对采样次数、卡号、UUID、每张卡观测到的最低空闲显存和阈值。手工预分配的设备使用 `--devices` 和 `--min-free-memory-mib`。历史预演生成的 `task.yaml` 仅用于复核，不能替代本轮绑定。

采集成功会打印 `SAMPLE_PLAN_WRITTEN`，并在 `sample-plan.json` 按 rank 保存原生 CPU 加载器产生的样本 ID，正式训练逐批核对。绑定成功会打印 `BOUND_TASK_WRITTEN`，并把 probe、配置、FAST 和归一化统计写到按内容寻址的暂存目录。任一步退出非零就停止。保留错误日志，不用猜测的样本 ID 或占位配置继续。

## 检查已绑定的任务

Preflight 查询容器内 GPU 库存并核对绑定，不启动训练，不发布冻结目录。

```sh
MODELADAPTER_PYTHON="$base_python" scripts/run.sh preflight \
  --task "$run/task.yaml" --output "$run/frozen"
```

## 候选训练观测

数值采集不再把冻结任务中的样本计划、训练参数或日志文本当作观测证据。[`target_collector.py`](target_collector.py) 的 `numerics` 检查会读取每个 rank 的运行时观测文件，严格核对 rank/world size、每一步消耗的样本 ID、生效训练参数、资产摘要和第 0 步到第 `steps - 1` 步的 optimizer 完成记录。任一步、任一 rank 缺失或漂移都会阻止 `samples.json`、`effective.json` 和 `metrics.jsonl` 发布；`train.log`、`metrics.jsonl` 或舍入后的 loss 日志不能作为回退来源。

TARGET 的 Functional 与 Data 检查在导入候选之前应用冻结的 `OMP_NUM_THREADS` 和 `MKL_NUM_THREADS`，并设置 PyTorch CPU intra-op 线程数。Numerics 把相同的变量传给训练启动进程，由 torchrun 或旧版 launcher 传给训练 rank。split 路径也将 OpenBLAS 和 NumExpr 线程数设为同一个冻结值，与 CLI 版本无关。线程数沿用 [BASE 原生启动器](launch_fsdp2.py) 的每进程 2 线程设置。

升级时重新采样并绑定，待授权后用 Prepare 生成新冻结。用新路径打包采集器并将新 SHA-256 绑定到 TARGET。旧冻结继续使用其原有绑定和证据。缺少两项线程设置的旧冻结无法直接用于新版采集器。

### Split Trainer

由可信 Runtime 在准备 TARGET 绑定时从已审查的配方生成采集包。指定全新的输出文件，计算整个文件的 SHA-256，将路径和摘要填入 TARGET 绑定的 `collector`。如 Judge 运行记录要求文件名为 `collector.py`，可直接用该名称打包。Python 按文件内容加载 zipapp。

```sh
python3 -B recipes/giga-brain07/package_target_collector.py "$collector_path"
shasum -a 256 "$collector_path"
```

Task 将这个文件只读挂载为 `/inputs/collector.py`。采集器用单节点 torchrun 和沙箱内的回环地址启动各 rank。每个 rank 从同一个包进入 [`split_target.py`](split_target.py)，执行候选快照中的 `loongforge/train.py`。启动前核对 GPU 掩码与 rank，Trainer 初始化后核对实际设备、加载器、AdamW 和调度器。受保护的采集包由 Runtime 管理。

Split TARGET 采集器直接从冻结合同构造原生训练参数。单 rank 快照通过 `examples/giga_brain07/finetuning/native-a2d-cli-v1` 声明支持新版 A2D CLI 时，Functional 与 Data 使用 Trainer 的 CPU loader，Numerics 通过受保护的 rank 入口使用 `--pretrained-checkpoint` 加载绑定权重。训练停止步和 LR 调度跨度分别绑定。已有多 rank 合同继续使用原来的数据与权重参数。

在 macOS 上可单独验证候选示例的 `--print-argv` 输出。以下 CPU 测试在禁用写入和网络的本机沙箱中运行该模式，将输出与采集器构造的参数逐项比较。

```sh
M01_CURRENT_CANDIDATE=/path/to/M01 python3 -B -m unittest discover -s recipes/giga-brain07/tests -p test_target_collector.py -q
```

采集器在 `_train_forward` 入口读取实际 batch 的样本 ID，在 `_backward_loss` 内读取同步那一批传给 `Tensor.backward` 的标量，并在原生 `optimizer.step` 成功返回后记录更新。梯度累积时按 forward 顺序收集全部微批的样本。采集器从实际 Trainer 和数据配置读取训练输入路径。BASE 使用的 `config`、`approved_config` 和 `probe` 单独按冻结挂载计算摘要。

每个 rank 在原生入口成功退出且完成整个窗口后写一个 JSON 文件。Collector 等 torchrun 成功退出后核对全部 rank 的文件并发布采集产物。正式验收由独立 Judge 按冻结契约复核 Task 发布的受保护证据。候选快照和接入点由可信 Runtime 审查，因为采集助手和候选训练代码在同一个 rank 进程中运行。CPU 夹具覆盖打包、入口、观测和拒绝路径。CUDA、FSDP、真实训练数值及正式验收需另行验证。

### 旧版 Launcher

旧布局继续通过候选 launcher 启动。候选可在原生训练进程中调用 [`target_capture.py`](target_capture.py)，或提供写出相同字段和语义的实现。

- `training` 是 Launcher/Trainer 实际解析并生效的训练参数，不能从冻结任务直接复制。除 `sample_ids_by_rank` 外的键必须与契约中的 `training` 完全一致，包括 seed、精度、micro batch、梯度累积、world size、optimizer、scheduler、步窗口和 step unit。
- `assets` 覆盖契约中的每个资产键，值为实际使用的绝对路径及 SHA-256，或由助手计算文件/目录指纹。路径和摘要必须与冻结资产一致。
- 每个 rank 在完成每一步 optimizer 更新后记录该步的 `step`、按实际 forward 顺序消耗的 `sample_ids` 和传给 native `backward` 的未舍入 `total_loss`。有梯度累积时，loss 取触发该次 optimizer 更新的 synchronized backward；`sample_ids` 仍包含本轮累积的全部实际样本。跳过 optimizer step、只有日志值或没有 synchronized backward 标量都不算完成。
- 每个训练进程调用一次 `finalize()`。成功时观测目录中只有 `rank-0000.json` 到 `rank-(world_size-1).json` 这些完整文件。

训练入口在构造好 `FinetuneTrainer` 后接上助手。下列代码展示调用边界；`runtime_training` 和 `observed_assets` 必须由本次运行的实际配置和挂载路径构造。

```python
from target_capture import TargetCapture

capture = TargetCapture.from_environment(runtime_training, observed_assets)
capture.attach_giga_brain(trainer)
try:
    trainer.train()
except Exception:
    raise
else:
    capture.finalize()
```

`attach_giga_brain` 在 native `forward_step`、`accelerator.backward` 和 `optimizer.step` 边界收集观测，并核对 `cur_step`、rank、world size、梯度累积和 optimizer 是否实际完成。如果候选的 Trainer 不暴露这些属性或调用边界，应在对应位置显式调用 `record_batch`、`observe_loss` 和 `complete_step`，或在 optimizer 已完成后调用 `record_step(step, consumed_sample_ids, backward_scalar)`。不要用日志、重算或冻结计划补齐缺失记录。

`from_environment()` 按十进制解析环境变量。8 个进程分别设置 `RANK=0` 到 `RANK=7`，全部设置 `WORLD_SIZE=8`，并与 `runtime_training["world_size"]` 一致。单进程默认 rank 为 0、world size 为 1。显式传入构造函数的 rank 和 world size 仍须是整数。

Launcher 必须把 `MODELADAPTER_TARGET_OBSERVATION_DIR`、`RANK` 和 `WORLD_SIZE` 传给每个训练进程，并在训练成功后、Launcher 退出前完成 `finalize()`。训练失败时不要补写缺失的 rank 文件。

资产目录指纹可能与完整文件哈希一样昂贵，尤其是大型数据集。每个 rank 都会在启动时计算一次，需在批准的 GPU/墙钟预算内预留该时间并确认只读挂载可访问。助手只使用标准库，但不会替代候选 Trainer，也不会绕过 LoongForge 的训练路径。

## 历史单步结果

Docker 同步树 `4a96eec82077019d4e4791abd738392622e33a99` 上，原生参考和两次旧版 BASE 子运行各完成一次 FP32 FSDP2 optimizer step，并写出 checkpoint。三次样本均为 `episode:191:frame:652`，loss 和 LR 的 FP32 位相同，梯度范数位分别为 `4065f928`、`4065fd41`、`4065f0c9`。旧 Prepare 比较两次 BASE 时退出 `2`，未发布冻结。它没有运行 LoongForge TARGET。旧命令和产物仍按原契约解释；不要按旧逐位门槛补跑新版验收。

这些历史样本来自旧采集路径，不构成新版多 rank、多 step TARGET 观测证据。旧训练日志中的舍入 loss 也不能证明候选输出了当前契约要求的逐 rank backward 标量。

## 正式验收

- 先确认窗口和采集次数。先核对参考启动脚本及其覆盖项，缩短训练窗口时保留原始调度参数，单独记录每项差异。对齐真实样本、初始权重、seed、精度、batch、optimizer、Scheduler 和采样时机。LoongForge 使用实际可用的 `giga_brain07` 注册与 `FinetuneTrainer`，核对 checkout 和生效配置。
- 同一训练口径下，每个必选 `(step, rank)` 的未舍入 `total_loss` 要满足 `abs(target_total_loss - base_total_loss) < 0.01`。等于 `0.01` 不通过。BASE 与 TARGET 都必须覆盖契约中的全部 step 和 rank，重复行或缺失行均不通过。`metrics.jsonl` 的每行使用 `{"step": ..., "rank": ..., "metrics": {"total_loss": ...}}`。LR 和梯度范数只用于排障，不要求逐位相同或重复 BASE。
- 经授权后才真跑。用实际训练环境完成 CUDA 工具链预检，并保存每次启动前的 GPU UUID、显存、利用率、计算进程及作业记录。非零已用显存不单独阻塞，仍检查可用显存和计算占用。`allocated_gpu_hours` 是 GPU 数乘进程墙钟时间，不是 GPU 忙碌时间。
- 正例发布后先运行 `verify`。在隔离任务和产物副本上修改一项实际绑定的输入，核对 `verify` 退出 `2` 并报告 `immutable input changed`。不要改共享资产或正例目录；需要额外训练时先核对批准的预算。保留本次冻结与负例检查的独立日志。

The split TARGET collector imports the native model, dataset, loss, and
trainer dependencies from four explicit recipe assets. Fresh contracts bind
`native-giga-models`, `native-giga-datasets`, `native-giga-brain-0`, and
`native-giga-train` to the same paths and fingerprints as their BASE sources.
Run the packaged collector with `python -IB` and mount those assets read-only.
The `native-a2d-cli-v1` launcher and collector support one rank. A contract
requesting multiple ranks for that candidate fails before worker launch.
