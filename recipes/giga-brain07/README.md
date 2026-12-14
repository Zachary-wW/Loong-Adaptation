# GigaBrain 0.7：任务准备与训练验证

本手册说明如何在一个已经准备好的 Docker 或训练环境中准备 GigaBrain 0.7 的 CPU 样本计划、Preflight 和正式 TARGET 证据。示例路径通过环境变量提供；资产、GPU 和预算由案例环境负责。

## 选择任务版本

新任务先完成下方容器准备，再按 [V2 BASE 指南](BASE-v2.md)绑定样本和训练窗口。当前绑定器生成单卡、单 rank 的 v2 任务，需显式传入 `--schema-version 2`、步数和重复次数。正式 TARGET 要求 v2 冻结，GPU 数与冻结的 `world_size` 一致。

下文 V1 单步示例仅用于核对旧流程。不要在同一运行目录先生成 V1 再绑定 V2。历史 8 卡任务的来源、采集局限和当前回放状态见[验证指南](../../docs/validation.md#验证-gigabrain-历史结果)。

## 运行 CPU 测试

从仓库根目录运行。使用 Python 3.10 或更新版本，并在测试环境安装 `requirements.txt` 中的依赖。公共 Task 测试位于 `tests/task`，这里的循环只跑配方自身的检查。

```sh
set -e
for test_file in test_giga07_sample_plan.py test_native_giga07.py test_stage_binding.py test_target_collector.py; do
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
source_config="$root/configs/native_a2d_one_step/config.json"
run=$(mktemp -d "$root/giga07-run.XXXXXX")

cat > "$run/v31-task.yaml" <<EOF
model: giga-brain0.7
base_paths:
  - $artifacts/giga-brain-0
  - $artifacts/giga-train
  - $artifacts/giga-datasets
  - $artifacts/giga-models
transplant_path: $root/LoongForge
landing_dir: loongforge/embodied
scope: all
base_env: $base_python
target_env: $target_python
tokenizer: $artifacts/ckpt/paligemma-3b-pt-224
ckpt: $artifacts/ckpt/open-gigaai/GigaBrain-0.7-3.5B-Base
datasets: $artifacts/data/agibot-world/AgiBotWorldLerobot_v30/agibotworld/task_327
EOF
printf 'RUN=%s\n' "$run"
```

绑定程序要求恰好这十个顶层键。旧 V3.1 输入使用 `scope: all`，绑定结果是 `train`；不要把这种兼容行为用在新版任务。仓库中的 [`task.template.yaml`](task.template.yaml) 是 V1 生成结果的字段模板，不是 V3.1 输入或可直接运行的任务。

新任务从这里转到 [V2 绑定步骤](BASE-v2.md#get-the-owner-inputs)，完成后回到下方预检。

## 历史 V1 单步配置

单步配置引用官方 `giga-brain-0/scripts/train.py` 的 A2D 训练配方。绑定程序检查单卡 ordinal `0`、单步 FP32、batch size 和梯度累积均为 `1`、DataLoader worker 为 `0`，并检查 AdamW 和 WarmupCosineScheduler 设置；这是单步冒烟路径。[`target_collector.py`](target_collector.py) 可处理多 rank 观测，但不会将单卡冻结改为多卡任务。固定参数见 [`stage_binding.py`](stage_binding.py) 的 `_validate_config`。配置中的权重、数据、PaliGemma Tokenizer 必须与 YAML 一致。FAST 与归一化统计应分别指向 `$artifacts/ckpt/physical-intelligence/fast` 和 `$artifacts/data/agibot-world/AgiBotWorldLerobot/agibot_a2d_norm_stats.json`。原生采集器还会核对 seed `6666`。

### V1 采集首批样本并绑定任务

把旧单步配置复制到独立暂存根。样本采集只消费原生 DataLoader 的第一个 CPU batch，不构造模型，不启动训练；不能用该单批样本计划替代新版多步窗口。

```sh
bind_task() {
  work=$1
  stage="$work/docker-stage"
  config="$stage/configs/native_a2d_one_step/config.json"
  mkdir -p "$stage/configs/native_a2d_one_step"
  cp "$source_config" "$config"

  CUDA_VISIBLE_DEVICES= \
  PYTHONNOUSERSITE=1 \
  PYTHONPATH="$artifacts/envs/gb0_shims:$artifacts/giga-brain-0:$artifacts/giga-train:$artifacts/giga-datasets:$artifacts/giga-models" \
  "$base_python" -B recipes/giga-brain07/collect_sample_plan.py \
    --config "$config" --output "$work/sample-plan.json"

  "$base_python" -B recipes/giga-brain07/stage_binding.py \
    --task "$work/v31-task.yaml" \
    --sample-plan "$work/sample-plan.json" \
    --docker-root "$stage" --output "$work/task.yaml"
}

bind_task "$run"
```

采集成功会打印 `SAMPLE_PLAN_WRITTEN`，并在 `sample-plan.json` 保存 rank `0` 的实际样本 ID。绑定成功会打印 `BOUND_TASK_WRITTEN`，并把 probe、配置、FAST 和归一化统计写到按内容寻址的暂存目录。任一步退出非零就停止。保留错误日志，不用猜测的样本 ID 或占位配置继续。

## 检查已绑定的任务

Preflight 查询容器内 GPU 库存并核对绑定，不启动训练，不发布冻结目录。

```sh
MODELADAPTER_PYTHON="$base_python" scripts/run.sh preflight \
  --task "$run/task.yaml" --output "$run/frozen"
```

## 候选训练观测

数值采集不再把冻结任务中的样本计划、训练参数或日志文本当作观测证据。[`target_collector.py`](target_collector.py) 的 `numerics` 检查会读取每个 rank 的运行时观测文件，严格核对 rank/world size、每一步消耗的样本 ID、生效训练参数、资产摘要和第 0 步到第 `steps - 1` 步的 optimizer 完成记录。任一步、任一 rank 缺失或漂移都会阻止 `samples.json`、`effective.json` 和 `metrics.jsonl` 发布；`train.log`、`metrics.jsonl` 或舍入后的 loss 日志不能作为回退来源。

候选训练实现必须记录真实运行过程。可以使用 [`target_capture.py`](target_capture.py) 记录每个 rank 的运行时观测，并将它随候选实现一起提供；如果候选已有等价实现，则必须写出相同的字段和语义：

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

## 历史 V1 单步结果

Docker 同步树 `4a96eec82077019d4e4791abd738392622e33a99` 上，原生参考和两次旧版 BASE 子运行各完成一次 FP32 FSDP2 optimizer step，并写出 checkpoint。三次样本均为 `episode:191:frame:652`，loss 和 LR 的 FP32 位相同，梯度范数位分别为 `4065f928`、`4065fd41`、`4065f0c9`。旧 Prepare 比较两次 BASE 时退出 `2`，未发布冻结。它没有运行 LoongForge TARGET。旧命令和产物仍按原契约解释；不要按旧逐位门槛补跑新版验收。

这些历史样本来自旧采集路径，不构成新版多 rank、多 step TARGET 观测证据。旧训练日志中的舍入 loss 也不能证明候选输出了当前契约要求的逐 rank backward 标量。

## 新版真实验收

- 先确认窗口和采集次数。建议 5 个实际 optimizer 更新、每个 freeze 1 次 BASE、每候选 1 次 TARGET，目前不是固定值。对齐真实样本、初始权重、seed、精度、batch、optimizer、Scheduler 和采样时机。LoongForge 使用实际可用的 `giga_brain07` 注册与 `FinetuneTrainer`，核对 checkout 和生效配置。
- 同一训练口径下，每个必选 `(step, rank)` 的未舍入 `total_loss` 要满足 `abs(target_total_loss - base_total_loss) < 0.01`。等于 `0.01` 不通过。BASE 与 TARGET 都必须覆盖契约中的全部 step 和 rank，重复行或缺失行均不通过。`metrics.jsonl` 的每行使用 `{"step": ..., "rank": ..., "metrics": {"total_loss": ...}}`。LR 和梯度范数只用于排障，不要求逐位相同或重复 BASE。
- 经授权后才真跑。用实际训练环境完成 CUDA 工具链预检，并保存每次启动前的 GPU UUID、显存、利用率、计算进程及作业记录。非零已用显存不单独阻塞，仍检查可用显存和计算占用。`allocated_gpu_hours` 是 GPU 数乘进程墙钟时间，不是 GPU 忙碌时间。
- 正例发布后先运行 `verify`。在隔离任务和产物副本上修改一项实际绑定的输入，核对 `verify` 退出 `2` 并报告 `immutable input changed`。不要改共享资产或正例目录；需要额外训练时先核对批准的预算。保留本次冻结与负例检查的独立日志。
