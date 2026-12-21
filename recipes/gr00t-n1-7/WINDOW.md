# GR00T N1.7 原生训练观测窗口

调用方提供已导入的 Isaac-GR00T `gr00t.experiment.experiment` 模块、已验证的原生配置和本次 `SamplePlan`。接口对应上游 `23ace64f17aa5015259b8609d371eb61a357c776`，支持从全局 step 0 开始的单 rank、单 LeRobot 数据集、梯度累积 1 和正数 `fork` worker。[配置](CONFIG.md) · [样本计划](SAMPLES.md)

```python
from native_window import observe_native_window

with observe_native_window(experiment_module, plan) as window:
    experiment_module.run(config)

records = window.records
training_args = window.training_args
sample_context = window.sample_context
```

窗口只接管该模块的一次 `Gr00tTrainer` 构造和一次原生 `Trainer.train` 调用。创建训练 DataLoader 时临时安装真实样本 ID 数据集和 collator，随后恢复 Trainer 上的原绑定。训练步由 `capture_native` 配合 `split_batch` 去掉 ID 旁路，并按样本计划核对真实消费顺序。正常回调在完成计划最后一个全局 optimizer step 时设置 `should_training_stop`。原生 `TrainingArguments.max_steps` 必须是至少覆盖窗口长度的正整数，按 epoch 训练的模式会在调用 `Trainer.train` 前被拒绝。总步数、warmup、scheduler 和已注册回调仍按原配置运行。例如，原生 10,000 总步和 500 步预热不会随窗口截短。提前停止、跳过更新、实际 worker 或 batch 漂移、样本顺序不符、额外 Trainer 或训练调用均无法发布结果。[样本身份](IDENTITY.md) · [loss 采集](BASE.md)

操作者需要为原生 experiment 提供本次独占的新输出目录及清理路径。核对的是 Trainer 实际输出目录，包含原生按 experiment name 派生的子目录。入口可在 Trainer 构造前写配置和处理器文件。窗口在训练前拒绝已有 checkpoint、已有 `trainer_state.json`、显式恢复路径和非零训练进度。原生 `resume_from_checkpoint=True` 在查明没有 checkpoint 后按 fresh 传递 `None`。原生保存和收尾保持有效，包括训练后的最终模型保存。窗口不会清理输出。

只有整个 `with` 正常退出后才能读取 `window.records`，其内容是完整的 `StepObservation` 元组。`window.training_args` 是本次原生 Trainer 的实际参数，`window.sample_context` 来自实际训练数据集和 Trainer。窗口要求 `SamplePlan.num_workers`，在调用原生训练前核对 Trainer 参数，并再次核对实际 DataLoader 的 worker 数。手工构造计划时，从批准的采样配置填入该值。调用方还需将窗口返回的参数和上下文与其余批准输入核对。

## 全窗吞吐日志

整个实验正常返回且观测窗口核对成功后，stdout 输出一条以 `GR00T_WINDOW_THROUGHPUT ` 开头的 JSON 日志。它使用原生 `TrainOutput.metrics["train_runtime"]`，沿用 Trainer 汇总日志的训练耗时口径。从完成的 records 数步，并逐步合计实际消费的样本 ID。Trainer 的两项汇总速率 `train_steps_per_second` 和 `train_samples_per_second` 在 Transformers 4.57.3 提前停止时仍以计划训练量为分子，本日志忽略这两个字段，原生返回对象和指标保持原样。

算例采用计划 10,000 步、实际完成 2 步、每步消费 32 个样本。假设原生耗时为 2 秒，得到 64 个样本、32 样本/s 和 1 步/s。

```text
GR00T_WINDOW_THROUGHPUT {"completed_steps":2,"consumed_samples":64,"runtime_seconds":2.0,"steps_per_second":1.0,"samples_per_second":32.0}
```

耗时缺失、非有限或非正，或者原生返回的 `global_step` 与记录数不符时，省略该日志。失败和不完整窗口也不输出速率。全窗吞吐无法推算步时中位数。该日志用于诊断，正式性能数据需按各自的验收协议采集。

模块在内存中提供观测记录。当前验证使用本地标准库假 Trainer，覆盖原生式回调、采样 ID 与 loss 组装、恢复拒绝和异常还原。真实训练环境、资产绑定和受保护证据发布仍需按契约验证。[接口与验收协议](../../docs/contracts.md)
