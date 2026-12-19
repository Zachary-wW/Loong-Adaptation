# 导出 GR00T N1.7 原生 BASE 产物

在 [原生观测窗口](BASE.md) 成功结束后，传入已解析的冻结契约、实际的 `trainer.args`、完整 `capture.records`，以及操作者在本次运行中独立核验得到的全部资产摘要。将配方目录加入 Python 导入路径。输出目录由 Task runner 预先创建。

```python
from native_evidence import infer_training, write_native_evidence

actual_training = infer_training(trainer.args, capture.records)
write_native_evidence(
    attempt_dir,
    contract=frozen_contract,
    training_args=trainer.args,
    records=capture.records,
    observed_assets=verified_asset_sha256,
)
```

`verified_asset_sha256` 是资产名称到小写 SHA-256 的映射。名称和摘要必须与冻结的 `assets` 全量匹配。产物中的摘要取自该映射。任务须声明 `total_loss` 为唯一必需指标，其他可选指标可以留空。

`infer_training` 返回用于联合核对的训练映射。适用范围是从 step 0 开始、单 rank、梯度累积 1 且每步恰好一个完整 batch。固定字段形状如下。

| 字段 | 实际来源 |
| --- | --- |
| `seed`、`precision`、`micro_batch_size`、`world_size`、`gradient_accumulation_steps` | 原生 Trainer 参数。精度取 `bf16` 和 `fp16` 标志，每设备 batch 与 Trainer batch 须一致。 |
| `optimizer.name` | 原生 `adamw_torch`。 |
| `optimizer.config` | `learning_rate`、`weight_decay`、`betas`、`eps` 和 `max_grad_norm`。 |
| `scheduler.name` | 原生 `cosine`。 |
| `scheduler.config` | 调度总长 `max_steps`、原始 `warmup_ratio`、由 `args.get_warmup_steps(args.max_steps)` 解析的生效 `warmup_steps`，以及原生默认 `num_cycles=0.5`。 |
| `step_unit`、`start_step`、`steps` | 已完成的全局 optimizer step。窗口长度 `steps` 取观测条数。 |
| `sample_ids_by_rank` | 按实际 step 和批内顺序展平的 rank 0 样本 ID。 |

此接口对应原生 optimizer 和 scheduler 的构建路径。自定义 optimizer 参数、DeepSpeed、FSDP 和自定义 scheduler kwargs 超出该 profile。用回调结束短窗口时，保留原生 Trainer `max_steps` 和 warmup 设置。

写入前，命令核对连续且完整的 step、每批 ID 数量、整个样本顺序、冻结参数和资产摘要。在梯度累积为 1 的原生路径中，每步的 `compute_loss` 与 `total_loss` 都必须是有限浮点标量，且数值精确相等。`metrics.jsonl` 的 `total_loss` 取 `StepObservation.total_loss`，即原生 `accelerator.backward` 的实参。完成后，`effective.json` 记录实际训练配置与资产摘要，`samples.json` 记录同次实际消费的样本顺序。

写入先在输出目录内暂存，最终文件以独占方式发布。目标已存在或发布失败时回滚本次创建的产物，保留 runner 日志和已有文件。Task runner 在观测入口成功退出后独立核验这些原始产物。
