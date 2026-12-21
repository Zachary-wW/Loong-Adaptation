# GR00T N1.7 样本计划

采样计划适用于新运行的 rank 0、单 rank、单 LeRobot 数据集、`adamw_torch`、梯度累积 1 和 `fork` worker。每个全局 optimizer step 消耗一个完整的训练 batch。4 worker 和 0 worker 的首批可以相同，后续批次会受 worker 的分片分配影响。必须使用完整窗口和训练实际 worker 数。

## 构造计划

把配方目录加入 Python 导入路径。在独立的 CPU 诊断进程中先用本次原生配置构造一个尚未迭代的 `ShardedMixtureDataset`。调用方负责准备及绑定原生版本、环境、数据和生效配置。该接口不启动训练或解析配置。

```python
from sample_order import SampleContext, collect_sample_plan

context = SampleContext(
    dataset_path=approved_dataset_path,
    embodiment="new_embodiment",
    seed=42,
    micro_batch_size=32,
    num_workers=4,
    shard_size=1024,
    episode_sampling_rate=0.1,
    num_shards_per_epoch=100_000,
    action_delta_indices=tuple(range(16)),
    allow_padding=False,
)
plan = collect_sample_plan(
    native_mixture,
    context=context,
    training_args=effective_training_args,
    train_batch_size=effective_train_batch_size,
    multiprocessing_context=effective_multiprocessing_context,
    global_step=effective_global_step,
    resume_from_checkpoint=resolved_resume_checkpoint,
    steps=requested_steps,
)
samples = plan.sample_ids_by_rank
```

`context` 取批准的采样参数。示例值对应 SO100 单卡默认设置。`training_args` 提供原生 Trainer 实际生效的 `seed`、`per_device_train_batch_size`、`dataloader_num_workers`、`gradient_accumulation_steps`、`optim` 和 `remove_unused_columns`，最后一项须为 `False`。`train_batch_size` 提供 Trainer 实际使用的每 rank batch 大小，对应原生 `_train_batch_size`。单 rank、累积 1 时它等于全局 batch 大小。`global_step` 必须为 0。调用方应先解析自动恢复选项，确认无恢复 checkpoint 后传 `None` 或 `False`。`steps` 为外部指定的正整数，窗口从 step 0 开始。

模块校验已构造的数据集和实际 Trainer 设置，随后再次核对原生方法返回的 DataLoader 参数。实际 worker 数必须等于计划中的正整数。发生 0 worker 回退、无序 DataLoader、恢复、参数漂移、非法 ID、短批或提前耗尽时，调用会报错，且不会返回部分计划。

模块仅在浅拷贝的 dataset 实例上替换轨迹读取和特征处理，保留原生 `get_shard`、分片调度、worker 分配、分片内洗牌和 PyTorch batching。原生 `get_train_dataloader` 使用只保留 ID 顺序的 collator，并关闭 pinned memory。模块与 Isaac-GR00T `23ace64f17aa5015259b8609d371eb61a357c776` 的入口和 `ShardedMixtureDataset` 接口对接。本地回归使用标准库合成夹具。

## 计划格式和真实消费核验

`sample_ids_by_rank` 是 rank 字符串到扁平 ID 数组的映射。例如两个 step、每批两个样本时，格式如下。

```json
{"0":["episode:7:frame:0","episode:7:frame:1","episode:19:frame:5","episode:19:frame:2"]}
```

`episode_index` 来自实际读取的 LeRobot 元数据。`frame_index` 是该轨迹内从零开始的窗口起点。按 DataLoader 批次顺序、再按批内顺序展平，保留重复 ID。`plan.ids_for_step(step)` 返回该步的有序 ID。序列化后可用 `offset = step * micro_batch_size` 在 `samples["0"]` 中取同一段。

正式采集需要在真实样本提取处取得 episode ID 和窗口起点，使用 `format_sample_id(episode_index, frame_index)` 生成 ID。让这些 ID 随同实际特征经过 collator。若 collator 重排样本，ID 应按同一顺序重排。将 ID 旁路字段移出模型输入，用最终送入 forward 的样本顺序做核验。

```python
# global_step 是本次 optimizer 更新前的真实 step，从 0 开始。
plan.verify_step(global_step, actual_batch_ids)
```

核验失败时停止该次采集。每次 optimizer 更新成功后记录该步的真实 ID。采集结束时检查所有请求的 step 恰好各完成一次，并按步展平写入 rank 0。计划的 ID 来自替代特征载荷的诊断，只能作为期望顺序。正式样本证据必须来自真实消费记录。
