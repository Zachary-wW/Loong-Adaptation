# 捕获 GR00T N1.7 实际批次的样本 ID

适用于 Isaac-GR00T `23ace64f17aa5015259b8609d371eb61a357c776` 的单 LeRobot 数据集训练路径。完成原生 dataset 和 processor 初始化后，在创建训练 DataLoader 和启动 worker 前装配。将配方目录加入 Python 导入路径。

```python
from sample_identity import split_batch, with_sample_identity

train_dataset, train_collator = with_sample_identity(native_train_dataset, native_collator)
```

构造训练 Trainer 时，将这两个对象传给 `train_dataset` 和 `data_collator`，沿用原生 `get_train_dataloader`。训练使用原生配置中的 `remove_unused_columns=False`，支持 0 worker 和 `fork` worker。评估路径使用原生 collator。

装配为 mixture 和单步 dataset 创建同类型浅拷贝，保留原生分片、worker 调度和分片内洗牌。实际 `episode_loader[position]` 返回轨迹后，通过同一位置的 `episodes_metadata` 读取 `episode_index`。实际 `get_datapoint(episode_data, step_index)` 提供轨迹内的窗口起点。配方使用这两个索引调用 `sample_order.format_sample_id`，将 ID 随特征一起传递。原生处理器接收原轨迹和 step，原生 collator 按收到的顺序处理原特征一次。配方在批次最外层写入 `_loong_sample_ids`，保留原生 batch 类型和 `inputs`。同一 ID 可在原生抽样中重复出现。

在训练步的入口拆出并校验实际 ID，再把原生 batch 交给 Trainer。例如用本次任务的样本计划检查单 batch 对应单 optimizer step 的训练窗口。

```python
class IdentityTrainer(Gr00tTrainer):
    def training_step(self, model, inputs, *args, **kwargs):
        native_batch, observed_ids = split_batch(inputs)
        plan.verify_step(self.state.global_step, observed_ids)
        return super().training_step(model, native_batch, *args, **kwargs)
```

`split_batch` 返回去掉旁路字段的浅拷贝和有序的 `tuple[str, ...]`，原批次保持完整。计划只参与比对。训练处理或 collator 抛出异常时，原始 dataset 和 collator 的绑定保持完整。Trainer 和 DataLoader 按原生路径管理 worker 和分片的生命周期。
