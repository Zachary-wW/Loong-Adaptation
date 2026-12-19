# GR00T N1.7 原生 BASE 观测接口

接口针对 Isaac-GR00T \`23ace64f17aa5015259b8609d371eb61a357c776\` 的 \`Gr00tTrainer\` 和 Transformers 4.57.3 的训练调用边界。适用范围为单 rank、至多一张 Trainer 可见 GPU、梯度累积 1、从 step 0 开始，且一次 optimizer 更新消费一个 batch。训练窗口由本次 [样本计划](SAMPLES.md) 的批次数限定。

## 接入现有训练入口

入口先按 [原生配置](CONFIG.md) 构造 Trainer 和本次对应的 \`SamplePlan\`，把配方目录加入 Python 导入路径。实际 collator 须把来自样本提取的有序 ID 放在 batch 最外层的 \`_loong_sample_ids\` 字段。调用方注入 \`split_batch(batch)\`，返回去掉该字段的原生 batch 和 \`tuple[str, ...]\`，并保持输入 batch 不变。采集器核对返回 ID 与原 batch 的元数据，再调用 \`plan.verify_step\`。缺失的 ID 会阻断采集。

\`\`\`python
from native_capture import capture_native

with capture_native(trainer, plan, split_batch=split_batch) as capture:
    trainer.train(resume_from_checkpoint=False)

records = capture.records
\`\`\`

示例中的 \`split_batch\` 由入口注入。真实样本 ID 的提取、collator 旁路字段和训练入口接线由独立集成提供。本模块不导入 \`sample_identity.py\`。训练时应保留该字段直到 \`training_step\`，并沿用原生的 \`remove_unused_columns=False\`。模型收到的是 splitter 返回的原生 batch。

## 观测语义

- \`compute_loss\` 对应原生 action head 的 \`loss\` 张量。采集器核对 Trainer 返回值和 \`trainer.loss\` 的张量身份，从同次 head 输出的 masked \`action_loss\` 和 \`action_mask\` 按原生 dtype 重算 \`action_loss.sum() / (action_mask.sum() + 1e-6)\`。完整窗口结束后精确核对该标量。合成回归使用含 padding 的非零误差，能识别对全部元素取均值的回归。
- \`total_loss\` 从实际调用 \`accelerator.backward(loss, ...)\` 的实参独立获取，保留原生调用和返回值。在本接口支持的累积 1 路径中，它必须与 \`compute_loss\` 值相等。两个张量可以是不同对象。Accelerator 内部的缩放、实际 backward kernel 和梯度不在观测边界内。
- 原生 \`on_step_end\` 返回且 Accelerator 未报告跳过 optimizer 更新时，该步才计为完成。记录使用更新前的 step 编号。重复调用、跳过更新、缺步、窗口外步和非有限标量都会使完整窗口无法导出。
- 步内只保存脱离计算图的设备标量，重算掩码归约并克隆两个实参快照。退出窗口后才调用 \`item()\`，避免每步新增主机同步。上下文退出时恢复原方法并移除 forward hook，已有回调按原顺序执行，其返回值和异常原样传递。

\`capture.records\` 在全窗口核对成功后可读。可信采集入口可根据这些记录生成 rank 0 的原始产物。

\`\`\`python
sample_ids_by_rank = {"0": [sample for record in records for sample in record.sample_ids]}
metrics_records = [
    {"step": record.step, "rank": 0, "metrics": {"total_loss": record.total_loss}}
    for record in records
]
\`\`\`

这里的 \`total_loss\` 需要由绑定的任务显式声明。模块仅返回内存记录，未接入训练 launcher、\`effective.json\`、Prepare/Freeze 或受保护的证据发布。比较容差由任务提供。当前仅用标准库合成对象测试原生接口形状，实际批次生产、训练入口和受保护产物仍需集成验证。正式回执由独立 Judge 处理。[接口与验收协议](../../docs/contracts.md)
