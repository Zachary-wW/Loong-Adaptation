# GigaBrain 0.7 在 LoongForge 上的 A2D 训练适配

**2026-12-13 的历史训练通过验收。** 在 8 卡、3 个 optimizer step 内，24 个位置的 loss 差值均满足约定。当前归档可以复核数值，尚不能独立证明补丁对应完整候选，交付状态为 `BLOCKED`。

本文从归档报告摘录训练数据与代码改动。模型资产、原始日志、候选代码和内部路径未随本文发布。[当前配方](../../recipes/giga-brain07/README.md)支持按配置准备单机单卡或多卡任务，使用时需重新冻结并验收。

## 1. 参考资料

| 输入 | 版本或配置 |
| --- | --- |
| 参考代码 | `giga-brain-0@5f450a9`、`giga-train@c849ea5`、`giga-datasets@81004db`、`giga-models@eb8da91` |
| 目标代码 | 以 LoongForge `d117ed9` 为基础，移除已有的 GigaBrain 实现和文档。Agent 生成候选 `9d6b395`，人工 PR #305 仅用于事后对照 |
| 初始权重 | `GigaBrain-0.7-3.5B-Base` |
| 数据与归一化 | AgiBotWorld LeRobot v3 的 `task_327`，`agibot_a2d_norm_stats.json` |
| 分词器 | `paligemma-3b-pt-224` 和 `fast` |
| 训练配置 | `native_a2d_v2.json`，FP32，seed 6666，每卡 1 条，梯度累积 1，全局 batch 8 |

## 2. 适配详情

历史补丁涉及 **22 个文件**，新增 9,370 行，包含迁移的原生实现。下表使用该次运行时的 LoongForge 目录和类名。

| 组件 | LoongForge 中的改动 | 保留的参考行为 |
| --- | --- | --- |
| 注册与启动 | 在 `config_map.py` 中注册 `giga_brain07`，添加模型 YAML 和 A2D 启动脚本 | 通过入口传入原生权重、数据和分词器 |
| 数据与采样 | 复用 `LeRobotV3Dataset`，接入 `GigaBrain07Sampler` | 按原生样本顺序分片。独立 CPU 检查的首个样本为 episode 191、frame 652 |
| 输入变换 | 在 `native_transform.py` 等文件处理图像、状态、动作和组批 | 沿用原生归一化，CPU 检查得到动作张量形状 `[1, 50, 32]` |
| 策略与损失 | 通过 `GigaBrain07Policy` 封装 `native_model.py`，用 `loss.py` 处理损失与掩码 | 保留 PaliGemma 专家模块。未接入 `predict_action` 推理 |
| 训练器 | 复用 `FinetuneTrainer`，在 `training_args.py` 注册 `giga_warmup_cosine` | AdamW，峰值学习率 2.5×10⁻⁵，预热 10 步。本次只覆盖预热期 |

## 3. 对比测试

### 训练数值

原生参考和 LoongForge 各运行一次。以同一 step 和 rank 的 `total_loss` 配对，要求绝对差严格小于 0.01。下表展示每步差值最大的 rank，判定依据是归档原值。

| Step | Rank | 参考代码 | LoongForge | 绝对差 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.52004206 | 0.51820463 | 0.00183743 |
| 1 | 1 | 0.09108428 | 0.09153100 | 0.00044672 |
| 2 | 2 | 0.66729754 | 0.66355800 | **0.00373954** |

![24 个位置的历史绝对差，条长按阈值 0.01 归一化](../assets/gigabrain-loss.svg)

历史 Judge 的 Functional、Data、Numerics、Integrity 和 Final Contract 均为 PASS。样本探针仅覆盖 rank 0，部分样本和生效配置记录来自计划值。其余 rank 的 TARGET loss 来自保留六位小数的日志。[历史证据说明](../validation.md#验证-gigabrain-历史结果)

### 耗时与吞吐

从 BASE 的 `stderr.log` 和 TARGET 的 `train.log` 读取单步耗时，按每步 8 条样本换算全局吞吐。步号从 0 开始，与上表一致。

| Step | 参考耗时 (s) | LoongForge 耗时 (s) | 耗时变化 | 参考吞吐 (样本/s) | LoongForge 吞吐 (样本/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 26.4560 | 26.4436 | −0.05% | 0.302 | 0.303 |
| 1 | 2.8740 | 2.5015 | −12.96% | 2.784 | 3.198 |
| 2 | 1.6550 | 1.6348 | −1.22% | 4.834 | 4.894 |

这三步中 LoongForge 的单步耗时均未增加。首步耗时明显更长，两侧计时范围和预热状态尚未核实，无法推断稳态加速、长训收敛或动作质量。

**重新交付还缺什么？** 需要补齐初始与候选快照、冻结输入，核对补丁与候选的一致性，并处理机器路径和越出授权范围的改动。当前验收仍为 `NOT_PROVEN`。参阅[交付工具说明](../../scripts/delivery/README.md)。
