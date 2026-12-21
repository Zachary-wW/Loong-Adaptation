# 从 GR00T 配置导出生成样本计划

使用生成本次配置导出的原生 Python 环境，在仓库根目录执行。参数中的配置目录由 [prepare_config](CONFIG.md) 生成，数据集路径须指向导出时绑定的同一份数据。输出文件的父目录须已存在，输出文件须为新路径。

```sh
"$GR00T_PYTHON" -I -B recipes/gr00t-n1-7/plan_samples.py \
  --config "$CONFIG_DIR" --dataset "$DATASET" \
  --steps "$STEPS" --output "$SAMPLE_PLAN"
```

如果原始相对统计含 `__fingerprints__`，另传 `--derived-stats "$DERIVED_STATS"`。该参数接受预检生成的目录，[临时数据集视图](DATASET.md)会核对旁车与原始统计。使用绑定的不可变上游、配置和数据输入。采样从全局 step 0 开始，支持单 rank、单 LeRobot 数据集、AdamW、梯度累积 1 和原生 `fork` worker。`--steps` 必须落在导出的正整数 `max_steps` 内。已有训练 checkpoint 或根目录 Trainer 状态会被拒绝。导出的 `start_from_checkpoint` 只标识 BASE 权重来源。

## 来源与采样路径

CLI 先核对配置来源中的路径和文件摘要、固定上游入口摘要以及整个 `gr00t` Python 源文件集合，当前固定在 Isaac-GR00T `23ace64f17aa5015259b8609d371eb61a357c776`。运行环境的已记录包版本必须一致。旧格式导出可直接使用，记录的 argv 只作为数据读取。固定 SO100 模态还核对其规范化 JSON 摘要。配置和模态需要通过原生结构重建、校验和规范化对照。

命令不执行 shell launcher、Python launcher 或导出指向的模态源代码。私有代码视图只放入原生配置、数据代码和 Trainer 的 DataLoader 所需源文件，实验入口和模型实现不进入视图。调用原生 `DatasetFactory.build` 前从私有 dataset view 移除 Parquet 和视频目录链接。工厂以统计接收替身完成元数据初始化，统计回写只发生在临时副本。之后用[原生采样接口](SAMPLES.md)读取有序 ID，沿用其调度、分片洗牌和实际 worker 数。

采样进程隐藏 GPU，禁用在线模式、外部进程启动和权重加载，保留原生 DataLoader 所需的本地 fork。操作者仍负责底层命名空间及挂载隔离。运行结束后回收私有代码和数据视图，原始数据和配置不被改写。

## 计划文件

计划仅在采样与完整性检查成功后以新文件发布。内容包括 `start_step`、`steps`、有序 `sample_ids_by_rank`、样本摘要、`sample_context`、配置文件和源代码摘要，以及原始和实际使用的元数据摘要。上下文的 `dataset_path` 写回已绑定的数据集路径，临时视图路径不随计划传播。合并至训练入口前，应把这个上下文与实际 Trainer 生效设置核对。

本地回归使用合成数据和标准库夹具。计划用实际元数据计算期望顺序，正式训练的样本消费证据仍由[训练窗口](WINDOW.md)从真实批次取得。
