# 准备 GR00T N1.7 单卡训练配置

在 Loong-Adaptation 仓库根目录运行。使用已准备好的原生 Python 环境和可信 Isaac-GR00T 源码。命令支持 `23ace64f17aa5015259b8609d371eb61a357c776` 的 `examples/finetune.sh` 与 `gr00t/experiment/launch_finetune.py`。两个入口按内容核对 SHA-256。Pod 的 `/bin/bash` 应为 4.4 或更新版本。macOS 自带的 Bash 3.2 会在脚本启用 `set -u` 后展开空数组时报错。

为 Pod 设置 `GR00T_PYTHON`、`GR00T_ROOT`、`BASE_MODEL`、`DATASET`、`TRAIN_OUTPUT` 和 `CONFIG_DIR`。资产路径和训练输出路径建议使用绝对路径。相对资产路径和相对模态路径以 `GR00T_ROOT` 为基准。示例使用上游的可信 SO100 配置和该文件注册的 embodiment。

```sh
"$GR00T_PYTHON" -I -B recipes/gr00t-n1-7/prepare_config.py \
  --upstream-root "$GR00T_ROOT" \
  --modality-config examples/SO100/so100_config.py \
  --embodiment-tag NEW_EMBODIMENT \
  --base-model-path "$BASE_MODEL" --dataset-path "$DATASET" \
  --training-output-dir "$TRAIN_OUTPUT" --output "$CONFIG_DIR"

python3 -B recipes/gr00t-n1-7/preflight.py \
  --dataset "$DATASET" --modality-config "$CONFIG_DIR/modality.json"
```

`TRAIN_OUTPUT` 作为训练参数记录。配置写入 `CONFIG_DIR`，其父目录须已存在。命令拒绝复用已有导出路径，并按文件身份检查上游、已有数据目录和已有权重目录，覆盖符号链接和大小写别名。模态文件必须是可导入的可信 Python 文件，并为所选 embodiment 注册配置。

使用 `--set NAME=VALUE` 显式覆盖脚本的环境默认值。支持 `SAVE_STEPS`、`MAX_STEPS`、`DATALOADER_NUM_WORKERS`、`GLOBAL_BATCH_SIZE`、`SHARD_SIZE`、`NUM_SHARDS_PER_EPOCH` 和 `EPISODE_SAMPLING_RATE`。原生入口的额外参数放在 `--` 后，例如 `-- --gradient_accumulation_steps 2`。传给同一选项的参数按原生 Tyro 规则解析。必填输入、单卡和 W&B 设置由准备命令固定。训练调度器和优化器取原生配置。

导出目录包含三个文件。

- `modality.json` 保存原生 `Config.validate()` 后选定的模态配置，可直接传给预检。
- `config.json` 保存训练、数据和模型配置。摘要按此版本的 Trainer 入口计算每卡 batch 和累积后的有效 batch。
- `provenance.json` 保存实际入口 argv、同次必填输入下的脚本默认 argv、原生 CLI 默认值与生效值、显式覆盖来源、配置 dataclass 默认值、入口、已加载的 `gr00t` 源码和指定模态文件的摘要，以及 Python 包版本。

命令只把摘要匹配的上游 Bash 字节传给 Bash。它在单卡分支截获 `exec python` 的参数，随后用同一 Python 环境执行受检原生入口，把 `experiment.run` 替换为仅校验和采集配置的函数。配置进程隐藏 CUDA 和 HIP 设备，禁用 W&B、Hugging Face 在线模式和 Albumentations 版本查询。Python 审计钩子拒绝连接、名称解析和进程启动。urllib3 的 IPv6 loopback 探测收到 `EAFNOSUPPORT`，不会绑定端口。原生依赖和模态文件仍属于可信代码。Pod 侧负责设备挂载和原生扩展的网络隔离。导出值对应加载权重、数据工厂和 Trainer 初始化之前。
