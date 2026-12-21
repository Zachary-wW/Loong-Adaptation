# 通过 Task runner 执行 GR00T N1.7 BASE

入口针对 Isaac-GR00T `23ace64f17aa5015259b8609d371eb61a357c776`。准备并审查 [配置导出目录](CONFIG.md)、[样本计划](SAMPLES.md) 和 [产物训练字段](EVIDENCE.md)，再将资产和入口绑定进任务。

## 绑定只读输入

由操作者提供三个窄源码目录，并分别列进 `base_paths`。

- `/bound/gr00t` 是本次审查的原生源码根。配置导出的 `upstream_root` 和源文件绝对路径须在运行环境中指向同一位置。
- `/bound/recipe` 仅含本配方入口及其配方模块。使用这个目录作为 BASE 的工作目录。
- `/bound/task-import` 只含同一次审查的 `task` Python 包。这个入口使用 `task/__init__.py`、`task/preflight.py`、`task/runner.py` 和 `task/schema.py`。将这个包的**父目录**绑定到 `PYTHONPATH`。按此布局可让 Task 绑定只覆盖需要的源码，无需挂载整库、用户目录或凭据目录。

以下字段合入任务单。沿用所有者提供的超时和资源设置。

```yaml
base_launch:
  entrypoint: /bound/recipe/launch_native.py
  cwd: /bound/recipe
  args: ["--output-dir", "{output_dir}"]
  env:
    PYTHONPATH: /bound/task-import
  artifacts: []
```

Task runner 使用绑定的 Python 执行 `python -B launch_native.py --output-dir {output_dir}`，并提供指向规范冻结 JSON 的 `MODELADAPTER_CONTRACT`。运行环境预先提供原生依赖。

冻结 `dataset`、`checkpoint`、`tokenizer`、`config` 四个目录资产。这里的 `tokenizer` 是完整的 Cosmos-Reason2-2B 处理器目录，对应 Goal inspection 生成的同名绑定。可另绑 `derived_stats` 供 [私有数据视图](DATASET.md) 校验并安装相对统计。将这些资产和源码设为只读。保留 `checkpoint` 在已审查 argv 中使用的绝对路径。模态 Python 文件须位于绑定的上游根内。

## 执行与产物

入口核对实际资产摘要、已审查 argv、启动脚本与 Python 入口的 SHA-256，以及配置来源。单卡 argv 使用四个独立的路径选项和值，保留原生参数。重复选项、其他 checkpoint、W&B、跳过权重加载、额外数据集和非零起点会被拒绝。

运行时只重定向数据与输出路径。原生模型写入 attempt 内新建的 `native/`，原有 runner 日志留在 attempt 根。私有 cwd 将只读 `tokenizer` 目录呈现为 `nvidia/Cosmos-Reason2-2B`。Hugging Face 使用离线模式和本次私有缓存，数据工厂获得物理复制的元数据。设备挂载、文件权限和网络隔离由操作者的运行环境提供。

有 GPU 的契约只支持单卡。原生 `TrainingArguments` 交给 Trainer 前，入口核对 `device.type == "cuda"` 和 `n_gpu == 1`。零 GPU 的本地夹具保留 CPU 路径。

受检 Python 入口调用原生 `experiment.run`。进入训练前，入口核对重放得到的配置及原生 Trainer 参数，包括精度、seed、batch、累积、AdamW、余弦调度总步数和 warmup。原生调度总步数保持为批准的 `max_steps`，停止窗口由冻结的 rank 0 样本批次数限定。使用生成样本计划的同一份配置导出，入口从该配置读取计划 worker 数并核对 Trainer 与实际 DataLoader。窗口观测和数据视图退出校验都通过后，入口才写入三份 [BASE 原始产物](EVIDENCE.md)。Task runner 在进程退出后核验产物格式、资产与冻结契约，正式验收由独立流程处理。
