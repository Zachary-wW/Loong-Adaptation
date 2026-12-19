# GR00T N1.7 配方

本配方目前提供单个 LeRobot 数据集的 CPU 元数据预检，以及从 step 0 开始的单 rank 原生样本顺序计划。BASE 和 TARGET 训练入口、正式绑定、真实训练消费的样本记录、loss 采集、比较规则和正式验收仍待接入。

## 准备顺序

1. 按[原生配置提取](CONFIG.md)自动导出生效配置。
2. 用导出的 `modality.json` [检查数据集](#检查数据集)。原始相对统计含有 `__fingerprints__` 时，按需生成审查副本。
3. 在独立 CPU 诊断进程中用原生数据工厂构造数据集，再生成[样本顺序计划](SAMPLES.md)。计划给出预期样本 ID，正式采集须核对实际送入 forward 的顺序。

构建原生处理器时，须在独立工作目录中通过操作者提供的只读映射，使 `nvidia/Cosmos-Reason2-2B` 按原生模型名离线解析。原生 `DatasetFactory.build()` 会回写统计缓存，复验时须使用可写的私有元数据副本。

## 检查数据集

从 Loong-Adaptation 仓库根目录执行。将 `DATASET` 指向数据集根目录，将 `MODALITY_JSON` 指向配置提取导出的 `modality.json`。数据集须提供 `meta/info.json`、`meta/modality.json`、`meta/stats.json` 以及相对组所需的 `meta/relative_stats.json`。

```sh
python3 -B recipes/gr00t-n1-7/preflight.py \
  --dataset "$DATASET" --modality-config "$MODALITY_JSON"
```

检查通过时退出 0，并打印相对动作组及其 `[窗口长度, 组宽度]`。窗口取自 action 的 `delta_indices`，组宽度取自模态切片。检查覆盖使用到的平坦 state 和 action 列的统计数组、相对组的参考状态与六个统计字段，以及原生缓存所需的浮点列字段。逐元素检查 `std >= 0`、`min <= max` 和 `q01 <= q99`。

原生相对 EEF 的 `XYZ_ROT6D` 和 `XYZ_ROTVEC` 分别要求动作与参考状态宽度为 9 和 6。相对关节动作使用 `DEFAULT` 格式。齐次矩阵形式的相对 EEF 超出当前检查范围。命令只读 JSON 元数据。输入问题写入标准错误，退出码为 1。

`LeRobotEpisodeLoader.get_dataset_statistics()` 将 `relative_stats.json` 原样交给合并逻辑。原生 `merge_statistics()` 把每个顶层键当作统计组并读取 `mean`。`__fingerprints__` 因此会触发 `KeyError('mean')`。

## 生成审查副本

将 `DERIVED_DIR` 指向数据集之外尚不存在的目录，父目录须已存在。预检比较输出父目录及其祖先与数据集根目录的文件系统身份，可识别符号链接和大小写别名。

```sh
python3 -B recipes/gr00t-n1-7/preflight.py \
  --dataset "$DATASET" --modality-config "$MODALITY_JSON" \
  --derive-relative-stats "$DERIVED_DIR"
```

统计通过检查且含有 `__fingerprints__` 时，命令生成 `relative_stats.json` 和 `provenance.json`。派生统计保留各组的数值及组内附加字段。旁车记录移出的指纹元数据、四个数据文件和配置文件的路径与 SHA-256，以及派生文件的 SHA-256。遇到未知顶层键、无效统计或已存在的输出路径时拒绝派生。原件仅作读取，审查副本需要由任务所有者复核后另行绑定。

## 本地 CPU 验证

```sh
python3 -B -m unittest discover -s recipes/gr00t-n1-7/tests -v
./scripts/test.sh all
```

夹具覆盖统计预检、派生文件和样本顺序计划。CPU 诊断结果不构成正式训练证据。
