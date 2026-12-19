# GR00T N1.7 输入预检

本配方目前覆盖单个 LeRobot 数据集的 CPU 元数据预检。还缺 BASE 和 TARGET 训练入口、正式绑定、样本与 loss 采集、比较规则及训练验收证据。

## 导出生效的模态配置

在准备好的 Isaac-GR00T `23ace64f17aa5015259b8609d371eb61a357c776` 和对应原生 Python 环境中导出 JSON。下面是 SO100 的原生配置。将 `GR00T_ROOT`、`GR00T_PYTHON` 和新文件 `MODALITY_JSON` 指向本次输入及审查目录。其他 embodiment 使用训练实际注册的配置和标签。

```sh
(
  cd "$GR00T_ROOT"
  PYTHONPATH="$PWD:$PWD/examples/SO100" "$GR00T_PYTHON" -B - "$MODALITY_JSON" <<'PY'
import json
import sys
from dataclasses import asdict

import so100_config
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag

config = MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value]
with open(sys.argv[1], "x", encoding="utf-8") as output:
    json.dump({name: asdict(value) for name, value in config.items()},
              output, default=lambda enum: enum.name, indent=2)
PY
)
```

原生训练路径是 `examples/finetune.sh` 调用 `gr00t/experiment/launch_finetune.py`。启动器设置 `use_relative_action=True`。SO100 的机械臂使用相对动作，夹爪使用绝对动作。数据集应提供同次原生配置所用的 `meta/modality.json`，以及 `meta/info.json`、`meta/stats.json` 和相对组所需的 `meta/relative_stats.json`。

## 检查数据集

从 Loong-Adaptation 仓库根目录执行。将 `DATASET` 指向数据集根目录。

```sh
python3 -B recipes/gr00t-n1-7/preflight.py \
  --dataset "$DATASET" --modality-config "$MODALITY_JSON"
```

检查通过时退出 0，并打印相对动作组及其 `[窗口长度, 组宽度]`。窗口取自 action 的 `delta_indices`，组宽度取自模态切片。检查覆盖使用到的平坦 state 和 action 列的统计数组、相对组的参考状态与六个统计字段，以及原生缓存所需的浮点列字段。逐元素检查 `std >= 0`、`min <= max` 和 `q01 <= q99`。

原生相对 EEF 的 `XYZ_ROT6D` 和 `XYZ_ROTVEC` 分别要求动作与参考状态宽度为 9 和 6。相对关节动作使用 `DEFAULT` 格式。齐次矩阵形式的相对 EEF 超出当前检查范围。命令只读 JSON 元数据。输入问题写入标准错误，退出码为 1。

`LeRobotEpisodeLoader.get_dataset_statistics()` 将 `relative_stats.json` 原样交给合并逻辑。原生 `merge_statistics()` 把每个顶层键当作统计组并读取 `mean`。SO100 原件里的 `__fingerprints__` 因此触发 `KeyError('mean')`。原生 `DatasetFactory.build()` 会调用可能回写统计缓存的生成器。使用原生工厂复验时，请准备独立的元数据副本。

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

夹具覆盖原样指纹的故障诊断、输入拒绝条件、派生路径、精确十进制数值和来源校验。测试结果限于 CPU 元数据预检。
