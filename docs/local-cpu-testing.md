# 本地 CPU 测试

这份指南用于在本地 Mac 或 Linux 开发机上验证当前代码。它不启动 GPU，也不产生正式验收证据。

## 环境

使用 Python 3.10 或更新版本和 `requirements.txt` 中的依赖。Clawo HTTP 测试需要 Node.js 22 和固定的 Clawo 8.6.0 包。Linux namespace 测试还需要 operator 提供的 bubblewrap 和 `/usr/bin` 下的系统 Python。

## 安装

从仓库根目录执行：

```sh
python3 -m pip install -r requirements.txt
```

准备 Clawo 包。已有固定包时直接设置路径：

```sh
export WORKFLOW_CLAWO_PACKAGE=/path/to/node_modules/@enderfga/claw-orchestrator
```

没有现成包时，按 [Workflow 文档](../workflow/README.md) 的离线校验命令安装。正式测试应使用固定 8.6.0 包，不要换成未固定的最新版本。

## 运行全部测试

```sh
WORKFLOW_CLAWO_PACKAGE="$WORKFLOW_CLAWO_PACKAGE" ./scripts/test.sh all
```

脚本从仓库根目录运行核心测试和可选的 GigaBrain 任务包测试。`core` 模式不依赖 `recipes/giga-brain07`，`all` 模式包含该任务包。

核心测试的运行命令：

```sh
./scripts/test.sh core
```

| 测试组 | 覆盖内容 |
| --- | --- |
| `task/tests` | Task Schema、Preflight、Freeze、BASE 失败保留、路径和输入校验 |
| `judge/tests` | Functional、Data、Numerics、Integrity、回执重放和 CPU 进程隔离 |
| `workflow/tests` | Clawo HTTP、候选快照、修复分流、Final、夹具作业恢复和取消 |
| `testing/tests` | 任务包边界、原生 Goal 的 Judge 契约和回执重放 |
| `recipes/giga-brain07/tests` | CPU 样本计划、原生采集钩子和任务绑定 |

## 运行单组

```sh
python3 -B -m unittest discover -s task/tests -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s judge/tests -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s workflow/tests -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s recipes/giga-brain07/tests -p 'test_*.py' -v
```

Workflow HTTP 测试只在设置 `WORKFLOW_CLAWO_PACKAGE` 时运行。没有设置时，相关用例会跳过。

Linux 上可设置 `MODELADAPTER_TEST_BWRAP` 为可信 bubblewrap 的绝对路径，以验证 CPU TARGET 的挂载和进程隔离以及 Clawo 取消后的子进程清理。不设置时跳过这两项检查。

默认套件不调用 Agent 模型。要验证真实 Goal 修改夹具候选后能调用 Judge，运行[原生 CPU Goal 示例](../workflow/README.md#run-the-native-cpu-goal)。它不验证领域 Skill。

要验证真实 Agent 的领域 Skill 交接和修复，运行[两阶段 CPU 训练](../workflow/README.md#run-both-training-skills-on-cpu)。这条路径也只产生 `local_fixture` 回执。

## GigaBrain CPU 路径

先在准备好的 Docker 或 Linux 环境中准备真实配置和挂载资产。以下命令在环境内从仓库根目录运行，输出写入新的运行目录。

```sh
root="${MODELADAPTER_DOCKER_ROOT:-$PWD}"
artifacts="${MODELADAPTER_ARTIFACTS:-$PWD/artifacts}"
base_python="$root/envs/base/bin/python"
run=$(mktemp -d "${TMPDIR:-/tmp}/giga07-cpu-001.XXXXXX")

"$base_python" -B recipes/giga-brain07/collect_sample_plan.py \
  --schema-version 2 \
  --task "$run/v31-task.yaml" \
  --config "$run/native-config.json" \
  --steps 5 \
  --output "$run/sample-plan.json"

"$base_python" -B recipes/giga-brain07/stage_binding.py \
  --schema-version 2 \
  --task "$run/v31-task.yaml" \
  --config "$run/native-config.json" \
  --steps 5 \
  --base-repetitions 1 \
  --target-repetitions 1 \
  --sample-plan "$run/sample-plan.json" \
  --docker-root "$run/docker-stage" \
  --output "$run/task.yaml"
```

这两步只验证 CPU 样本计划、样本顺序和任务绑定。示例中的 `5`、`1`、`1` 是探针参数，不是正式训练预算。实际窗口和次数必须由任务所有者确认。

绑定完成后，可以在容器中用 Task CLI 检查生成的 `task.yaml`：

```sh
"$base_python" -m task preflight \
  --task "$run/task.yaml" \
  --output "$run/preflight"
```

真实 BASE 会启动原生训练入口，需要 GPU、环境和资产。不要把 CPU 计划结果写成 BASE 冻结结果。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| Workflow HTTP 用例跳过 | 设置 `WORKFLOW_CLAWO_PACKAGE` |
| Clawo 包版本不符 | 使用固定的 8.6.0 包 |
| 端口绑定失败 | 检查本机回环网络和防火墙 |
| 找不到测试模块 | 从仓库根目录运行命令 |
| GigaBrain 绑定失败 | 检查 `native-config.json` 的 `train.max_steps` 和样本窗口是否一致 |
| 路径校验失败 | 使用新的输出目录，不覆盖已有冻结目录 |
| Python 模块缺失 | 重新安装 `requirements.txt` |
| 容器测试中的模拟 `nvidia-smi` 超时 | 若容器用 `BASH_ENV` 注入 shell 初始化，用 `env -u BASH_ENV ./scripts/test.sh all` 运行。此命令不启动真实训练。 |

## 证据边界

这些测试证明当前源码在 CPU 夹具中的行为。它们不证明：

- GPU 设备可用或训练正常
- GigaBrain 真实 BASE 已经冻结
- LoongForge TARGET 与 BASE 数值等价
- 生产调度器、候选隔离或正式回执已经接通

正式结论必须来自对应环境中的真实运行、作业记录和受保护回执。

## 已验证记录

历史基线。2026-12-11 在 macOS arm64、Python 3.13.3、Node.js 22.23.3 和 Clawo 8.6.0 上运行当时的完整 CPU 套件：

- `task/tests`：63 项通过
- `judge/tests`：19 项通过
- `workflow/tests`：20 项通过
- `testing/tests`：3 项通过
- `recipes/giga-brain07/tests`：45 项通过

合计 150 项通过，0 失败，0 跳过。
