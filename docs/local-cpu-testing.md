# 本地 CPU 测试

这份指南用于在开发机或 CI 中验证当前源码。测试不会启动真实 GPU、Agent 或 TARGET 训练，也不产生正式验收。

## 环境

- Python 3.10 或更新版本。
- `requirements.txt` 中的依赖。
- 运行 Clawo Runner 集成测试时使用 Node.js 22 和 `@enderfga/claw-orchestrator@8.6.0`。
- 运行 Linux namespace 测试时使用 operator 提供的 bubblewrap 和 `/usr/bin` 系统 Python。

从仓库根目录安装依赖。

```sh
python3 -m pip install -r requirements.txt
```

可选的 Clawo 包路径见 [Workflow 安装与校验说明](../goal/workflow/README.md#reproduce-the-cpu-checks)。该示例使用已填充的 npm 缓存。首次联网安装可移除两处 `--offline`，保留归档摘要校验。安装完成后导出实际路径。

```sh
export WORKFLOW_CLAWO_PACKAGE=/path/to/node_modules/@enderfga/claw-orchestrator
```

使用固定版本。未设置时，依赖 Clawo 运行时的测试会跳过。

## 运行测试

核心测试从 `tests/` 递归发现，使用共享 CPU 夹具，不依赖任何模型 recipe。新增测试文件使用 `test_*.py` 命名，新增测试子包需包含 `__init__.py`。

```sh
./scripts/test.sh core
```

完整测试先运行核心检查，再自动发现并运行 `recipes/*/tests/`。

```sh
./scripts/test.sh all
```

新增或删除 recipe 不需要修改 `scripts/test.sh`。每个 recipe 的测试目录使用独立发现调用，测试模块名不会跨 recipe 冲突。

Clawo Runner 集成测试：

```sh
WORKFLOW_CLAWO_PACKAGE="$WORKFLOW_CLAWO_PACKAGE" \
  ./scripts/test.sh all
```

设置包路径后，脚本先运行原生 Goal 对照探针。日志中 `without-steer` 预期为 `failed`，因为已结束的 Goal 没有收到回修指令。`with-steer` 应为 `completed` 并产生两次目标下发。探针通过后再运行 Python 测试。

分阶段 Workflow 无需启动 `clawo serve`。CPU 测试会拒绝 Runner 通过 Node 监听 TCP 端口。只复查启动、退出、恢复和取消时，可以从仓库根目录运行以下命令，保留上面的包路径变量。

```sh
python3 -B -m unittest -v \
  tests.workflow.test_workflow.WorkflowTests.test_start_status_final_and_protected_paths \
  tests.workflow.test_workflow.WorkflowTests.test_graceful_shutdown_allows_resume_or_detached_cancel \
  tests.workflow.test_workflow.WorkflowTests.test_cancel_and_offline_state_without_live_dispatch \
  tests.workflow.test_workflow.WorkflowLocalTests.test_owner_exit_after_connect_only_retries_offline_reads
```

在有 `lsof` 的机器上，可用 `lsof -nP -p "$RUNNER_PID"` 查看运行中进程的描述符。应能看到 `runner.sock`，没有 TCP 监听端口。任务结束后检查 socket 已消失，再用 `python3 -m goal.workflow status` 核对当前证据。详见[内核接入与验证](design/clawo-embedded.md)。

Linux namespace 测试：

```sh
MODELADAPTER_TEST_BWRAP=/absolute/path/to/bwrap \
  ./scripts/test.sh all
```

不设置这两个变量时，对应测试跳过。跳过结果不能当作通过。

## 覆盖范围

| 测试组 | 主要覆盖 |
| --- | --- |
| `tests/task` | Schema、路径、Preflight、Freeze、BASE 失败、TARGET 记录 |
| `tests/judge` | Functional、Data、Numerics、Integrity、回执、过期和 CPU 隔离 |
| `tests/workflow` | Clawo Runner、候选快照、修复分流、Final、作业恢复和取消 |
| `tests/integration` | Goal、Delivery、边界、原生 Goal 契约和回执重放 |
| `recipes/*/tests` | 各模型包的 CPU 样本、绑定、采集和启动夹具 |

边界测试会读取当前 recipe 目录和任务模板，动态检查公共模块是否导入 recipe 或写死模型名。扫描范围包括 `task/`、`judge/`、`goal/`、`scripts/` 和 `tests/` 下的 Python 文件。

## 常用单组命令

```sh
python3 -B -m unittest discover -s tests/task -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/judge -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/workflow -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/integration -t . -p 'test_*.py' -v
```

Recipe 测试由脚本按目录发现。需要单独调试某个文件时，从仓库根目录使用 `unittest` 的 `discover -s`，不要把 recipe 名写成公共脚本默认值。

## CPU Goal 与 Workflow

自动化回归使用夹具替代 Agent。以下手动示例需要配置实际 Agent 引擎，用于观察原生 Goal、阶段路由和受保护回执。

- [原生 CPU Goal](../goal/workflow/README.md#run-the-native-cpu-goal)
- [两阶段 CPU 训练](../goal/workflow/README.md#run-both-training-skills-on-cpu)

两条路径都只产生 `local_fixture` 回执，不能证明实际模型迁移、生产隔离、调度或 GPU 环境满足正式验收要求。

模型案例需要真实配置和挂载资产时，按照对应 recipe 的 CPU 说明运行。GigaBrain 0.7 的入口见 [GigaBrain 案例](../recipes/giga-brain07/README.md)。

## 故障排查

| 现象 | 处理 |
| --- | --- |
| Clawo Runner 用例跳过 | 设置 `WORKFLOW_CLAWO_PACKAGE` |
| Clawo 版本不符 | 使用固定 8.6.0 包并核对摘要 |
| 端口绑定失败 | 检查回环网络和本机防火墙 |
| 找不到模块 | 从仓库根目录运行，核对依赖和测试包路径 |
| 输出目录已存在 | 使用新的运行目录，不覆盖已有 freeze 或证据 |
| Python 模块缺失 | 重新安装 `requirements.txt` |
| 容器中的模拟 `nvidia-smi` 超时 | 清除容器的 `BASH_ENV` 和 `ENV` 注入后再运行 |
| Bubblewrap 用例跳过 | 设置 `MODELADAPTER_TEST_BWRAP` 为可信绝对路径 |

## 证据边界

CPU 测试证明当前源码在夹具中的行为。它们不证明：

- GPU 设备、驱动、显存和网络可用。
- 镜像、挂载资产和真实数据可以读取。
- BASE 已冻结或 TARGET 可以完成训练。
- TARGET 与 BASE 数值等价。
- 生产候选隔离、身份、调度和资源回收已经接通。

正式结论必须来自批准环境中的真实运行、受保护 TARGET 证据和 Judge 当前回执。报告测试结果时同时记录源码提交、操作系统、Python 与 Node.js 版本、可选依赖摘要、跳过项和输出目录。
