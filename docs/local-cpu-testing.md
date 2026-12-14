# 本地 CPU 测试

这份指南用于在开发机或 CI 中验证当前源码。测试不会启动真实 GPU、Agent 或 TARGET 训练，也不产生正式验收。

## 环境

- Python 3.10 或更新版本。
- `requirements.txt` 中的依赖。
- 运行 Clawo HTTP 集成测试时使用 Node.js 22 和 `@enderfga/claw-orchestrator@8.6.0`。
- 运行 Linux namespace 测试时使用 operator 提供的 bubblewrap 和 `/usr/bin` 系统 Python。

从仓库根目录安装依赖。

```sh
python3 -m pip install -r requirements.txt
```

可选的 Clawo 包路径：

```sh
export WORKFLOW_CLAWO_PACKAGE=/path/to/node_modules/@enderfga/claw-orchestrator
```

使用固定版本。未设置时，依赖 Clawo HTTP 服务的测试会跳过。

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

Clawo HTTP 集成测试：

```sh
WORKFLOW_CLAWO_PACKAGE="$WORKFLOW_CLAWO_PACKAGE" \
  ./scripts/test.sh all
```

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
| `tests/workflow` | Clawo HTTP、候选快照、修复分流、Final、作业恢复和取消 |
| `tests/integration` | Goal、Delivery、边界、原生 Goal 契约和回执重放 |
| `recipes/*/tests` | 各模型包的 CPU 样本、绑定、采集和启动夹具 |

边界测试会读取当前 recipe 目录和任务模板，动态检查公共模块是否导入 recipe 或写死模型名。公共模块包括 `task/`、`judge/`、`goal/workflow/`、`goal/` 和 `scripts/delivery/`。

## 常用单组命令

```sh
python3 -B -m unittest discover -s tests/task -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/judge -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/workflow -t . -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/integration -t . -p 'test_*.py' -v
```

Recipe 测试由脚本按目录发现。需要单独调试某个文件时，先进入对应测试目录，或使用 `unittest` 的 `discover -s`，不要把 recipe 名写成公共脚本默认值。

## CPU Goal 与 Workflow

默认测试不调用 Agent 模型。需要验证 SLA、路由和受保护回执时，运行：

- [原生 CPU Goal](../goal/workflow/README.md#run-the-native-cpu-goal)
- [两阶段 CPU 训练](../goal/workflow/README.md#run-both-training-skills-on-cpu)

两条路径都只产生 `local_fixture` 回执。它们不验证领域 Skill 的实际正确性，也不证明真实 provider、sandbox、scheduler 或 GPU 环境可用。

模型案例需要真实配置和挂载资产时，按照对应 recipe 的 CPU 说明运行。GigaBrain 0.7 的入口见 [GigaBrain 案例](../recipes/giga-brain07/README.md)。

## 故障排查

| 现象 | 处理 |
| --- | --- |
| Clawo HTTP 用例跳过 | 设置 `WORKFLOW_CLAWO_PACKAGE` |
| Clawo 版本不符 | 使用固定 8.6.0 包并核对摘要 |
| 端口绑定失败 | 检查回环网络和本机防火墙 |
| 找不到模块 | 从仓库根目录运行，或进入对应测试目录 |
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
