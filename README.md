<p align="center">
  <img src="docs/assets/loong-adaptation.svg" width="100%" alt="Loong-Adaptation · 把具身模型的原生训练迁移到 LoongForge">
</p>

<h1 align="center">Loong-Adaptation</h1>

<p align="center">
  <strong>把具身模型接入 LoongForge，逐步、逐卡验证训练结果。</strong>
</p>

<p align="center">
  <a href="https://github.com/Zachary-wW/Loong-Adaptation/actions/workflows/ci.yml"><img src="https://github.com/Zachary-wW/Loong-Adaptation/actions/workflows/ci.yml/badge.svg?branch=main" alt="CPU tests on main"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/github/v/tag/Zachary-wW/Loong-Adaptation?label=version&amp;color=087f76" alt="Latest tag"></a>
  <a href="docs/local-cpu-testing.md"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
  <a href="docs/design/clawo-embedded.md"><img src="https://img.shields.io/badge/Clawo-8.6.0-165870" alt="Clawo 8.6.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-425471" alt="Apache License 2.0"></a>
</p>

<p align="center">
  <a href="#quick-start">快速上手</a> ·
  <a href="#architecture">工作原理</a> ·
  <a href="docs/cases/gigabrain-07.md">适配报告</a> ·
  <a href="docs/onboarding.md">接入新模型</a> ·
  <a href="scripts/rsi/README.md">RSI 实验</a> ·
  <a href="CHANGELOG.md">版本记录</a> ·
  <a href="CONTRIBUTING.md">参与贡献</a>
</p>

给定一套能运行的原生训练代码、权重和数据，Loong-Adaptation 先记录原生训练结果（**BASE**），再由 Codex 在 LoongForge（**TARGET**）中适配模型、数据和训练器。独立的 Judge 对照同一份任务检查候选代码，最后生成可审查的补丁和适配报告。

## GigaBrain 0.7 实例

2026 年 12 月 13 日，GigaBrain 0.7 3.5B 在 A2D 任务上完成了 **8 卡、3 步**的短程训练对比。两侧各跑一次，**24 / 24** 个位置的 `total_loss` 绝对差都小于 0.01。最大差为 **0.00373954**，出现在 step 2、rank 2。

[![历史训练的逐步逐卡 Loss 绝对差，每根条的满刻度为 0.01](docs/assets/gigabrain-loss.svg)](docs/cases/gigabrain-07.md)

[阅读完整案例](docs/cases/gigabrain-07.md) · [查看训练配方](recipes/giga-brain07/README.md) · [了解历史证据的限制](docs/validation.md#验证-gigabrain-历史结果)

> 历史 Judge 验收通过。归档缺少完整快照和部分冻结输入，回放交付为 `BLOCKED`，当前验收为 `NOT_PROVEN`。三步日志只用于观察耗时和吞吐，无法判断稳态性能或模型效果。

<a id="quick-start"></a>

## 快速上手

### 在本地验证报告生成

需要 Git 和 Python 3.10+。下面的测试使用临时 CPU 样例，无需 GPU、模型权重、Codex 账户或 Clawo 服务。

```sh
git clone https://github.com/Zachary-wW/Loong-Adaptation.git
cd Loong-Adaptation
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest tests.integration.test_delivery_replay
```

看到 `OK` 表示报告回放测试通过。测试会清理临时输出。运行 `./scripts/test.sh all` 可检查公共模块和全部模型配方。Clawo 和 Linux 隔离测试需要[额外配置](docs/local-cpu-testing.md)。

### 开始一次真实适配

Codex 可以直接运行在 GPU 环境中，也可以从 Mac 通过已有 MCP 或其他工具连接远端。两种方式都在实际训练环境中运行同一组命令。参见[选择执行环境](docs/quickstart.md#在-codex-中开始)。

1. **准备输入**。提供原生仓库、LoongForge checkout、两套 Python 环境、训练配置、权重、数据和分词器。
2. **先做只读检查**。将[启动提示](docs/quickstart.md#在-codex-中开始)交给 Codex，或手动运行 `goal inspect` 和 `goal formulate`，检查生成的 `task.yaml`。
3. **确认预算再启动**。任务所有者确认契约、GPU 预算、不可变输入、全新输出目录和清理方式后，执行 [BASE 冻结、适配和验收](docs/quickstart.md#适配与验收)。

分阶段 Workflow 使用 Node.js 22 和 Clawo 8.6.0，每次运行自动启动独立进程，无需常驻 HTTP 服务。真实训练还需要部署方提供 GPU、资产、隔离、调度和作业回收能力。正式 TARGET 可使用部署方[已验证的隔离启动器](task/README.md#operator-launcher)，原有 Bubblewrap 配置继续有效。详见 [Workflow 配置](goal/workflow/README.md#formal-target-workflow)。

<a id="architecture"></a>

## 工作原理

![Task 冻结原生训练，Clawo 编排两阶段适配，Judge 独立验收并按失败原因回修，Delivery 汇总结果](docs/assets/workflow.svg)

| 环节 | 负责什么 | 实现 |
| --- | --- | --- |
| 定义任务 | 从两侧源码与环境中提取入口和配置，列出需要人工确认的问题 | [Goal](goal/) |
| 固定基线 | 运行原生训练，记录样本计划、指标、容差与预算 | [Task](task/README.md) |
| 生成候选 | 先接入模型和数据，再对齐精度。每次修改都产生需要重新检查的候选 | [Workflow](goal/workflow/README.md) · [Skills](skills/README.md) |
| 独立验收 | 核对功能、数据、数值和完整性。功能或数据失败可回到适配，数值失败可回到精度对齐 | [Judge](judge/README.md) · [验收协议](docs/contracts.md) |
| 生成交付物 | 关联快照、补丁和回执，导出报告，支持离线复核 | [Delivery](scripts/delivery/README.md) |

Agent 可以修改授权范围内的代码。只有 Judge 在受保护的 `official_target` 证据上签发的最终回执才能证明当前候选通过正式验收。

## 交付内容

[适配报告示例](docs/cases/gigabrain-07.md)按三个问题组织。审阅者可以先看结论，再定位到逐值数据和代码变动。

| 问题 | 报告内容 |
| --- | --- |
| 参考了什么？ | 源码版本、初始权重、数据、分词器、训练参数 |
| LoongForge 改了什么？ | 按组件说明参考实现、目标文件和处理方式，关联候选补丁 |
| 迁移后结果如何？ | 逐 step、逐 rank 对比 loss。从配对日志提取耗时和吞吐，说明缺失数据和测量限制 |

```text
delivery/
├── report/adaptation-report.md     # 人工审阅
├── report/adaptation-report.json   # 结构化结果与交付状态
├── report/loss-comparison.csv      # 逐值比较，另有 SVG 图
├── code/adaptation.patch           # 候选补丁
├── changes.md                      # 变更清单和交付阻塞项
├── pr-description.md               # PR 草稿
└── evidence/manifest.json          # 证据来源与摘要
```

## 在 Mac 上运行 RSI 实验

用合成故障验证排查建议的学习、回归对比和回退逻辑。安装上面的 Python 依赖后即可运行，输出目录需为新路径。

```sh
python3 -m scripts.rsi demo --output runs/rsi-demo
python3 -m scripts.rsi verify runs/rsi-demo
cat runs/rsi-demo/report.md

# 在临时目录注入六类代码落点错误，用真实静态检查器生成案例
python3 -m scripts.rsi demo --placement --output runs/rsi-placement
python3 -m scripts.rsi verify runs/rsi-placement
```

受管任务声明 `placement` 后，每次适配和精度调整都先检查代码落点。发现模型放错目录等可修复问题时，Agent 会收到文件位置和原因，在原预算内回到适配阶段。检查通过后才进入训练验证。越权写入直接阻断。

这里比较的是首项排查建议与复核标注的一致性。真实 Agent 的修复率和 GPU 训练结果需要单独验证。[如何采集案例、继续迭代与绑定建议](scripts/rsi/README.md)

可从[回修快照归纳经验](scripts/rsi/README.md#8-从修复差异归纳经验)，经独立案例回归后[生成 Skill 候选补丁](scripts/rsi/README.md#9-生成训练-skill-候选补丁)。默认离线执行，现有 Skill 保持不变。

## 路线图

- [x] **v0.1 · 训练适配**。冻结参考任务、两阶段适配、独立验收、三章报告和日志耗时对比。
- [ ] **训练复验**。在当前 LoongForge 上补齐候选快照与逐卡样本证据，复验可交付性。
- [x] **RSI 离线实验**。用复核案例学习排查建议，逐例检查回归，按需接入回修流程。
- [ ] **RSI 真实任务验证**。固定任务和预算，对比不同策略的首次成功率、回修次数和用时。
- [ ] **模型效果 Eval**。训练流程稳定后，再接入动作质量和任务成功率评测。

## 开发与文档

| 我想了解 | 入口 |
| --- | --- |
| 如何新增模型配方 | [接入指南](docs/onboarding.md) · [GigaBrain 目录](recipes/giga-brain07/) · [GR00T N1.7 输入预检](recipes/gr00t-n1-7/README.md) |
| 架构与设计取舍 | [适配目标](docs/design/model-adaptation-goal.md) · [架构与边界](docs/design/implementation-plan.md) · [Clawo 进程模型](docs/design/clawo-embedded.md) |
| 如何运行测试与复核证据 | [CPU 测试](docs/local-cpu-testing.md) · [验证指南](docs/validation.md) |
| 如何提交问题或改动 | [贡献指南](CONTRIBUTING.md) · [新建 Issue](https://github.com/Zachary-wW/Loong-Adaptation/issues/new/choose) · [发布记录](CHANGELOG.md) |

## 致谢与许可

冻结基线和独立验收的设计参考了 [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)。工作流复用 [Claw Orchestrator](https://github.com/Enderfga/claw-orchestrator)，领域 Skills 源自 [add-embodied-model](https://github.com/Zachary-wW/add-embodied-model)，适配目标是 [LoongForge](https://github.com/baidu-baige/LoongForge)。固定的上游版本和复用范围见[来源记录](docs/design/source-review.md)。

本项目采用 [Apache License 2.0](LICENSE)。第三方来源见 [NOTICE](NOTICE)。
