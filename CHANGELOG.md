# 版本记录

按发布标签记录面向使用者的变化。每个版本的测试环境与跳过项见 [GitHub Releases](https://github.com/Zachary-wW/Loong-Adaptation/releases)。

## 未发布

- 支持核对失败与最终快照、归纳排查动作草稿、按复核摘要批量导入训练样本，并从回归通过的策略生成可审阅的训练 Skill 补丁。默认离线运行。

- 升级会改变 Task 的工具摘要。已冻结的任务请用创建时的代码版本和环境继续运行或复核，保留原始证据。新版本需在新目录重新预检、运行 BASE 并冻结，随后重新绑定 TARGET。不要改写旧记录的摘要。

- 正式 TARGET 可显式绑定[部署方的隔离启动器](task/README.md#operator-launcher)。省略协议时沿用原有 Bubblewrap 绑定。`MODELADAPTER_TEST_BWRAP` 仅供 CPU 隔离测试使用，无法替换正式 GPU 启动器。

- `task.resources` 只检查命令所在环境的 GPU。原来使用 `--namespace`、`--selector` 或 `--resource-key` 的调用方需先用自己的工具选择工作环境，再在其中执行[相同的探测命令](task/README.md#discover-idle-gpus)。旧参数会报错退出。

- RSI 可从历史回修和最终检查回执中提取待复核案例，重放实验后为下一次运行生成独立配置。新增可选的 Codex CLI 合成题对照，需要显式启用模型调用。

- 新增 [RSI 离线实验](scripts/rsi/README.md)，支持从已复核失败案例学习首项排查建议、比较候选、保留基线和重放结果。
- 受管 Workflow 可显式配置 `rsi_policy` 记录诊断事件，并在允许回修时提供建议。默认关闭，原有 Judge、预算和发布条件保持不变。

## v0.1 · 2026-12-16

首个训练适配版本，面向已有原生训练代码和 LoongForge 环境的开发者。

- **任务与验收**。只读预检、契约生成、BASE 冻结和独立 Judge 回执。回修后重新检查当前候选。
- **编排**。Clawo 8.6.0 在每次运行时启动独立进程，串联模型适配和精度对齐。支持查询、恢复与取消。
- **报告**。按参考资料、适配详情、对比测试组织交付结果，附带逐值 loss、配对日志耗时和吞吐、候选补丁及来源清单。
- **配方**。提供 GigaBrain 0.7 单卡训练配方，覆盖 LoongForge 原布局和拆分布局的 CPU 兼容性检查。另附[历史 8 卡案例](docs/cases/gigabrain-07.md)。
- **项目维护**。新增 Linux CPU CI、贡献指南、问题与 PR 模板。

### 迁移说明

新部署使用 `python3 -m goal.workflow` 和 `python3 -m scripts.delivery`。将旧配置中的 `clawo_url`、`token_file` 换成 `clawo_package` 或 `WORKFLOW_CLAWO_PACKAGE`。保留既有 `MODELADAPTER_*` 环境变量。运行中的作业应使用原 checkout 和原运行时完成。详见 [Workflow 参考](goal/workflow/README.md)。

本版本没有重新执行真实 GPU 训练。模型效果 Eval、RSI 自动迭代和长训恢复尚未接入。
