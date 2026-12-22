# 版本记录

按发布标签记录面向使用者的变化。每个版本的测试环境与跳过项见 [GitHub Releases](https://github.com/Zachary-wW/Loong-Adaptation/releases)。

## 未发布

- Task、Workflow 和 Judge 统一使用受保护的训练证据路径。CPU 回归在测试侧模拟外部执行，正式入口停用 `local_fixture` 和 `--allow-fixture`。复核旧冻结和测试记录时使用生成时的版本。

- GigaBrain 0.7 的 CPU 采样、BASE 启动、TARGET CPU 检查及数值训练子进程统一使用原生 FSDP2 的每进程 2 线程设置。升级需重新采样、绑定和冻结，并绑定新采集包摘要。见 [GigaBrain 0.7 手册](recipes/giga-brain07/README.md#候选训练观测)。

- GigaBrain 0.7 配方新增显式选项 `--explicit-next-token-prediction`。仅当原生 `models` 只含指向 owner checkpoint 的 `pretrained`，且该 checkpoint 的 `config.json` 已以布尔值启用 next-token prediction 时，精度和性能计划才写入该键，以触发原生 Trainer 重建和权重共享。审计记录配置摘要、覆盖和原因。额外构建会消耗初始化 RNG，使用派生计划前须重新确认输入、采样、绑定并通过 Prepare 生成新冻结。见 [BASE 配方](recipes/giga-brain07/BASE.md#plan-a-native-rebuild-for-shared-weights)。

- GigaBrain 0.7 split Trainer 在 Functional 中实际构建模型并核对策略实例。通过单文件采集包记录实际训练样本、同步 backward 标量和已完成的 optimizer 更新。升级时用 `package_target_collector.py` 生成新的单文件采集包，并用新文件及其 SHA-256 重新绑定 TARGET collector。旧布局继续使用候选 launcher 和原生 rank 观测接口。CPU 回归覆盖打包、启动参数和观测逻辑。真实 GPU 训练、正式隔离和独立 Judge 验收仍需实跑验证。

- 显式配置 CPU fixture sandbox 时，Judge 使用既有隔离参数预检 Linux namespace 和采集器的实际挂载。预检与 collector 共用原有墙钟预算，隔离环境不可用时返回 `CPU sandbox unavailable`。

- 支持核对失败与最终快照、归纳排查动作草稿、按复核摘要批量导入训练样本，并从回归通过的策略生成可审阅的训练 Skill 补丁。默认离线运行。

- 升级会改变 Task 的工具摘要。已冻结的任务请用创建时的代码版本和环境继续运行或复核，保留原始证据。新版本需在新目录重新预检、运行 BASE 并冻结，随后重新绑定 TARGET。不要改写旧记录的摘要。

- 正式 TARGET 可显式绑定[部署方的隔离启动器](task/README.md#operator-launcher)。省略协议时沿用原有 Bubblewrap 绑定。

- `task.resources` 只检查命令所在环境的 GPU。原来使用 `--namespace`、`--selector` 或 `--resource-key` 的调用方需先用自己的工具选择工作环境，再在其中执行[相同的探测命令](task/README.md#discover-idle-gpus)。旧参数会报错退出。

- RSI 可从历史回修和最终检查回执中提取待复核案例，重放实验后为下一次运行生成独立配置。新增可选的 Codex CLI 合成题对照，需要显式启用模型调用。

- 新增 [RSI 离线实验](scripts/rsi/README.md)，支持从已复核失败案例学习首项排查建议、比较候选、保留基线和重放结果。
- 受管 Workflow 可显式配置 `rsi_policy` 记录诊断事件，并在允许回修时提供建议。默认关闭，原有 Judge、预算和发布条件保持不变。

- [GR00T N1.7 训练配方](recipes/gr00t-n1-7/README.md)新增原生配置提取、统计预检、样本计划、原生训练观测和 BASE 证据导出。训练窗口核对采样计划、Trainer 和 DataLoader 的 worker 数。开发命令可检查候选的启动配置，正式 TARGET 验收仍待完成。

- Goal 和 Task 读取 JSON 时保留科学记数法的数值类型。此变更会更新 Task 工具摘要。请在原版本复核旧冻结，新任务在新目录重新准备和冻结。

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
