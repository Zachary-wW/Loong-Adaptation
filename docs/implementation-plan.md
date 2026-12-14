# 实现方案

ModelAdapter-Agent 是一个具身模型适配系统。它把 Clawo 当作执行底座，把模型适配、精度对齐和 Eval 适配写成三个领域 Skill，再用薄的任务、Workflow 和 Judge 层保证执行和验收。

项目的业务逻辑是三个 Skill。GigaBrain 是第一个可选的验证案例，不是核心依赖。

## 目标

系统完成以下闭环：

```text
用户任务
  -> Task Contract
  -> Clawo Goal
  -> Agent 加载领域 Skill
  -> 修改候选
  -> 独立 Judge 检查
  -> Clawo Contract 最终验收
```

核心代码不按模型名分支。模型入口、配置、Dataset、Sampler、指标和阈值由任务包提供。

## 职责边界

| 内容 | 职责 | 是否允许模型特化 |
| --- | --- | --- |
| `skills/` | 具身适配、精度对齐、Eval 适配的业务方法 | 不允许写死某个模型 |
| `task/` | Task Schema、Preflight、Freeze、BASE 执行 | 不允许 |
| `workflow/` | Clawo 启动、Contract、状态和恢复的薄胶水 | 不允许 |
| `judge/` | Functional、Data、Numerics、Integrity 的独立检查 | 不允许 |
| `recipes/` | 模型任务包：入口、bench、adapter、指标和阈值 | 允许，作为可选输入 |
| `docs/` | 架构、用法和跨任务经验 | 允许记录案例 |
| `runs/` | 运行产物 | 不提交 |

当前目录名 `recipes/` 等价于 RBA 的 `tasks/`。名称可以保留，边界必须保持：核心代码不能导入某个 recipe。

## 三个 Skill

### model-adaptation

负责 BASE 到 TRANSPLANT 的功能适配：

- 框架注册和真实训练入口
- Dataset、Sampler、Transform 和分片
- Network 和 Module Tree
- Trainer、Optimizer、Scheduler 和梯度累积

### precision-alignment

负责 BASE 和 TRANSPLANT 的数值对齐：

- 输入和 RNG
- Forward 和 Loss
- Backward、梯度和 Optimizer
- 实际 LR、Scheduler 和单变量定位

### vla-model-eval-adapter

负责把模型接入 LoongForge 的 Eval：

- ModelFactory
- PayloadBuilder
- ActionDecoder
- Eval YAML 和真实 smoke test

这三个 Skill 是产品内容。模型任务包只提供它们需要的入口、数据和阈值。

## 核心模块

### Task

`task/` 负责：

- 校验任务输入、路径、环境、资产和预算
- 运行 BASE 或登记已批准的真实 BASE 证据
- 生成冻结契约、`GOAL.md` 和摘要
- 发布不可变运行目录

Task 不导入 recipe，不决定模型如何适配。

### Workflow

参考 [ResearchBoost-Agent 的启动方式](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/goal/clawo/run.sh)，把 Agent 执行、会话和运行状态交给 Clawo。单个 `clawo goal` 不区分适配和精度回修。`train` 由原生 Workflow 的两个 Goal、Verifier 和 Router 构成。用 `clawo serve` 运行服务，用 `clawo workflow show/resume/cancel` 操作同一运行。

[两阶段 CPU 训练](../workflow/README.md#run-both-training-skills-on-cpu)把候选在每道 Gate 固定为只读快照，由 Judge 验证。候选变化后不复用旧回执。只有当前候选的可修复业务 FAIL 才能按预算回到对应 Skill。Workflow 的 CPU 入口仍只产生 `local_fixture` 回执；真实 GPU TARGET 走 Task 的 `target` 命令，并由 Judge 读取受保护证据。生产候选隔离、实作业恢复和集群调度仍待验证。[单 Goal 示例](../workflow/README.md#run-the-native-cpu-goal)和外部绑定候选的分阶段测试仍保留作回归，不是额外的产品入口。

不新建 Workflow Engine、Scheduler 或通用 JobBackend。GPU 执行和清理由任务运行时或 bench 负责。

### Judge

`judge/` 负责：

- Functional
- Data
- Numerics
- Integrity
- 最终回执和证据失效

Judge 使用任务冻结的期望身份、指标、比较规则和产物路径。它不读取 Agent 的自报结果。

### Recipe

每个模型任务包提供：

- 真实训练入口
- `bench` 或最终检查
- Dataset/Sampler 检查
- 指标映射
- 阈值和预算
- 可选的 real-path 脚本

公共代码通过任务配置加载 recipe。不要写：

```python
if model == "giga-brain0.7":
    ...
```

### Skills

根目录 `skills/` 是唯一业务 Skill 来源。`.agents/skills/*` 只是 Codex 发现链接。

模型案例可以出现在 Skill 的示例中，但不能把某个模型的运行入口、阈值或检查写进通用规则。

## GigaBrain 的位置

GigaBrain 用来验证系统和三个 Skill。它提供：

- 官方训练入口和环境
- 原生 Dataset、Sampler、Tokenizer 和 Checkpoint
- GigaBrain 的 loss 字段和阈值
- 真实 BASE 与 TARGET 的运行参数

这些内容放在 `recipes/giga-brain07/`。默认核心测试不应依赖它。

删除或移动 `recipes/giga-brain07/` 后，公共 Task、Workflow、Judge 和 Skill 测试仍应通过。

## 验证资料

不新建 `experience/`。当前没有检索或自动改进的消费者，单独建目录只会增加结构噪音。

运行后的资料按用途存放：

| 资料 | 位置 |
| --- | --- |
| 某个案例的运行记录和审计 | `recipes/<model>/task/` |
| 跨模型通用的经验 | `docs/lessons.md` |
| 经过验证的通用方法 | 回写到 `skills/` |
| 日志、checkpoint、临时证据 | `runs/` 或仓库外 |

只有出现真实的经验检索和自动改进需求时，再设计独立的 experience store。

## 实施阶段

### Phase 1：边界和薄执行层

交付：

- 三个 Skill 的根目录结构和发现链接
- Task Contract、Freeze 和 Verify
- RBA 风格的原生 Clawo Goal：提交 Objective 和 Judge Contract，状态与恢复交给 Clawo
- Judge 的通用检查和回执
- CPU fixture 只作为测试 adapter

验收：

- `./scripts/test.sh core` 通过，不依赖 GigaBrain
- `./scripts/test.sh all` 通过，包含 GigaBrain CPU 夹具
- 公共测试不依赖 `recipes/giga-brain07`
- 三个 Skill 能从 `skills/` 和 `.agents/skills/` 加载
- 真实 Clawo Goal 能按 `BRIEF.md` 修改夹具候选，Judge 对同一候选快照出具回执
- `local_fixture` 不能产生正式验收

### Phase 2：GigaBrain 任务包

交付：

- `recipes/giga-brain07/` 的入口、bench、adapter 和阈值
- 原生 CPU 样本计划和任务绑定
- CPU 路径的功能、数据和数值检查
- GigaBrain 专属脚本不进入公共模块

验收：

- 使用 GigaBrain CPU 路径生成样本计划
- 生成绑定任务并通过 CPU 检查
- 公共模块没有 GigaBrain 分支

### Phase 3：真实 GPU 和正式验收

2026-12-13 状态：真实 GigaBrain BASE/TARGET、支持 GPU 分配列表的 bubblewrap 沙箱和正式 `official_target` Final Contract 已通过（8 卡证据见 `target-formal-v8b` / `judge-v8`）；Clawo 的 GPU 作业调度和中断恢复仍待接入。

交付：

- 真实 Sandbox 和 GPU 启动
- 真实 BASE 和 TARGET 运行
- Clawo Goal 的真实 Agent 执行
- 最终 check、accept 和恢复
- 已知错误候选和修复候选的对照

验收：

- 真实作业中断后恢复，不重复提交
- 最终检查只接受同一候选的完整 PASS
- Judge 和最终检查脚本哈希在启动时固定
- 真实 GigaBrain BASE/TARGET 结果可追溯

### Phase 4：Scope 和 Eval

交付：

- `adaptation`、`precision`、`data`
- VLA Eval 和 Eval Judge
- 跨模型回归

验收：

- Scope 在 Task Contract 中展开为必选检查
- 未启用的检查不产生 `NOT_RUN`
- Eval 只在真实推理和规定评测范围内声明通过

## 实施顺序

1. 先收敛公共模块，不新增模型逻辑。
2. 保留现有 CPU fixture，作为测试 adapter。
3. 把 GigaBrain 任务包和默认测试分开。
4. 再把 GigaBrain 的 bench 和 adapter 写扎实。
5. 最后接真实 GPU、正式 Contract 和 Scope。

## 完成标准

- 公共模块没有模型名分支。
- 核心测试可以在没有 GigaBrain 任务包时通过。
- 三个 Skill 是主要维护对象。
- GigaBrain 只是可选案例。
- 正式验收来自真实 Clawo Goal、真实产物和独立 Judge。
- CPU fixture 不产生正式验收结论。
