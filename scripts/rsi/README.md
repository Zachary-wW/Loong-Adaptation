# RSI 第一阶段 · 从回修案例学习排查建议

这个版本只优化一个决策。代码落点检查或 Judge 检查发现可修复问题后，Agent 应该先查哪里？例如，采样器选错时先检查种子和分片，实际 builder 被回退时先检查分发路径。策略可以选择一个已审阅的排查动作，也可以不提建议。

Clawo 编排回修，Workflow 在发布候选前检查代码落点，Judge 验收已发布的候选。离线 RSI 读取复核过的案例，尝试改进下一次运行使用的排查策略。策略没有权限更改验收、GPU 预算、修复次数、代码写入范围或现有运行。

```mermaid
flowchart TD
  A[草稿落点诊断或候选 Judge 回执] --> B{原工作流允许回修?}
  B -->|允许| C[提取诊断信号并记录事件]
  B -->|其他状态| D[沿用原路由]
  C --> E[可选建议写入 handoff.json]
  E --> F[Agent 排查与修复]
  F --> A
  C --> G[复核首项排查动作并按任务分组]
  G --> H[用训练集逐轮修改规则]
  H --> I[冻结候选后检查留出集]
  I -->|逐例无退步且有收益| J[保留候选]
  I -->|退步或证据不足| K[保留基线]
  J --> L[审阅 selected.json]
  K --> L
  L --> M[显式绑定到下一次运行]
```

## 1. 在 Mac 上复现

从仓库根目录执行。需要 Python 3.10+ 和仓库依赖。离线命令不启动 Codex、Clawo、GPU、训练进程或网络服务。每轮使用新目录。

```sh
python3 -m pip install -r requirements.txt
python3 -m scripts.rsi demo --output runs/rsi/01
python3 -m scripts.rsi verify runs/rsi/01
cat runs/rsi/01/report.md
```

演示调用已有 Judge 的 Functional、Data 和数值比较函数生成合成故障，使用事先标注的首项动作。初始策略为空，所有案例都不提供额外建议。五个训练案例分别涉及注册、构建器、采样器、样本顺序和数值偏差。六个留出案例含多故障组合和未学过的 Trainer 问题。

| 实验 | 训练命中 | 留出命中 | 选择 |
| --- | --- | --- | --- |
| 空策略 → 五条规则 | 0/5 → 5/5 | 0/6 → 5/6 | KEEP |
| 同一案例继续学习 | 5/5 → 5/5 | 5/6 → 5/6 | RETAIN_BASELINE |
| 用空策略覆盖已学规则 | 5/5 → 0/5 | 5/6 → 0/6 | RETAIN_BASELINE |

这里的命中表示**第一条排查建议与标注一致**。空策略下 Agent 仍然能自行排查。演示没有测量真实 Agent 修复率、训练 loss、吞吐或模型效果。

继续运行后两组对照。

```sh
python3 -m scripts.rsi run --cases runs/rsi/01/cases.json \
  --baseline runs/rsi/01/selected.json --output runs/rsi/02

python3 -m scripts.rsi run --cases runs/rsi/01/cases.json \
  --baseline runs/rsi/01/selected.json --candidate runs/rsi/01/baseline.json \
  --output runs/rsi/03

python3 -m scripts.rsi verify runs/rsi/03
cmp runs/rsi/01/selected.json runs/rsi/03/selected.json
```

### 代码落点回放

```sh
python3 -m scripts.rsi demo --placement --output runs/rsi/placement
python3 -m scripts.rsi verify runs/rsi/placement
```

演示在临时目录中注入两组六类错误，用真实静态检查器生成信号。每类信号只允许一个预先审阅的动作或放弃建议。空策略在训练集和留出集均从 0/6 提升到 6/6，重复拟合保留原策略。这里测量的是规则匹配。两组使用相同的错误类别，不能据此推断新模型能修好多少次。

| 信号 | Agent 首先检查什么 | 复核动作 |
| --- | --- | --- |
| `misplaced_model` | 模型实现所在文件、目标模型包和导入路径 | `place_model` |
| `missing_model` | 主模型目录中是否缺少实现文件 | `place_model` |
| `misplaced_data` | 数据集和采样器能否移入授权的数据包 | `place_data` |
| `config_file` | 配置目录内的非配置文件 | `restrict_config` |
| `registration_scope` | 是否改动已有注册项或在注册文件中加入实现 | `restrict_registration` |
| `shared_logic` | 共享代码中新增的类或模型专属分支 | `isolate_shared` |

## 2. 采集自己的案例

在带 `collector` 的 [Workflow 配置](../../goal/workflow/README.md)中添加下面的字段。省略 `rsi_policy` 后仍执行已冻结的落点检查和授权回修，关闭在线事件归档与建议。使用空策略即可只采集事件。每次运行的配置和策略摘要随 Workflow 绑定，旧运行继续使用原 checkout。

```json
{
  "rsi_policy": {"version": "1", "rules": {}}
}
```

只有原路由已经允许、诊断可识别的回修才会产生事件。事件保存在受保护运行目录的 `rsi-events/<id>.json`，记录来源、任务组摘要、证据标识、症状、策略摘要和建议 ID。Judge 事件用回执摘要组合标识。落点事件用运行、Clawo 验证编号、冻结计划与草稿诊断共同计算 ID。事件不复制原始日志、文件路径或自由文本。事件里的 `formal_acceptance` 始终为 `false`。

受管任务声明 `placement` 后，两阶段都先检查落点。比如 `data/wrong.py` 第 1 行定义了模型类，Agent 会在 `handoff.json` 的 `placement` 中看到相对路径、行号、`misplaced_model` 和草稿摘要。它应核对冻结的 `placement.paths`，移动定义并修正导入。路径和行号仅留在受保护的运行记录中。没有可用的数据包等合法目标时，应报告缺失权限。

对照失败诊断、修复补丁和后续回执，判断哪项检查最值得先做。不要直接把当时的建议当作正确答案。证据不足就暂不纳入案例。有依据认为不应提供建议时使用 `abstain`。

```sh
python3 -m scripts.rsi review --event "$TRAIN_EVENT" \
  --split train --action builder --output runs/rsi/reviewed
python3 -m scripts.rsi review --event "$HOLDOUT_EVENT" \
  --split holdout --action builder --output runs/rsi/reviewed
python3 -m scripts.rsi run --cases runs/rsi/reviewed --rounds 8 --output runs/rsi/trial
python3 -m scripts.rsi verify runs/rsi/trial
```

示例中的两个变量指向不同任务的事件文件，动作需按实际复核结果选择。每个文件只保存一个案例。也可向 `--cases` 提供案例数组。相同事件 ID、同一任务跨集合、缺少任一集合、混合 `local_fixture`、`synthetic` 和 `official_target` 来源均会被拒绝。请事先按任务家族划分集合，工具只能识别相同的任务 ID。留出集用于版本选择，反复使用同一批案例不能证明泛化能力。

| 阶段 | 可选动作 |
| --- | --- |
| 适配 | `registration`、`dataset`、`builder`、`sampler`、`sample_order`、`trainer` |
| 代码落点 | 见[代码落点回放](#代码落点回放)，独立于 Judge 信号 |
| 精度 | `forward`、`update` |
| 任一 | `abstain` |

动作文本固定在 [guidance.py](../../goal/workflow/guidance.py)。信号按注册、配置、数据集、模型、训练器、构建器、采样器、样本顺序的顺序匹配。结构与数值同时失败时优先定位结构。单独的数值失败目前只有 `loss_drift` 信号，无法单凭它区分前向和参数更新问题。

## 3. 选择版本

- 默认从空策略开始。已有版本可通过 `--baseline 上一轮/selected.json` 显式传入。通过 `--candidate` 可以固定一个外部候选做对照，策略仅接受受限的信号和动作 ID。
- 自动学习只读取训练集，每轮尝试新增、替换或删除一条规则。给出与标注一致的建议得 1 分，应建议但未建议得 0 分，错误建议得 −1 分。标注为不建议时，保持沉默得 1 分。只选没有逐例退步且总分增益最大的正收益改动。无可用改动或达到轮数上限时停止。
- 候选固定后比较两个集合。两边的命中数都要严格增加，任何案例都不能退步，每条改变的规则都需在两个集合中有改善案例支持。条件不全则保留基线。退出码 0 表示实验完成，决策看 `decision`。输入或复核异常退出 2。
- `report.md` 展示逐例差异。`report.json` 记录每轮变动、输入和版本摘要。`verify` 根据同目录的输入和当前代码重算并逐文件核对，只检查内部一致性。需要独立防篡改时另行保存受保护的摘要。
- 新任务经审阅后把 `selected.json` 中的对象填入 `rsi_policy`。命中时，Agent 从 `handoff.json` 读取 `repair_hint` 并结合当前证据验证。恢复旧策略只需在下一次启动时改用 `baseline.json`。实验不会改写已有运行或自动发布版本。

## 4. 覆盖范围

```sh
python3 -B -m unittest tests.integration.test_rsi
# 使用已配置的 Node.js 22 和 Clawo 8.6.0
WORKFLOW_CLAWO_PACKAGE="$WORKFLOW_CLAWO_PACKAGE" python3 -B -m unittest \
  tests.workflow.test_workflow_target.TargetWorkflowTests.test_precision_data_regression_returns_to_adaptation
WORKFLOW_CLAWO_PACKAGE="$WORKFLOW_CLAWO_PACKAGE" python3 -B -m unittest \
  tests.workflow.test_workflow tests.workflow.test_workflow_target -k placement
```

后两条命令使用真实 Clawo 和本地 Judge，候选 Agent 由脚本模拟。第二条覆盖精度阶段的 Data 回归。第三条覆盖落点修复、精度阶段回退、重复违规、共享预算和越权写入阻断，并验证归档诊断被修改后无法采集。TARGET 桥接测试用 CPU 模拟调度，检查重复违规时不会提交任务、修复后仅提交通过检查的快照。环境准备见 [CPU 测试指南](../../docs/local-cpu-testing.md)。

要判断真实适配是否变好，仍需在固定任务、模型和预算下比较有无建议的独立运行，观察首次成功率、回修次数和耗时，并保留现有样本、loss 和完整性检查。真实训练遵循[验收协议](../../docs/contracts.md)。

## 5. 从完成的回修中提取待复核案例

```sh
python3 -m scripts.rsi harvest "$MANAGED_RUN_DIR" --output runs/rsi/pending
```

输入目录应包含同一受管运行的 `binding.json`、`run.json`、`attempts.json` 和 Judge 回执树。此前未启用 RSI 的运行也可以使用，按空策略记录。工具按当前候选和 attempt 找到最终 PASS，核对对应四项检查，再沿工作流实际采用的回修记录查找失败候选。缺失回执、摘要或身份冲突会阻止提取。无需访问 GPU 或执行候选代码。

落点回修还需保留 `clawo/<run_id>/evidence/`。工具核对草稿失败和最终候选通过的 Clawo 证据、诊断摘要与候选身份。精度阶段按访问次数和尝试序号选取最后一次落点检查。若该次检查失败、缺少证据或候选摘要不一致，采集停止，早期通过记录无法替代。若开启了在线采集，还会核对 `rsi-events/` 中对应事件。落点失败时未发布新快照，也没有该草稿的 Judge 回执。

一个运行可能有多次修复。最终通过只能说明后续候选完成了检查，无法证明哪一条建议有效。命令将可识别的失败写入独立的新目录，供第 2 节的 `review` 使用。它只核对本地记录的关联，不重做 Clawo 验证、原始产物核验或正式验收。请使用可信归档，保持原目录只读。

## 6. 为下一次运行生成配置

```sh
python3 -m scripts.rsi bind runs/rsi/trial --config "$CURRENT_CONFIG" \
  --local-only --output runs/rsi/next-config.json
```

先重放实验，确认配置中原策略与实验基线一致，再将 `selected.json` 合入新配置。命令拒绝覆盖已有文件，输出权限为 0600。配置可能包含私有路径，须留在受保护位置。此操作不会启动作业，也不会改变运行中的配置。

合成或 CPU 样例策略必须使用 `--local-only`，此时拒绝包含 `target_bridge` 的配置。独立复核真实 TARGET 来源的实验后，可以省略该选项。来源字段由本地记录提供，不能单独证明可信性。真实运行仍需任务所有者确认输入、契约、预算与清理方式。

## 7. 可选的 Codex CLI 对照

```sh
python3 -m scripts.rsi.probe --policy runs/rsi/01/selected.json \
  --output runs/rsi/probe --allow-model-calls
```

**会消耗模型额度**。命令分别在两个临时目录中调用本机 Codex CLI，一次只提供合成题面，一次追加 builder 排查建议。CLI 使用只读沙箱和临时会话，沿用本机提供方、上下文和钩子设置。可用 `--model` 指定模型。常规测试仅模拟这两次调用。

`probe.json` 记录两侧配置、题面摘要、Data 检查、墙钟耗时，以及 CLI 能解析出的模型和 token 数。缺失用量表示未知。该题只检查构建器和采样配置，样本序列由脚本模拟。单题对照不能证明真实修复率提升，CLI 调用耗时也不能用于判断 GPU 训练性能。

## 8. 从修复差异归纳经验

Judge 回修需要失败候选和最终候选的完整快照，只有回执时使用 `harvest`。落点回修只需保留最终候选快照与第 5 节的证据。草稿的 `placement` 字段记录被拒草稿摘要和最终候选 ID。工具核验最终快照后，按信号生成待复核建议，不推断代码差异，也不把落点事件发送给模型。

```sh
python3 -m scripts.rsi distill "$MANAGED_RUN_DIR" --output runs/rsi/drafts
cat runs/rsi/drafts/drafts.json
```

对 Judge 回修，工具先按第 5 节复核回执，再检查两个快照的树摘要。它比较 Python、Shell、JSON、YAML 和 TOML 文件。JSON 对象比较顶层键，其他文本按变动行提取组件关键词。大于 1 MB 的文件跳过，统计只涉及上述扩展名。此方法可能漏掉行顺序、重复行或嵌套配置的变化。失败到最终通过之间可能包含多个修复，无法据此认定因果。

- 默认只在单一失败信号与单一变动组件相符时生成初步建议，其余保留空值。草稿包含事件、候选 ID、变动统计和待复核动作。
- 可选的 `--model MODEL --allow-model-call` 会调用一次本机 Codex CLI，按固定动作表归纳整批案例。题面仅包含预定义动作、诊断信号、组件名与计数，最大 8 KiB。CLI 自身的上下文、外部提供方和用量仍由本机配置决定。模型返回的自由文本、未知动作或缺乏对应组件的建议会被拒绝。常规测试不消耗模型额度。
- 复核每条建议后，可将命令输出的 `digest` 作为 `REVIEWED_DIGEST`，一次性导入非空建议。若只有部分建议合适，改用第 2 节 `review` 对 `events/` 下的文件逐条标注。

```sh
python3 -m scripts.rsi approve runs/rsi/drafts --digest "$REVIEWED_DIGEST" \
  --output runs/rsi/approved
```

批量导入仅生成训练样本。用第 2 节的 `review --split holdout` 在同一目录加入独立任务的人工标注，再执行 `run`。多个任务的训练样本可按事件文件名汇总到同一目录。不要将拟合建议作为留出答案。

## 9. 生成训练 Skill 候选补丁

```sh
python3 -m scripts.rsi skill runs/rsi/01 --output runs/rsi/skill-candidate
git apply --check runs/rsi/skill-candidate/skills.patch
```

命令会重算实验并要求结果为 `KEEP`。选中的规则按阶段转换为诊断建议，分别放入 `skills/model-adaptation/SKILL.md` 和 `skills/precision-alignment/SKILL.md` 的候选副本。上一版已生成的段落必须与本次基线一致。工具在临时目录应用补丁并核对内容摘要，只输出 `skills.patch` 与 `manifest.json`，不会修改当前 Skill、发现链接、验收规则或运行配置。

第 1 节演示的补丁只用于检查生成流程。清单中的命中率来自规则回放。评估 Skill 文字对实际 Agent 的影响时，应固定工作流提示策略、任务和预算，分别在原版与应用候选补丁的独立 checkout 中测试，观察首次成功率、修复次数和模型消耗，再决定是否合并。
