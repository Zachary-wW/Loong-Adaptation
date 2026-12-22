# 验证与证据

Loong-Adaptation 把“检查通过”和“可以运行”分开记录。源码构建成功、CPU 夹具通过、Agent 报告完成或 Workflow 结束，都不能单独构成正式验收。

## 证据等级

| 等级 | 产生方式 | 可以说明 | 不能说明 |
| --- | --- | --- | --- |
| 源码检查 | 阅读入口、配置和测试 | 当前源码可能如何运行 | 真实训练成功 |
| CPU 夹具 | `./scripts/test.sh core` 或 `all` | Schema、边界、路由和回执逻辑 | GPU、镜像、资产和 TARGET 等价 |
| 历史回放 | `python3 -m scripts.delivery replay` | 归档记录在冻结身份下一致 | 当前源码或环境重新通过 |
| 正式 TARGET | `python3 -m task target` 和 Judge | 当前候选在批准 GPU 环境中的受保护结果 | 未启用的 Scope 或 Eval |

历史 `local_fixture` 回执保留生成时版本及 `formal_acceptance: false` 的结论。只有 `official_target` 的最终回执可以带 `formal_acceptance: true`。

## Workflow 检查顺序

```text
适配阶段    Functional → Data → Integrity
精度阶段    Functional → Data → Numerics → Integrity
最终验收    Final Contract
```

同一候选仍有效的回执可以复用。候选变化后重新检查。最终验收会重放当前检查回执并复核正式 TARGET 证据。

## Functional

检查真实 Registry、typed schema、Dataset、Model 和 Trainer。结果必须与 Runtime 审阅的期望身份一致。候选写入 `functional.json` 不代表检查通过，Judge 只接受受保护产物。

常见失败包括未知注册名、配置类型不匹配、命中测试 builder、构建路径回退或实际 Trainer 与契约不同。

## Data

检查实际 Builder、Sampler、样本 ID、顺序、各 rank 分片和 fallback 身份。`samples.json` 必须与冻结的 `training.sample_ids_by_rank` 一致。

只比较配置字符串不够。配置写了一个 sampler、实际执行另一个 sampler 或静默回退默认策略，都不能通过。

## Numerics

检查实际 optimizer step、rank、指标覆盖和比较规则。每个必选指标必须恰好出现一次，值为有限数，并且所有要求的 BASE/TARGET 次数都有记录。

Task 只对 `comparison.rule.metric` 指定的必选指标应用绝对差规则和 `inclusive` 标志。每个位置比较所有 BASE 与 TARGET 重复的组合。Judge 不用步号交集、平均值或 stdout 舍入结果补齐缺失位置。没有可比证据时返回 `INCONCLUSIVE` 或 `NOT_RUN`。

## Integrity

检查冻结输入、工具摘要、候选快照、attempt、回执和受保护 TARGET 记录。`official_target` 还会复核：

- `target-record.json` 的 Task、freeze、candidate 和候选指纹。
- collector、sandbox、GPU selector 和 UUID。
- `gpu-guard.json` 的空闲状态、计算进程和显存下限。
- 每个 raw artifact、`invocation.json` 的摘要与文件权限。

文件权限应保持目录 `0500`、文件 `0400`。摘要可以发现意外修改，受保护存储负责建立权限边界。

## Final Contract

Final Contract 只接受当前候选和当前 attempt 上的全部必选 PASS 回执。成功的真实运行还要求：

- Clawo `state=completed`。
- Clawo `outcome=verified`。
- `runContractVerdict.passed=true`。
- 同一候选的 Final 回执通过复核。

旧候选、缺失检查、错误回执、过期 attempt 和跳过 Final 都不能成功。阶段 PASS 不能覆盖运行级失败。

## 回执与退出码

Judge 回执位于受保护目录：

```text
receipts/<candidate_id>/<check_id>/<attempt_id>/receipt.json
```

回执正文绑定任务、运行、候选、freeze、环境、Judge、检查、attempt 和判定。正式 TARGET 原始文件的摘要由受保护的 `target-record.json` 记录。stdout 只用于诊断，不授权验收。

| 状态 | 退出码 | 含义 |
| --- | ---: | --- |
| `PASS` | 0 | 当前检查满足契约 |
| `FAIL` | 1 | 业务结果为失败，可按类型和预算修复 |
| `ERROR` | 2 | 检查无法可信完成或记录冲突 |
| `INCONCLUSIVE` | 3 | 有证据但不可比或不足以判定 |
| `NOT_RUN` | 4 | 必选检查尚未运行 |

被中断的 attempt 如果留下了 `raw/` 但没有回执，不能直接重放。先确认旧进程停止，再由 Runtime 分配新的 attempt。

## 当前与历史

当前验收必须绑定：

- 当前源码树摘要。
- 当前 Task freeze。
- 当前候选快照。
- 当前 active attempt。
- 当前环境、GPU 和受保护证据。

历史回执证明过去的记录在当时的绑定下成立。候选、环境或检查集合发生变化后，旧回执保留为历史，状态不再是 current。

## 验证 GigaBrain 历史结果

归档结果记录了一次真实 8 卡 A2D 短程验收：

- 3 个 optimizer step，8 个 rank，24 个 `(step, rank)` 位置。
- BASE 与 TARGET 各 1 次记录。
- `abs(TARGET.total_loss - BASE.total_loss) < 0.01`；本案例的最坏绝对差为 `0.0037395420951843`。
- Functional、Data、Numerics、Integrity 和 Final Contract 历史 PASS。

这份记录可从归档 JSON、YAML、JSONL、文本补丁和摘要中回放。回放不执行训练，也不导入证据包代码。

当前交付记录的结论是 `BLOCKED`，当前验收是 `NOT_PROVEN`。原因包括归档没有提供与 TARGET 配对的完整候选快照、88 个冻结文件不在归档包内、TARGET 外部来源不可读取，以及归档缺少初始 LoongForge 工作树的回执绑定。新运行的 `--baseline` 和 `--snapshot` 分别对应适配前、验收时的 TARGET 快照，交付会核对补丁应用后的内容和可执行位。历史 PASS 不能被改写成当前验收。

历史数据探针只验证了 rank 0。归档中的 `samples.json` 和 `effective.json` 含有从契约复制的计划值，不能证明所有训练进程实际使用了这些样本和配置。非 rank 0 的指标来自保留六位小数的训练日志。覆盖范围只有 A2D 训练。Eval、性能、长训和断点恢复没有由该结果验证。

## 本地验证命令

```sh
./scripts/test.sh core
./scripts/test.sh all
```

`core` 不依赖 recipe。`all` 自动发现 `recipes/*/tests/`。Clawo Runner 和 Linux namespace 测试是可选的，详见[本地 CPU 测试](local-cpu-testing.md)。

命令结果应记录操作用户、源码树摘要、Python 与 Node.js 版本、Clawo 包摘要、跳过项和输出目录。不要把本地夹具结果写成真实 GPU 结果。
