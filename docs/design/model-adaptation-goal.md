# 适配目标与验收边界

## 目标

从一个可复现、已冻结的 BASE 训练任务出发，让真实 Codex Agent 使用 `model-adaptation` 和 `precision-alignment`，在 LoongForge 中产出一个可以在相同训练语义下运行的 TARGET 候选。候选必须经过独立 Judge 的当前检查，不能以 Agent 自报、Workflow 结束或 CPU 夹具代替验收。

当前范围是 `train`，`training` 是兼容别名。输入和输出都应来自真实源码、配置、环境和资产。

| 输入 | 输出 |
| --- | --- |
| 原生 BASE 源码、入口和配置 | LoongForge TARGET 候选 |
| 双环境、权重、数据、tokenizer | 固定候选快照和有效启动配置 |
| seed、精度、batch、optimizer、scheduler、step window | 实际样本、生效配置和原始指标 |
| 比较规则、GPU 和修复预算 | Judge 回执、Final Contract 和交付证据 |

## 完成条件

以下条件必须同时满足。

- 当前 Task 已通过预检并发布不可变 freeze。
- 候选只在授权路径内修改，BASE、冻结记录、Judge、凭据和共享资产保持只读。
- Functional 确认 Registry、typed schema、Dataset、Model 和 Trainer 来自真实构建路径。
- Data 确认实际 Builder、Sampler、样本 ID、顺序和 rank 分片与冻结契约一致。
- Numerics 要求所有必选指标覆盖完整训练窗口，冻结规则选中的指标在每个 step、rank 和每对 BASE/TARGET 重复间均满足容差。
- Integrity 确认冻结输入、候选快照、作业记录和原始产物没有被替换。
- Final Contract 接受的是同一候选的当前完整回执。
- 正式结论绑定受保护 `official_target` 证据、当前 GPU 环境和当前源码树。

任何一项缺失、过期、冲突或不可比都不能签发正式 PASS。

## Gate 与修复

| Gate | 检查 | 失败处理 |
| --- | --- | --- |
| 适配 | 入口、Dataset、Sampler、Model、Trainer、样本、分片和 Integrity | 可修复 Functional/Data FAIL 回到 `model-adaptation` |
| 精度 | Functional、Data、Numerics 和 Integrity | Functional/Data 回归失败返回适配，只有 Numerics 失败时返回精度 |
| Final | 当前候选的全部必选回执和运行级 Contract | 缺项、旧候选、错误回执或跳过均拒绝 |

两个阶段遇到 Integrity 错误、缺失证据或非 FAIL 的异常判定时均阻塞。修复后的候选获得新的快照、attempt 和回执。旧 PASS 不继承，预算由冻结契约限制。

## 停止条件

出现以下情况时应停止推进并保留证据。

- BASE 或 TARGET 入口、配置、数据、tokenizer 或权重无法确定。
- 冻结输入、候选快照、Job 或回执身份不一致。
- GPU 分配、隔离、存储或预算没有所有者批准。
- 作业提交结果不确定，取消后资源释放未确认。
- 比较指标没有定义、低于所需样本覆盖或出现重复、冲突记录。
- 当前结果只能由 CPU 夹具、模拟 GPU 或历史回执支撑。

当前 Workflow 遇到 ERROR 会阻塞。开始新尝试前须核对失败原因、清理状态和剩余预算。其他失败交给任务所有者决定，不通过放宽门槛换取 PASS。

## 真实案例的解释

GigaBrain 0.7 的 8 卡 A2D 短程训练提供了历史正式验收记录。该记录证明归档任务、候选、受保护 TARGET、逐值比较和 Judge 回执链在冻结身份下可以回放。

这份记录不是当前源码树的重新验收。归档缺少完整候选快照、部分冻结输入和可验证的补丁到候选映射，因此当前交付状态是 `BLOCKED`，当前验收是 `NOT_PROVEN`。案例覆盖 A2D 短程训练，不覆盖 Eval、性能、长训或断点恢复。

## 运行时责任

任务所有者负责批准任务契约、GPU 用量、环境、挂载资产、候选写入范围和清理方式。Runtime 或部署侧负责候选快照、受保护存储、身份隔离、调度与作业查询。Judge 只读取受保护记录和产物。

本仓库不自动创建 GPU 集群、生产 sandbox、多租户账户、长训 checkpoint 服务或外部消息。
