# 直接使用 Clawo 编排内核

[分阶段 Workflow](../../goal/workflow/README.md) 为每次运行启动一个 [Node.js Runner](../../goal/workflow/runner.mjs)，在进程内通过 Clawo 8.6.0 的 `SessionManager` 使用 `RunKernel`。无需启动 `clawo serve` 或监听 TCP 端口。独立的上游 `clawo goal` 示例仍沿用官方 CLI 的服务模式。

## 为什么用 SessionManager

在[固定版本源码](source-review.md)对应的 npm 发行包中，`dist/src/embedded-server.js` 的 Workflow 路由把请求交给 `SessionManager`。`dist/src/session-manager.js` 的 `kernel` getter 按需创建 `RunKernel` 并注册默认执行器。原生 Goal 通过 manager 启动和恢复会话，传递 launcher、sandbox 和 thread。直接使用 manager 可以保留这条路径，避免依赖声明为 private 的 `manager.kernel`。包内模块路径依然属于版本耦合点，集中在 Runner 中导入。

| 操作 | Clawo 调用 | 需要保留的语义 |
| --- | --- | --- |
| 启动 | `workflowStart(spec, {cwd, runId})` | 先写绑定，保留指定 ID 和 spec.contract。应答丢失后只查原 ID |
| 状态 | `workflowStatus(id)` 和 `kernel/store.js` 的 `runIsDetached(run)` | 区分运行、脱离和终态。进程失联不能直接判定可恢复 |
| 证据 | `readEvidence(runDir(id), evidenceId)` | 按指定 ID 读取。缺失即阻塞，继续校验 Judge 回执 |
| 回修 | `workflowSteer(id, text)` | 发送给持有该 run 的活跃实例，检查 steered |
| 恢复 | `workflowResume(id)` | 检查返回 ID 和 `record.resumes?.at(-1)?.contractDrift`，保持预算和原始绑定 |
| 取消与退出 | `workflowCancel(id)`、`shutdown()` | 显式取消后等待终态和资源清理。关闭进程时进行中的运行可被挂起 |

## CPU 验证

环境为 Darwin arm64、Python 3.13.3、PyYAML 6.0.3、Node.js 22.23.3、Clawo 8.6.0。Clawo 包的归档摘要见 [Workflow 安装说明](../../goal/workflow/README.md)。

### 原生 Goal 是否真的执行第二轮

[独立探针](../../tests/workflow/fixtures/kernel-probe.mjs)保留 Clawo 的 Goal、Router、Verifier 和运行级 Contract，仅模拟引擎会话。首次 Gate 失败，修复谓词通过，路由回到同一 Goal。模拟会话只有收到更新后的指令才写入检查所需文件。

| 条件 | Goal 节点访问计数 | 下发目标次数 | 结果 |
| --- | ---: | ---: | --- |
| 无 steer | 4 | 1 | 达到访问上限，运行失败 |
| 活跃实例 steer | 2 | 2 | 第二轮携带原线程 ID，运行 completed / verified，Final Contract 通过并可读取证据 |

同一存储目录下另一个 manager 的 steer 返回 false。仅按命令临时创建 Node 进程无法完成回修。探针可从仓库根目录独立复跑，不需要服务器或模型凭据。

```sh
WORKFLOW_CLAWO_PACKAGE=/path/to/node_modules/@enderfga/claw-orchestrator \
  node tests/workflow/fixtures/kernel-probe.mjs
```

### 独立进程、端口与证据

在 macOS 上同时启动两个仅含命令验证器的工作流。两个 Runner 有不同的 PID，分别在各自的受保护运行目录监听 `runner.sock`。使用 `lsof` 检查两个进程，均未发现 TCP 监听端口。两个工作流都以 `completed / verified` 结束，退出后 socket 消失，离线取回的证据都匹配各自的 run ID。该实验使用真实 Clawo 验证器，没有调用模型或训练。

[集成测试夹具](../../tests/workflow/fixtures/clawo-cpu.mjs)在导入 Clawo 前限制 Node 的监听入口，只允许本次运行的 Unix socket。它替换 Goal 执行器，保留 Runner 启停、Clawo 路由和 Verifier、Python 验证回调以及 Judge。实际部署时不加载该夹具。

### 恢复与取消

- 已绑定的启动请求即使丢失应答也不重新提交。查询只读状态和证据时，若 Runner 在连接后退出，可以从存储重读。验证回调、回修和取消不能用缓存状态冒充在线应答。
- 正常停机后，测试分别恢复到通过和取消到终态。进程被强制停止的测试覆盖了调度提交、Numerics 回执和 Final 回执三个边界，核对恢复后作业没有重复提交、已发布的回执没有被替换。
- 取消请求可在验证进程持有 Workflow 锁时送达。隔离环境中的进程树回收仍需 Linux bubblewrap 测试。操作步骤见[本地 CPU 测试](../local-cpu-testing.md)。

## 运行机制

1. `start` 先写入受保护绑定。Python 通过继承的 socketpair 把 spec、cwd 和 run ID 交给 Node，收到启动确认后释放 `workflow.lock`。进程独立运行，终态后关闭本机 socket。启动应答丢失时不得重复启动。
2. `dispatch` 要求在线持有者确认正在执行的 Verifier。阶段修复通过同一实例的 steer 队列传递。运行目录及凭据仅限可信身份访问，同用户下的 CPU 夹具不能提供正式隔离。
3. `status` 优先查询持有者。进程退出后，短时 Node 进程通过 Clawo 的 `loadRun`、`runIsDetached` 和 `readEvidence` 读取记录。只有确认脱离且仍在预算内的 `resume` 才能重新拉起持有者。取消无需等待执行中的验证进程释放 Workflow 锁。
4. Runner 入口纳入 Workflow 指纹，Node 可执行文件和 Clawo 包路径写入绑定。Python 校验 npm 固定归档内 `dist/src` 下所有 JS 文件的清单摘要。依赖、引擎凭据、隔离和调度仍由部署方负责。旧 HTTP 运行按原始代码和环境继续读取，禁止改写历史绑定。

当前回归入口见[本地 CPU 测试](../local-cpu-testing.md)。真实引擎会话、隔离环境的取消清理和正式 TARGET 验收仍需在部署环境验证。
