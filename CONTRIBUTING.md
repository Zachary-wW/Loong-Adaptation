# 参与 Loong-Adaptation

请从当前 `main` 创建分支。修复问题时附最小复现或回归测试。接入新模型时先写清楚参考代码、资产类型、训练入口、预期样本语义与验证方式。

## 改动放在哪里

- 案例入口、配置转换、采样规则、采集器、阈值和测试放到 `recipes/<model>/`。参阅[新模型接入](docs/onboarding.md)。
- 修改公共逻辑前先读[架构](docs/design/implementation-plan.md)、[适配目标](docs/design/model-adaptation-goal.md)和[验收协议](docs/contracts.md)。公共模块通过契约读取结果，禁止按模型名分支或导入配方实现。
- 修改领域方法时编辑 [skills/](skills/README.md) 下的源文件。`.agents/skills/` 仅用于发现。

## 本地验证

从仓库根目录执行。建议使用独立 Python 虚拟环境。

```sh
python3 -m pip install -r requirements.txt
./scripts/test.sh core
./scripts/test.sh all
git diff --check
```

`all` 已包含 `core`。CI 使用 Linux、Python 3.13、Node.js 22 和 Clawo 8.6.0。按[本地说明](docs/local-cpu-testing.md)配置 Clawo 和可选的 Linux 隔离测试。在 PR 中记录提交、环境、通过和跳过项。

CPU 样例只验证实现逻辑。真实训练前先与任务所有者确认契约、GPU 预算、不可变输入、新输出目录和清理方式。不要把归档回执标为当前验收。

## 提交前

- 同步更新受影响的命令、文档和版本记录，说明兼容性与迁移路径。
- 检查 `git diff --cached`。不要提交权重、数据、凭据、内网链接、私有路径、原始日志或运行目录。公开 Issue 也应脱敏。
- 报告涉及训练时，分别列出参考输入、目标改动、loss 与可比日志耗时。缺少可比数据时注明限制。

## 发布检查

1. 维护者确认范围、日期、已知限制和迁移说明，更新 [CHANGELOG](CHANGELOG.md)。
2. 检查候选提交的 README 渲染、图表、链接和快速开始命令。等待同一提交的 [CPU tests](https://github.com/Zachary-wW/Loong-Adaptation/actions/workflows/ci.yml) 通过，核对跳过项。
3. 对已验证的提交创建带注释的 `vX.Y` 标签，推送该标签并发布 GitHub Release。说明测试覆盖和未验证部分，区分工具版本与模型验收。
4. 核对远端标签指向和 Release 链接。已发布标签保持不变，修正通过新版本发布。
