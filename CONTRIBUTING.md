# 参与 AiforSekiro

[项目首页](README.md) · [English](#contributing) · [开发环境](docs/setup.md) · [安全反馈](SECURITY.md)

欢迎从复现样例、修正文档、补充测试或改进模型开始。一个改动尽量回答一个可以验证的问题。你可以先在 Issue 里说明观察到的现象、预期结果和验证方法。

## 提交前怎样检查？

在仓库根目录打开 PowerShell。以下命令只用 Python 3.11 或以上版本的标准库，无需游戏或模型。

```powershell
python -B -S -m examples.replay
```

```powershell
python -B -S -m unittest -v examples.test_replay tools.test_source portable.test_release
```

```powershell
python -B -S -m examples.guard_chart --check
```

在 Git 工作副本里把新增文件加入暂存区后，检查跟踪清单和文档链接。这个检查只读取已追踪路径，忽略个人实战资料。

```powershell
python -B -S tools/check_source.py
```

修改感知、策略或采集时，再按[安装说明](docs/setup.md)准备 Windows x64 开发环境。先运行 `python -m pip check`，再执行完整测试。

```powershell
python -B -m unittest discover -v
```

部分集成测试需要本机权重、原始素材或练习包。请在 PR 中注明跳过的范围。没有这些材料时，可以用合成数据补充测试。公开测试不会启动游戏或控制键鼠。

## 修改模型时请保留哪些证据？

- **输入时间**　说明采集帧率、游戏倍率和比较区间。帧号从 0 开始，区间左闭右开。在线决策只能读取截至当时已确认的画面和坐标。
- **对照条件**　改变门槛、模型或触发方式时，请用相同的输入对比。分别报告评分、预警、实发按键和实际结果。只有离线回放时，标明无法验证另一种操作的战果。
- **学习边界**　战后结论只用于复盘和后续学习。封版经验始终只读，模拟场次不得写入个人经验。保留失焦、手动接管、超时和松键检查。
- **回归样例**　新增数据时请注明来源、适用许可及是否含个人信息。请勿把原始游戏文件、完整录像、真实玩家目录、令牌、存档或大型模型放进提交。

## 说明改动

PR 描述中请给出改动目的、受影响的入口、可复制的复现命令、实际结果和未覆盖的场景。不要公开可被滥用的安全细节，按[安全反馈流程](SECURITY.md)处理。贡献前请核对 [MIT 许可](LICENSE)、[数据与模型许可](DATA_LICENSE.md)和[素材来源](NOTICE.md)。

## Contributing

Small changes with a reproducible example are welcome. Run the standard-library commands above from the Git checkout. The Windows suite needs the [development dependencies](docs/setup.md). State what you tested, what was skipped and why. Preserve the time boundary between predictions and outcomes, the separation of player data and the read-only baseline, and all foreground and input safety checks. Keep raw game files, credentials and personal recordings out of issues and commits. Attribute third-party material and check its redistribution terms.
