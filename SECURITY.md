# 安全问题反馈

[返回首页](README.md) · [English](#reporting-a-security-issue)

本项目包含 Windows 启动器、游戏窗口采集和真实键鼠控制。以下情况请优先按安全问题处理。

- 未经确认就启动了实战控制，或窗口失焦、退出、手动接管后仍有按键持续按下。
- 解压或导入数据时写入了指定位置之外的文件，或改动了其他玩家的记录、封版库。
- 程序泄露本机路径、原图、个人数据，或组件与发布清单不一致。

## 发现问题时

1. 如果有异常输入，先切出游戏，让程序失去前台操作条件，再点 **停止并保存**。如果控制仍未解除，请停止使用该版本。
2. 校验失败时保留原文件和期望摘要，暂停运行对应程序。请勿关闭系统防护或跳过校验。
3. 只记录必要信息，包括版本、来源、操作系统、复现条件、预期行为、实际结果和影响范围。隐去账号名、绝对路径、窗口标题中的个人信息及其他凭据。

## 如何私下报告

如果仓库的 **Security → Advisories** 页面显示 **Report a vulnerability**，请通过该入口提交。可参考 [GitHub 的私密报告说明](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)。

如果入口尚未开放，可以在普通 Issue 中仅请求维护者提供私密联系渠道。请等私密渠道可用后再发送细节。不要在公开 Issue、讨论或 PR 里附上可利用的复现步骤、原始日志、游戏资源或存档。

## Reporting a security issue

For unintended input, switch away from the game and request **停止并保存**. Stop using the affected build if controls remain active or integrity checks fail. Use **Security → Advisories → Report a vulnerability** when available. Otherwise, ask for a private contact channel without describing the issue publicly. Share the affected build, conditions, observed impact and a minimal redacted reproduction privately. Do not publish logs containing personal information, game saves or credentials.
