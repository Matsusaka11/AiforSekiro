# 更新记录

[项目首页](README.md) · [v1.0.0 使用说明](docs/releases/v1.0.0.md) · [原始实验记录](docs/battle-prediction/release-r3.md)

## v1.0.0 · 2026-12-31

这是以 R3 封版模型为基础的首个独立源码版本。版本号描述程序与分发材料。R3 表示实战架构，本次整理没有重新训练或替换实战模型。

### 试用与复现

- 源码提供永真第五场的时序图、按键、得分和数值特征。Python 3.11 或以上版本即可读取日志。
- 使用独立权重或 Windows Core 可核对同一段 408 帧的分数和预警。图表由样例重建，预警和实发按键分别展示。
- Windows 客户端使用包内 Python、CPU 训练依赖和 ME3。Core 只开放离线功能。游戏衍生练习文件、实战录像和个人数据库均留在本地。

### 经验与依赖

- 便携版将 33 场封版经验设为只读，并为每名玩家单独保存新评分、训练结果和录像。
- 统一使用 `opencv-python`。采集环境完整锁定 NumPy、OpenCV 和 windows-capture，安装后可运行 `python -m pip check`。
- 原创代码及配套文字使用 MIT。模型、脱敏经验、数值样例和时序图在作者有权授权的范围内使用 [CC BY-NC 4.0](DATA_LICENSE.md)。

### 维护

- 提供可在 GitHub Actions 运行的源码检查和 Windows 测试，覆盖文档链接、依赖版本、离线样例和发布包边界。
- 提供[贡献指南](CONTRIBUTING.md)、[安全反馈](SECURITY.md)和 Issue、PR 模板。
- 发布工具统一整理三个 ZIP、许可、发布说明和校验清单。工具只处理本地文件，不访问 GitHub 或上传内容。

## R3 训练里程碑

永真前三场用于训练专属防御，第四场校准，第五场实战核对。详细结果、模型摘要和适用范围见[实战数据](docs/battle-prediction/release-r3.md)。
