# 安装与验证

[项目首页](../README.md) · [离线样例](../examples/README.md) · [实机控制](../training_mod/README.md)

如果拿到的是已经打包好的 Windows 程序，请直接阅读[便携版使用说明](windows-portable.md)。下面介绍从源码运行的方法，命令均在仓库根目录的 PowerShell 中逐条执行。

| 目标 | 准备内容 | 能验证什么 |
| --- | --- | --- |
| 看懂日志 | 源码和 Python 3.11+ | 读取两场按键、第五场两套预警和整场统计 |
| 重算防御 | 上一项、NumPy、OpenCV 和独立权重包 | 从样例的数值特征开始重算 408 帧，逐帧比较分数和预警 |
| 跑项目测试 | Windows x64、完整 Python 依赖 | 检查时序、选招、复盘与控制逻辑。缺少专用资源时跳过相应集成测试 |
| 实机练习 | Steam PC 1.06 和同版本 Windows Core | 在已解锁的再战中使用紫色武器、透明狼和循环回血。源码运行另需建立 Python 环境。 |

**仅克隆源码就能查看记录。** 源码带有危字识别模型。防御参数可从独立权重包或同版 Core 导入。源码从空的个人经验库起步，单独把经验 ZIP 放在项目旁边不会载入历史。要直接沿用三位对手的封版经验，请使用 Windows Core。

## 快速验证

```powershell
python -B -S -m examples.replay
```

```powershell
python -B -S -m unittest examples.test_replay
```

仅需复算模型时，按[样例说明](../examples/README.md)安装两项依赖并直接读取 ZIP。无需安装 PyTorch。

## Windows 开发环境

v1.0.0 在 Windows x64 上使用 CPython 3.14.3、NumPy 2.4.4、OpenCV 5.0.0.93 和 PyTorch 2.11.0。防御推理使用 NumPy，战后微调使用 CPU。完整版本清单见 [requirements.txt](../requirements.txt) 和 [examples/requirements.txt](../examples/requirements.txt)。

请在新环境中按以下顺序安装。回放和窗口采集现在共用 `opencv-python`。如果旧环境已装过 `opencv-python-headless`，请保留旧环境并另建一个虚拟环境。两种包共用 `cv2` 名称，[OpenCV 的安装说明](https://pypi.org/project/opencv-python/)建议同一环境只装一种。

```powershell
python -m venv .venv
```

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\requirements.txt"
```

让后续批处理脚本也能在当前 PowerShell 窗口中使用该环境。每个新窗口都需要执行一次。

```powershell
$env:Path = (Resolve-Path -LiteralPath ".\.venv\Scripts").Path + ";" + $env:Path
```

```powershell
python -B -m unittest discover -v
```

控制器单元测试在缺少本机素材时使用临时低分网络和合成输入，测试结束即清除。依赖特定部署权重、地图与整套视觉包的用例会明确显示 `skipped`。已有文件损坏时仍会报错。测试不启动游戏。

### 可选的权重安装

想跑涉及正式权重的集成测试，或要接入实机时，再执行本节。将 [`AiforSekiro-R3-weights.zip`](https://github.com/Matsusaka11/AiforSekiro/releases/download/v1.1.0-rc.3/AiforSekiro-R3-weights.zip) 放到仓库根目录，保留 ZIP 原样。

```powershell
python -B -m examples.install_weights ".\AiforSekiro-R3-weights.zip"
```

安装器按[清单](../examples/weights.sha256)核对 3 份模型、1 份校准文件和 v1.0.0 附带的[数据许可](../DATA_LICENSE.md)。已安装且内容相同的文件会跳过。遇到不符合清单的安装目标，程序会在写入前报错。

永真的封版模型保存在 `outputs/r3-baseline/emma/`。个人模型写入 `outputs/teacher-memory-r3/emma/`。选择 `--specialist`、正向标色且未指定倍率时，第一次训练后仍使用封版模型。等个人模型通过另一场实战的校准，下一场才会切换。

**从 v1.0.0 升级**　原来装在个人目录的封版模型可按摘要识别，后续个人文件会加 `personal-` 前缀。若旧文件已被个人训练覆盖，重新运行上面的安装命令即可补回封版模型，已有个人模型保留。

## 实机前还缺哪些材料

用 [Windows Core](https://github.com/Matsusaka11/AiforSekiro/releases/download/v1.1.0-rc.3/AiforSekiro-R3-Win64-Core.zip) 可以直接[启动练习](windows-portable.md#第一次运行)。如果要运行自己的源码，请解压源码，将同版 Core ZIP 放在仓库根目录。以下配置供开发者使用。

1. **正式游戏和启动器**　使用 Steam PC 1.06、Mod Engine 3、16∶9 窗口。默认检查 Steam 常规安装目录，启动器从 `PATH` 查找。也可以用下面两条命令在当前窗口指定实际路径。路径只在本机输入，不写入项目。

```powershell
$env:SEKIRO_GAME_DIR = (Resolve-Path -LiteralPath (Read-Host "请输入包含 sekiro.exe 的游戏目录")).Path
```

```powershell
$env:ME3 = (Resolve-Path -LiteralPath (Read-Host "请输入 me3.exe 的完整路径")).Path
```

2. **窗口采集**　单独安装带哈希的 Windows Graphics Capture 依赖。程序会核对 `windows-capture==2.0.1`。已有旧版 `.build/capture-deps/site` 时，程序优先搜索该目录。

```powershell
python -m pip install --only-binary=:all: --require-hashes -r ".\training_mod\capture-requirements.txt"
```

检查依赖并验证采集组件可以导入。第二条命令只查询类名，不会读取游戏窗口。

```powershell
python -m pip check
```

```powershell
python -B -c "from enemy_vision.wgc import capture_class; print(capture_class().__name__)"
```

3. **从 Core 导入运行组件**　执行下面两条命令。程序只读取通过校验的 ME3、练习组件和权重文件。练习组件保存在 `.build/native` 下。已有个人模型不会被覆盖。Steam 游戏保持原样。

```powershell
python -B -m portable.import_core .\AiforSekiro-R3-Win64-Core.zip
python -B -m training_mod.prepare
```

**可选的旧包迁移**　如果已有 Local 包或独立原件，下面的命令可以列出 110 个输入路径。新用户可直接前往第 4 步。

```powershell
python -B -S -m training_mod.prepare --list
```

| 本机已有的文件 | 给 `--source` 的路径 |
| --- | --- |
| 已有 R3 Local | 旧启动器所在目录，或原来的 `AiforSekiro-R3-Win64-Local.zip` 文件 |
| 经许可使用的 PC 1.06 独立文件 | 包含 `chr`、`parts`、`other`、`event` 的根目录，或这四个目录位于顶层的 ZIP |
| 正常安装的 Steam PC 1.06 | 省略 `--source`，直接使用随包组件。 |

允许在同一套目录里混用原件和已经通过版本核对的 R3 成品。清单中的 `chr/c9001.chrbnd.dcx` 只在需要重做敌人模型时才会使用。地图可用对应的 `.emevd`、`.emevd.dcx` 或已核验的练习地图。完整原件生成需要 Windows x64 .NET Framework 4.8、游戏自带的压缩库和 [Yabber 1.3.1](https://github.com/JKAnderson/Yabber/releases/tag/1.3.1) 中的库。把原版 `Yabber.1.3.1.zip` 放在素材目录里或素材 ZIP 旁边，也可在准备命令末尾加 `--fetch-tool` 允许下载。导入完整 Local 不需要下载工具。

```powershell
python -B -m training_mod.prepare --source (Read-Host "输入素材目录或本机 ZIP 的完整路径")
```

也可以把四个目录或原名 Local ZIP 放入项目根目录的 `sources`，再运行 `python -B -m training_mod.prepare`。无法识别所选旧包或安装不完整时可能返回 15，缺少生成工具时返回 14。生成器只读取清单中的游戏素材，跳过素材 ZIP 中的程序和脚本。校验通过后会把 90 份外观和 19 张地图写入 `outputs/practice/pc106-r3-front-1/`。请将素材和生成物留在本机。

4. **检查准备结果**　以下命令依次校验练习包、预览 ME3 离线加载位置和核对采集与防御组件。三条命令都不启动游戏。

```powershell
python -B -m training_mod.prepare --check
& ".\training_mod\Play-Loop.cmd" --dry-run
```

```powershell
& ".\training_mod\Shared-Guard.cmd" --front-only --specialist --check
```

核对通过后，先看[实机步骤、键位、模拟模式和退出方法](../training_mod/README.md)。实机模式会发送真实输入并产生大量本机录像。若安装条件不全，前两种离线回放仍可独立使用。
