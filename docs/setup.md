# 安装与验证

[项目首页](../README.md) · [离线样例](../examples/README.md) · [实机控制](../training_mod/README.md)

如果拿到的是已经打包好的 Windows 程序，请直接阅读[便携版使用说明](windows-portable.md)。下面介绍从源码运行的方法，命令均在仓库根目录的 PowerShell 中逐条执行。

| 目标 | 准备内容 | 能验证什么 |
| --- | --- | --- |
| 看懂日志 | 源码和 Python 3.11+ | 读取两场按键、第五场两套预警和整场统计 |
| 重算防御 | 上一项、NumPy、OpenCV 和独立权重包 | 从样例的数值特征开始重算 408 帧，逐帧比较分数和预警 |
| 跑项目测试 | Windows x64、完整 Python 依赖 | 检查时序、选招、复盘与控制逻辑。缺少专用资源时跳过相应集成测试 |
| 实机练习 | 下述 PC 1.06、本机资源、捕获依赖、标色包和识别参考图 | 在指定游戏环境中捕获画面、操作、记录并学习 |

**仅克隆源码就能查看记录。** 模型包只提供防御相关参数。完整的经验库、历史动作学生、游戏资源与实战录像未随仓库分发。即使使用相同权重，新建的经验库也无法复原第五场所有选招。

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

控制器单元测试在缺少本机素材时使用临时低分网络和合成图，测试结束即清除。依赖特定部署权重、地图与整套视觉包的用例会明确显示 `skipped`。已有文件损坏时仍会报错。测试不启动游戏。

### 可选的权重安装

想跑涉及正式权重的集成测试，或要接入实机时，再执行本节。将 `AiforSekiro-R3-weights.zip` 放到仓库根目录，使用一份干净的工作副本。

```powershell
python -B -m examples.install_weights ".\AiforSekiro-R3-weights.zip"
```

安装器先按[清单](../examples/weights.sha256)检查四份模型和校准文件，再确认所有目标路径均为空。v1.0.0 的权重 ZIP 另附[数据许可](../DATA_LICENSE.md)，安装器会核对这份声明。任何目标文件已存在时，安装器都会停止。共享权重保持冻结，永真专属包匹配正向标色、倍率未记录的设置。重新运行测试可检查真实模型的加载和路由。

## 实机前还缺哪些材料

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

3. **本机资产**　下表列出项目构建时读取的材料。请自行准备可合法使用的本机文件。仓库不提供游戏解包工具、私有索引、原始地图、第三方二进制或原版游戏图像。

| 路径 | 用途 |
| --- | --- |
| `enemy_weapon_checker/package/` | [紫色标记资源](../enemy_weapon_checker/README.md)，含 `chr` 和 `other/systex.tpf.dcx` |
| `pose_capture/package/parts/` | [透明狼外观](../pose_capture/README.md)，只取 `parts`，避免覆盖武器标色 |
| `.build/weapon-tools/` | 构建准备包括 Yabber 1.3.1 对应的 `SoulsFormats.dll` 和 `Data2.index`。重新做角色资源还需要 `Extract.cs` 及五份归档索引 |
| `.build/training-loop/audit106/` | PC 1.06 的 19 份 `<map_id>.emevd`，须与[地图清单](../training_mod/reflections-106.sha256)相符 |
| `outputs/teacher-live/run-8441-17528/student/` | 危字模板取自 `00001205.jpg` 与 `00002034.jpg`。两张均为 960 × 540，原始裁剪中心分别为 (453, 265)、(478, 305)。[代码](../enemy_vision/exploration.py)按固定坐标裁出 56 × 56 区域。替代图须自行对齐和验证 |

4. **构建和检查**　资源齐全后再运行以下命令。构建依赖 64 位 .NET Framework 编译器和本机游戏提供的解码库。缺少输入时请按报错检查上表，不要关闭校验。

```powershell
python -B ".\training_mod\assemble.py" --front-only
```

```powershell
python -B ".\training_mod\reflection_loop.py" --build
```

```powershell
& ".\training_mod\Shared-Guard.cmd" --front-only --specialist --check
```

最后一条命令只做检查。核对通过后，先看[实机步骤、键位、模拟模式和退出方法](../training_mod/README.md)。实机模式会发送真实输入并产生大量本机录像。若安装条件不全，前两种离线回放仍可独立使用。
