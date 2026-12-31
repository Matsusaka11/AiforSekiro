# 构建 Windows x64 便携版

[English user guide](README.en.md) · [使用说明](../docs/windows-portable.md) · [常见问题](../docs/README.md) · [发布前检查](#发布前检查) · [第三方组件](THIRD_PARTY.md) · [许可范围](../NOTICE.md)

以下操作供维护者打包使用。玩家只需解压程序包并打开 `AiforSekiro.exe`。所有命令均从源码根目录的 PowerShell 执行。

## 同类项目怎样交付

| 参考项目 | 采用的做法 | 本项目的选择 |
| --- | --- | --- |
| [ME3 便携版](https://github.com/garyttierney/me3/blob/main/docs/index.md)和[官方打包清单](https://github.com/garyttierney/me3/blob/main/Makefile) | Windows 包使用单独的 `bin` 目录和许可文件 | 固定 0.13.0 的三个运行文件和两份许可，直接按包内路径调用。没有复制安装器、全局配置或标志资源。 |
| [Mod Engine 2](https://github.com/soulsmods/ModEngine2/blob/main/README.md) | 用独立启动器选择模组目录，可配置多组资源。上游已停止开发。 | 通过 ME3 的两个 `--package` 参数分别加载视觉包和练习事件，保留原游戏目录。 |
| [Sekiro Randomizer](https://github.com/thefifthmatt/SoulsRandomizers/blob/master/SekiroRandomizer/README.md) | 分开准备模组、加载器和部分大型资源，在本机生成随机配置。 | 核心包和本地整包区分资源来源。本地整包会预先验证已有的视觉和练习包，玩家不需要额外构建资源。 |
| [Archipelago Sekiro](https://github.com/yenix4/ArchipelagoSekiro/blob/main/worlds/sekiro/docs/setup_en.md) | 使用专门的客户端，并在首次连接时生成本地数据。 | 使用独立的 Windows 客户端。个人记录写到当前账户的本机目录，升级可保留已有记录。 |

这些项目说明了部署方式。游戏资源的再分发与实机自动控制应单独核实授权。

## 准备构建材料

使用 Windows x64、Python 3.14.3、.NET Framework 4.8。建议在全新的源码工作目录构建，不要将已有便携包覆盖到源码根目录。构建程序不会从本机 Python 安装目录收集依赖。

1. 在 `.build\input` 下放置已核对的 `AiforSekiro-R3-weights.zip` 和 `AiforSekiro-R3-experience.zip`。将 [ME3 0.13.0](https://github.com/garyttierney/me3/releases/tag/v0.13.0) 的 Windows x64 文件解压至 `.build\input\me3`，其下应有 `bin\me3.exe`、`bin\me3-launcher.exe`、`bin\me3_mod_host.dll`、`LICENSE-MIT` 和 `LICENSE-APACHE`。构建时会按[固定散列](versions.py)核对。不需要把 ME3 加到 PATH。
2. 首次构建先缓存嵌入式 Python 和 18 个依赖轮子。此步骤从 Python、PyPI 和 PyTorch 下载并按[版本清单](windows-x64.sha256)检查散列。已有的正确文件会复用，不会安装到系统环境。

```powershell
python -B -m portable.fetch --cache ".\.build\windows-cache"
```

3. **仅在重建历史包时需要**。导出工具需要已安装[项目依赖](../requirements.txt)的开发环境和保留在本机的完整 R3 封版记录。下例假设封版项目与当前仓库相邻，且目标文件尚不存在。

```powershell
python -B -m portable.export --project "..\AiforSekiro" --destination ".\.build\input\AiforSekiro-R3-experience.zip"
```

程序会按封版清单核对模型及三个对手的 SQLite 库。历史受击排除和部分延迟收益依赖原录像的事件回执，导出时必须能读取这些历史材料。只有导出清单 SHA-256 与审核版相符时才会写 ZIP。导出只包含数值样本、既有动作学生、策略快照、评分表和清单。原始 SQLite、日志、截图与本机路径不进入经验包。

## 生成程序

每次使用新输出目录。`--destination` 已存在时构建会停止，避免把上一次的资源带进新包。构建结束后会同时留下可运行的 `AiforSekiro` 文件夹、ZIP 和 SHA-256。构建程序会运行无输入自检，并检查 ZIP 的完整性。

### 核心版

打包前将核对过的 `R3Practice.dll` 放在 `.build/native`，或给构建命令增加 `--native` 指定路径。已有同版 Core 时，可运行 `python -B -m portable.import_core .\AiforSekiro-R3-Win64-Core.zip` 导入运行组件。独立编译方法与验收范围见[练习组件](native/README.md)。

```powershell
python -B -m portable.build --cache ".\.build\windows-cache" --history ".\.build\input\AiforSekiro-R3-experience.zip" --weights ".\.build\input\AiforSekiro-R3-weights.zip" --me3 ".\.build\input\me3" --destination ".\outputs\github-release\R3-Core"
```

新版核心包支持离线复算和[首次本机准备](../docs/windows-portable.md#本机生成需要什么)。模型、样例、经验和第三方组件分别保留各自许可范围。打包成功不能代替发布前的许可核对。

### 本地整包

构建本机整包时，另从指定目录读取已生成的 `training_mod\package-monk-front` 和 `training_mod\loop`。如有已核验的 `baseline\warning.bin`，可以沿用该本机参考。否则使用内置的数值模型。构建过程无需原始截图。

```powershell
python -B -m portable.build --cache ".\.build\windows-cache" --history ".\.build\input\AiforSekiro-R3-experience.zip" --weights ".\.build\input\AiforSekiro-R3-weights.zip" --me3 ".\.build\input\me3" --local-assets "..\AiforSekiro" --destination ".\outputs\local-only\R3-Windows"
```

**请将本地整包留在本机。** 仓库收录构建程序和两份实验记录。构建缓存、个人录像、防御网络权重、程序包、游戏资源和数据库都留在 Git 之外。

## 验证

以下命令只做离线测试、预检或显示启动参数，不会控制游戏。`--self-test` 在临时目录训练一个小型分组学生，并用合成输入对防御网络的副本做一轮微调。实机环境检查另需已安装 PC 1.06。

```powershell
& ".\outputs\local-only\R3-Windows\AiforSekiro\Start.cmd" --self-test
```

```powershell
& ".\outputs\local-only\R3-Windows\AiforSekiro\Start.cmd" --check
```

```powershell
& ".\outputs\local-only\R3-Windows\AiforSekiro\Start.cmd" --dry-run
```

若要用封版数值包核对两名玩家隔离、重复入库、教师一致性、个人模型训练及跨版本复算，可执行下面一行。它用临时目录保存测试记录。

```powershell
$env:AIFORSEKIRO_TEST_BASE = (Resolve-Path -LiteralPath ".\outputs\local-only\R3-Windows\AiforSekiro\app\baseline").Path; python -B -m unittest -v enemy_vision.test_release_memory portable.test_player
```

## 在本机验证首次准备

测试时使用空的个人目录。以下命令从源码根目录执行。第一条会提示输入已解压的旧版 Local 启动器所在目录，确认本机导入不依赖开发工具，完成后逐一执行环境检查和启动参数预览。第二条只使用已有缓存。两条命令均不启动游戏。

```powershell
$env:AIFORSEKIRO_DATA = Join-Path $env:TEMP ("R3-verify-" + [guid]::NewGuid().ToString("N")); $program = ".\outputs\github-release\R3-Core\AiforSekiro\Start.cmd"; & $program --prepare --source (Read-Host "请输入旧 Local 启动器所在目录"); if ($LASTEXITCODE -eq 0) { & $program --check; if ($LASTEXITCODE -eq 0) { & $program --dry-run } }
```

```powershell
& ".\outputs\github-release\R3-Core\AiforSekiro\Start.cmd" --prepare
```

在同一个 PowerShell 窗口验证缓存复用，完成后关闭该窗口。测试目录约占 305 MiB。不要将其放进发布目录。完整集成测试可设置 `AIFORSEKIRO_TEST_BASE` 为旧 Local 的 `app\baseline`，设置 `SEKIRO_GAME_DIR` 为自己的游戏目录，再运行 `python -B -m unittest -v portable.test_prepare`。

- [prepare.py](prepare.py) 负责发现、互斥、临时生成、校验、安装与失败保留。[practice_recipe.py](practice_recipe.py) 逐个核对独立原件、旧标色文件和已完成的 Local 文件。[practice_zip.py](practice_zip.py) 只从本机 ZIP 读取清单内的素材。用 `python -B -m training_mod.prepare --list` 可查看相对路径。游戏目录只读。自动查找不到源文件时返回 15，缺少经校验的生成工具时返回 14。只有 `--prepare --fetch-tool` 允许联网请求该工具。
- [practice_tools.py](practice_tools.py) 校验工具、系统压缩库与 C# 生成代码，使用 Windows .NET Framework 编译器。修改生成程序后，先在隔离目录核验实际输出，再更新对应摘要。[recipe.sha256](recipe.sha256) 记录已知的输入和成品摘要，修罗十件外观另有最终输出检查。没有通过整套检查时，ME3 不加载任何新资源。
- [fit_peril_signal.py](../tools/fit_peril_signal.py) 使用开发者自己的独立参考录像和训练场次生成待审阅的数值模型。以 `python -B -m tools.fit_peril_signal --help` 查看参数。用未参加训练的完整原始场次运行 `python -B -m tools.check_peril_signal --help` 所示的对照流程。素材、训练缓存和逐帧日志不公开。指标见[候选版验证记录](../docs/releases/v1.1.0-rc.3.md#验证范围)。

## 两层经验如何进入数据流

`PORTABLE-R3` 标记只出现在便携包的 `app` 目录。普通源码工作副本继续使用项目内的 `outputs`，不会隐式接管玩家目录。便携版通过 [release_memory](../enemy_vision/release_memory.py) 读取已核验的封版经验，通过 [encounters](../enemy_vision/encounters.py) 定位各对手的个人目录。

- `exploration.sqlite3` 只保存玩家新增的评分。封版危招编号的起点用模板文件的 SHA-256 绑定，避免版本变更后把同一编号的得分放到另一招上。
- 个人招式学生先投票。若未能认组，封版学生读取相同的因果窗口。两层学生不能跨层拼接阶段票和分组票。开场所用的学生和策略快照会随本场保存。
- 复盘时，个人教师照常学习。封版教师在同一批动作窗口上用固定样本独立认组。封版招式只有在教师、实战选择和对应回执相符时才会积累个人评分。两套编号分别使用 `A`、`B` 前缀，同一次尝试不能同时计入两层。
- 训练、校准和录像登记只读取个人场次。共享防御与初始训练参数从只读层恢复。新生成的个人专属网络要通过校准才能接替对应的封版专家。

## 发布前检查

GitHub 的源码下载只包含提交中追踪的文件。把 ZIP 放在本机的 `outputs` 下不会自动生成下载附件。请分开核对源码和每一个候选附件。

| 核对对象 | 应检查的内容 |
| --- | --- |
| 源码 | 从干净副本执行 `python -B -S -m examples.replay`，核对第五场 408 帧、共享预警 3 次和专属预警 5 次。检查首页的图片与相对链接。 |
| Core 候选包 | 解压最终 ZIP，给程序一个新的空个人目录。只安装 Steam PC 1.06 时检查 `--prepare`、`--check` 和 `--dry-run`，确认启动参数只有一项已核验的 `--native`。旧包导入模式仍使用两个已核验的 `--package`。离线复算用 `--replay`。 |
| 独立权重、经验包 | 检查文件清单和各自的分发许可。经验包只应含经核对的数值数据、动作识别器和清单。原始数据库、个人路径、按键日志和录像留在本机。 |
| Local 本地整包 | 保留在 `outputs\local-only`，排除整个目录。包里的角色、纹理、可选危字参考和地图事件含有游戏衍生内容。 |

在仓库根目录查看 Git 实际追踪的二进制、数据库和输出文件。当前版本有意保留一个数值样例 `examples/emma-features.npz` 和 `outputs/teacher-audit` 下的两份 Markdown 对照记录。出现其他条目时，逐项核对来源和用途。

```powershell
git ls-files -- "outputs/*" "*.zip" "*.whl" "*.exe" "*.dll" "*.dcx" "*.sqlite*" "*.db" "*.npz" "*.pt" "*.pth" "*.mp4" "*.mkv"
```

先从仓库根目录执行源码检查，再对照上文构建的 Core 包和两份输入 ZIP 生成独立的候选目录。工具只生成本地文件。请使用新目录，已有目录会保留原样。

```powershell
python -B -S tools/check_source.py
```

```powershell
python -B -m portable.release prepare --core ".\outputs\github-release\R3-Core\AiforSekiro-R3-Win64-Core.zip" --weights ".\.build\input\AiforSekiro-R3-weights.zip" --history ".\.build\input\AiforSekiro-R3-experience.zip" --destination ".\outputs\github-release\v1.1.0-rc.3"
```

```powershell
python -B -m portable.release check ".\outputs\github-release\v1.1.0-rc.3"
```

校验会检查三个 ZIP、许可、说明和一份统一的 SHA-256 清单。程序按 `PORTABLE-R3` 识别版本，逐项核对源码、模型、经验、ME3 及内置运行环境。Local 即使被重命名也不会通过。校验失败时请保留报错，在新目录修正并重新构建。

两份数值包都附有 [DATA_LICENSE.md](../DATA_LICENSE.md)。准备候选包时，程序核对旧包中原始数据的摘要，再写入许可声明。兼容旧版数据包不代表可以改变其数值内容。修改依赖或数据许可时，需要重新核对 `portable/versions.py` 中的权重包摘要和 `portable/release.py` 中的运行环境摘要。核对时应从已经验证的输入独立重建，避免仅凭一个来源不明的 ZIP 更新摘要。

发布时只从通过检查的版本目录挑选附件。版本说明见 [v1.1.0-rc.3](../docs/releases/v1.1.0-rc.3.md)，程序、实验材料与依赖分别遵循 [MIT](../LICENSE)、[CC BY-NC 4.0](../DATA_LICENSE.md)及[第三方组件条款](THIRD_PARTY.md)。
