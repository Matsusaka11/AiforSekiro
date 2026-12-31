# 统一再战训练（PC 1.06）

[返回首页](../README.md) · [安装与本机依赖](../docs/setup.md) · [离线回放](../examples/README.md)

如果使用 Windows 便携版，请按[启动器说明](../docs/windows-portable.md)操作。下面介绍从源码运行的步骤。先按安装说明准备 PC 1.06、ME3、权重和 `windows-capture==2.0.1`。危字识别模型已内置。本页所有命令从仓库根目录运行，两个 PowerShell 窗口都要使用配置好的 Python 环境。

## 首次准备

推荐直接解压新版 Windows Core 运行。从源码启动时，在配置好的 Python 环境中执行下面的命令。程序从同版 Core ZIP 导入已核验的练习组件、ME3 和权重。游戏加载时自动应用练习效果。已有旧版 Local 的用户也可按[安装说明](../docs/setup.md#实机前还缺哪些材料)迁移。

```powershell
python -B -m portable.import_core .\AiforSekiro-R3-Win64-Core.zip
python -B -m training_mod.prepare
& ".\training_mod\Play-Loop.cmd" --dry-run
```

源码启动器和采集程序共用 `outputs/practice/pc106-r3-front-1/`。没有该目录时仍兼容旧的 `training_mod/package-monk-front` 和 `training_mod/loop`。损坏的缓存必须先修复。三种模组都不会写进游戏安装目录。

## 破戒僧的薙刀

弦一郎拔刀时，握柄朝刀尖的一侧是主要标记区域。破戒僧的长柄武器向握持点两侧延伸。R3 的练习包在生成角色资源时，仅将握柄箍朝刀尖的一侧标为紫色，柄尾保留原色。`--front-only` 向模型声明当前标色条件。它不会在普通游戏中自动替换贴图。

## 连续测试再战

R3 将经验写入独立目录 `outputs/teacher-memory-r3/`。它沿用共享防御，启用单次挥刀分组和战中教师。首次运行时，尚无本机经验的对手从空库开始。

R3 已取消锁定点忍杀红点引发的 5 秒停手。危字和近镜头大面积红光遮挡仍会检查。

[Shared-Guard.cmd](Shared-Guard.cmd) 会在游戏前台操作狼。你选择再战并锁定敌人，程序确认目标后自动开始。切出游戏或手动操作时，程序会松开按键。恢复前台战斗后会重新确认交战。启动时不用按 V。

先用这条命令检查模型、地图、练习事件、经验库和鼠标位置检查所需的窗口接口。它只查询窗口范围，不启动游戏、采集画面或发送按键。

```powershell
& ".\training_mod\实战训练.cmd" --front-only --specialist --check
```

保持 Steam 运行，先退出原有游戏。在第一个 PowerShell 窗口中启动正向标色版。它保留透明狼和循环回血，只给破戒僧薙刀从握柄箍到刀尖的一段标紫。

```powershell
& ".\training_mod\Play-Loop.cmd" --front-only
```

另开一个 PowerShell 窗口启动[专家入口](#专家入口怎样选择防御网络)。`--front-only` 声明游戏正在使用正向标色包，程序据此选择专属防御权重。若省略，程序只匹配标色未知的记录。**第一次接入时请先按下文加上 `--simulate` 进行观察。以下命令会发送真实输入。**

```powershell
& ".\training_mod\实战训练.cmd" --front-only --specialist
```

在游戏里选择再战，锁定对手后松开操作键。请用 16∶9 窗口，保留战斗界面。训练程序会在连续两次世界更新中核对身份。游戏内的攻击、防御、垫步、跳跃和锁定键应依次设为鼠标左键、鼠标右键、空格、Shift 和 U。程序用 WASD 移动，向前跳时会同时按 W 和 Shift。

[实战训练.cmd](实战训练.cmd) 和 [Shared-Guard.cmd](Shared-Guard.cmd) 启动同一套程序。共享权重缺失或校验失败时程序会退出。如果想让共享模型一直负责防御、接近和选招，可改用这条命令。

```powershell
& ".\training_mod\实战训练.cmd" --front-only
```

共享防御权重已冻结。每位对手的专属网络都从共享权重的副本开始训练。战后训练会根据留出片段上的表现逐步降低学习率。第一场有效实战后可以训练，等另有一场实战校准门槛后才记录防御建议。

在默认模式下，专属网络在每帧操作结束后读取相同的输入，独立记录建议。专属包缺失或损坏时，共享防御照常工作。

程序能识别 19 个再战入口。17 个常规目标允许自动操作。三猿和樱龙只录制观察，不发送按键，也不写入正式经验库。切换对手时，等上一场复盘完成，控制台重新出现“等待游戏”后再进入下一场。控制台显示的“实战训练”意味着接下来会发送真实按键，核验通过后会更新该对手的经验。

如果想自己操作并保留录像，可以用下面这条命令模拟专家入口。程序会按同一规则选模型，但不会发送按键、训练网络或写入正式经验库。

```powershell
& ".\training_mod\实战训练.cmd" --front-only --specialist --simulate
```

### 专家入口怎样选择防御网络

使用 `--specialist` 时，每场开头都会核对对手、涂装和游戏倍率。上面的 `--check` 会按同一规则列出每位对手当前可用的防御网络。控制台与战斗显示框会标明本场的防御来源。

| 开场条件 | 控制台提示 | 本场使用的模型 |
|---|---|---|
| 已有匹配且通过独立校准的权重 | `[专属防御]` | 该对手的专属模型负责防御。控制台显示门槛和权重摘要 |
| 暂无匹配的权重 | `[共享防御]` | 共享模型连续两次达到 0.76 才请求防御。教师会用核验通过的实战训练专属模型 |
| 已训练，尚未独立校准 | `[共享防御]` | 专属模型只记录概率。等另一场实战通过校准，下次进入该再战就能自动接管 |
| 三猿或樱龙 | `[仅观察]` | 只录制和复盘，不发送按键，不更新正式经验库 |

每场都固定使用开场选定的模型。练习回血不会切换模型。换人后程序会松开按键、保存和复盘上一场，再等待下一场。即使切回同一位对手，程序也会重新读取其最新权重。相同血条名称的不同再战各用自己的经验库。如果对应路径下的权重损坏、身份不符或校准数据不合格，程序会在发送本场按键前退出。

专属网络根据未来 600 毫秒内首次掉血或单独架势变化的概率，估计现在按住 180 毫秒能覆盖的风险。第一次达到门槛即可请求按下右键。原有前台检查、手动接管、画面超时和强制松键继续生效。接近和选招仍读共享分数。按键和经验更新规则与普通实战相同。

### 单场试用专属防御

如果只想验证一场已校准的专属防御，可以改用下面这条命令。无法启用对应专家时程序会直接退出。成功接管后，程序会在换人或本场结束时保存复盘并退出。

```powershell
& ".\training_mod\实战训练.cmd" --front-only --specialist-only
```

### 核对显示框和按键来源

显示框读取动作学生刚用过的同帧特征。画面断开时会清空独立识别的编号。动作识别器出错时，显示框继续显示防御、操作和选招时实际采用的编号。程序会把这个错误写入 `session.json` 的 `battle_hud.recognition_error`。若整个显示框失败，查看 `battle_hud.ready` 和 `battle_hud.error`，可以分辨启动故障和运行中退出。

`session.json` 的 `routing.guard_selection` 记录启动选项和选择原因。常规再战的 `guard_test.reflection.mode` 记录实际防御来源，`specialist` 表示专属，`shared` 表示共享。是否实发由 `guard_test.live_input` 记录。`routing.specialist` 只记录普通动作分组是否参与选招。具体到某一帧，可查 `teacher/actions.jsonl` 的 `guard_owner`、`request` 和 `result`。

### 停止并保存

在训练窗口按 Ctrl+C，或另开一个 PowerShell 窗口运行下面的命令。如果程序已经开始复盘，请用这条命令等本场保存完再退出。

```powershell
& ".\training_mod\Shared-Guard.cmd" --stop
```

### 查看结果

控制台会显示防御结果。每场记录保存在 `outputs/teacher-live/run-*/`，不再自动生成 HTML。专属防御接管时，`combat/reflection-guard.json` 会分别保存共享提醒、专属提醒和按键回执覆盖的次数。共享建议没有实发。实际防御后没有匹配到掉血或架势变化，也可能是狼防住了攻击。

检查新架构时，再看 `exploration-learning/coaching.json` 中建议了哪一招、是否实际执行、何时撤销。用 `combat/swing-cycles.jsonl` 对照挥刀、经过与收尾。已有动作学生时，`combat/action-students.json` 的 `summary.at_choices.combined` 显示联合判断能否重现。出现 `mismatches` 非零时先检查画面与时钟。教师无法核对的时刻单独计数。

要按对手查看专属和共享各自实际发出过防御按键的场次，可以运行这条命令。

```powershell
python -B -m enemy_vision.reflection_review --status
```

用下面这条命令查看最近一场已保存的防御报告。

```powershell
python -B -m enemy_vision.reflection_review --latest
```

如果原图齐全，可以按录像顺序重算共享防御并核对按下和松开的回执。若本场载入了专属网络，程序也会用开场快照复算它的分数和建议。这条命令只读取本地文件，不启动游戏，也不覆盖报告和经验。

```powershell
python -B -m enemy_vision.reflection_review --verify-latest
```

[架构和模型约束](../docs/battle-prediction/README.md) · [教师何时更新经验](../teacher_training.md) · [环境和资源准备](../docs/setup.md)
