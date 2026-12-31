# 跟着第 8711 帧读一次防御决策

[项目首页](../README.md) · [English walkthrough](#english-walkthrough) · [完整数据流](../docs/battle-prediction/README.md) · [离线样例](../examples/README.md) · [训练与复盘](../teacher_training.md)

永真第五场的第 8711 帧，专属模型第一次在样例里请求防御。下一帧的分数更高，预警却变回了 0。沿着这两帧就能看清程序什么时候评分、什么时候请求按键，以及怎样确认按键真的发了出去。

## 先查两张表

从仓库根目录运行下面两条 PowerShell 命令。也可以直接在浏览器里打开[模型分数表](../examples/emma-scores.csv)和[按键记录](../examples/emma-inputs.csv)。这一步无需 Python、游戏或模型。

```powershell
Import-Csv -LiteralPath ".\examples\emma-scores.csv" | Where-Object { [int]$_.frame -in 8710,8711,8712,8834,8835,8836 } | Format-Table -AutoSize
```

```powershell
Import-Csv -LiteralPath ".\examples\emma-inputs.csv" | Where-Object { $_.fight -eq "5" -and $_.frame -eq "8711" }
```

分数表只取自第五场。按键表含两场记录，所以查按键时要同时指定场次和帧号。下表选取两个短片段，分数保留四位小数。`1` 表示这一帧发出了一次新预警。

| 原录像帧号 | 共享分数 | 共享预警 | 专属分数 | 专属预警 |
| ---: | ---: | ---: | ---: | ---: |
| 8710 | 0.0035 | 0 | 0.4951 | 0 |
| **8711** | 0.0013 | 0 | **0.6966** | **1** |
| 8712 | 0.0122 | 0 | 0.8747 | 0 |
| 8834 | 0.4290 | 0 | 0.0002 | 0 |
| 8835 | 0.8061 | 0 | 0.0000 | 0 |
| **8836** | **0.9359** | **1** | 0.0004 | 0 |

**第 8711 帧为什么会触发？** 第五场的永真专属模型使用 0.69 的校准门槛。分数从 0.4951 升到 0.6966，首次达标，[`Alert.step`](guard_forecast.py) 发出一次预警。第 8712 帧仍在同一段高风险时间内，程序就不会重复触发。即使分数中途回落再升高，两次预警也至少要隔 200 毫秒。

**第 8835 帧为什么没触发？** 共享模型的 [`Pulse.step`](guard_sequence.py) 要求连续两次达到 0.76。它在第 8835 帧第一次达标，直到第 8836 帧才发出预警。第五场用专属网络控制防御，所以这次共享预警只留作比较。

**防御键实际按了多久？** 在第二张表里，第 8711 帧的 `guard` 记录给出按下时间 220,227,850 纳秒、松开时间 400,715,750 纳秒。两者相减再除以一百万，得到 **180.49 毫秒**。按键记录能证实这次防御操作。要判定弹反是否成功，还需要对应的交锋证据。

这段样例取自原录像的第 145 至 153 秒，原帧号从 0 开始。第五场平均采集 48.92 FPS，游戏倍率未记录。画面时间 `time_ns` 和按键时间 `press_ns`、`release_ns` 都从片段起点计算。采集可能跳帧，计算间隔请用时间戳。

## 一次防御经过哪些函数？

从 [`examples/replay.py` 的 `reproduce`](../examples/replay.py) 开始读，只需要跟踪四个值。

| 值 | 从哪里来 | 接下来怎么用 |
| --- | --- | --- |
| `baseline.current` | [`SharedStudent.step`](reflection_guard.py) 在过去 440 毫秒内每隔 40 毫秒取一个位置，包含当前时刻，共 12 个时刻，每个时刻 166 项输入。 | 两个网络读取同一份历史。共享网络生成共享分数，专属网络继续计算事件时间。 |
| `prob` | [`Network.forecast`](specialist_guard.py) 和 [`distribution`](guard_forecast.py) 把未来 600 毫秒分成 6 段。 | 每段各有首次掉血和首次仅架势变化的概率，另有一项表示整个时段都没有发生这两类事件。 |
| `risk` | [`risk`](guard_forecast.py) 用 `age_ns` 扣除从画面产生到预测完成已经过去的时间，计算现在按住防御 180 毫秒能覆盖的概率。 | 这个值就是表里的专属分数。0.6966 表示模型估计的风险，不能用它推算实际弹反率。 |
| `suggested` | [`Alert.step`](guard_forecast.py) 结合门槛、这段时间内是否发过预警和上次预警时间，决定本帧是否请求防御。 | 离线样例将结果与记录逐帧比较。实机由 [`guard_control.py`](guard_control.py) 检查窗口、操作权限和时效，再交给[输入模块](guard_input.py)。 |

以第 8711 帧为例，模型算完时画面已过去约 27.65 毫秒。计划按住 180 毫秒，就会覆盖这帧产生后的约 27.65 至 207.65 毫秒。程序假定事件在每个 100 毫秒的区间内均匀分布，所以取第一段概率的 72.35%、第二段的全部概率和第三段概率的 7.65%，相加就得到这一帧的分数。

用封版权重复算这一帧，模型给前三段的事件概率分别是 0.00915024、0.66933894 和 0.26913809。按各段实际覆盖的比例加权，就能还原表中的 0.6966。

```text
0.00915024 × 0.7234825 + 0.66933894 × 1 + 0.26913809 × 0.0765175 ≈ 0.696553
```

## 接下来读哪些模块？

| 问题 | 建议阅读顺序 |
| --- | --- |
| 实战怎样识别对手并选定模型？ | [`teacher_live._route`](teacher_live.py) 调用 [`encounters.key`](encounters.py) 识别对手，再由 [`specialist_control.choose`](specialist_control.py) 选择防御模型。开场记录保存在 `session.json` 的 `routing.guard_selection` 中。 |
| 实战画面和训练输入怎样保持一致？ | [`teacher_stream`](teacher_stream.py) 保存并解码本帧，[`position_pairs`](position_pairs.py) 核对坐标时序，[`guard_sequence`](guard_sequence.py) 只接收当前和过去的观测。[对齐实验](../docs/battle-prediction/r3.md) |
| 动作组还没认出来，能防御吗？ | 可以。[`MotionCue`](motion_policy.py) 在选招时给出动作和阶段线索。[`reflection_guard`](reflection_guard.py) 可以直接用已有的历史窗口评分。 |
| 战中教师什么时候能改变后续选择？ | [`battle_coach`](battle_coach.py) 根据已经结算的结果提出尝试，[`explore_guard`](explore_guard.py) 在后续合适的时机应用建议。[教师规则](../teacher_training.md) |
| 一次挥刀怎样变成下次可认的招式？ | [`swing_cycle`](swing_cycle.py) 找完整挥刀 → [`action_groups`](action_groups.py) 合并反复出现的片段 → [`train_motion`](train_motion.py) 训练动作与阶段识别器。 |
| 两层经验在哪儿合并？ | [`release_memory.opening`](release_memory.py) 汇总选招次数和收益。[`MotionCue`](motion_policy.py) 优先采用个人判断，缺少可靠判断时才用同一段观测查询封版模型。[`group_credit`](group_credit.py) 分开核对个人编号 `A001` 和封版编号 `B001`。 |

## 修改后怎样验证？

从仓库根目录运行。第一条只需 Python 3.11 或以上版本，检查样例文件和回放逻辑。第二条需要配好[开发环境](../docs/setup.md)，覆盖防御窗口、触发、专属模型选择和双层经验。缺少独立封版数据时，依赖实物的集成测试会显示 `skipped`。

```powershell
python -B -S -m unittest examples.test_replay
```

```powershell
python -B -m unittest enemy_vision.test_guard_sequence enemy_vision.test_specialist_guard enemy_vision.test_specialist_control enemy_vision.test_release_memory
```

如果修改了预测逻辑，再按[复算步骤](../examples/README.md#用模型复算)核对 408 帧。样例会先读入 49 帧预热数据，建立片段开始前的历史。评分从 `time_ns >= 0` 开始，后续帧和战后结论都不能用于当时的预测。

## English walkthrough

Follow the first guard press in the fight 5 excerpt. In [the score log](../examples/emma-scores.csv), frame 8711 crosses the Emma specialist’s 0.69 threshold. Frame 8712 scores higher but belongs to the same high-risk interval, so it produces no new alert. The shared guard needs two consecutive scores at or above 0.76. It fires on frame 8836, after first reaching the threshold on 8835.

Only the specialist controlled guarding in fight 5. Look up fight 5, frame 8711 in [the input log](../examples/emma-inputs.csv) to verify the 180.49 ms hold. Whether it deflected the strike requires separate evidence. To trace both models, start with [`reproduce`](../examples/replay.py), then read [`SharedStudent.step`](reflection_guard.py), [`Network.forecast`](specialist_guard.py), [`risk` and `Alert.step`](guard_forecast.py).
