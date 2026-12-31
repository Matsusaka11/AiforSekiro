# AiforSekiro

[中文](README.md) · [Windows guide](portable/README.en.md) · [Replay](examples/README.md) · [Evaluation](docs/battle-prediction/release-r3.md) · [Code walkthrough](enemy_vision/README.md#english-walkthrough)

AiforSekiro learns when to guard in *Sekiro: Shadows Die Twice* boss rematches. Practice on your own or let the agent learn opponent-specific timing from past fights.

## [Download for Windows x64 (318.5 MiB)](https://github.com/Matsusaka11/AiforSekiro/releases/download/v1.1.0-rc.3/AiforSekiro-R3-Win64-Core.zip)

**v1.1.0-rc.3 pre-release** · [Release notes](https://github.com/Matsusaka11/AiforSekiro/releases/tag/v1.1.0-rc.3) · [SHA-256 checksums](https://github.com/Matsusaka11/AiforSekiro/releases/download/v1.1.0-rc.3/SHA256SUMS.txt) · [Launcher screenshot](docs/media/windows-core.png)

With Steam PC 1.06 installed, you only need the **Core ZIP** above. It includes the runtime, practice module, weights and experience from 33 fights. No separate assets, Python installation or training are required. **Code → Download ZIP** contains the source only.

1. Back up your save. Open Steam and close the game. Extract the whole ZIP to a fresh folder, keeping the `app` directory.
2. Open `AiforSekiro.exe`. When the launcher shows “可以启动练习”, select **启动练习** (Start practice). If detection fails, use **选择游戏** to select `sekiro.exe`.
3. Choose an unlocked rematch and lock on. You can play manually. See the [controls and stop instructions](portable/README.en.md#local-practice) before enabling AI input.

The practice module marks selected enemy weapons purple, hides Wolf and adds repeatable healing at low health during combat. Quit and launch the game normally through Steam to return to the original game.

> A stock install reached the title screen and loaded the purple texture. In-combat weapon rendering, Wolf's transparency and repeated healing still need live verification. [Validation notes](docs/releases/v1.1.0-rc.3.md#english-quick-start)

Without the game, choose **离线回放** (Offline replay) to run both guard models on the same 408 frames from Emma fight 5. Source users can [read the recorded decisions](#try-the-replay).

## When would each model guard?

![Eight seconds from Emma fight 5. The shared model raised three alerts and the specialist raised five. Gold bars mark five recorded guard holds.](docs/media/guard-timing.svg)

Both models saw the same 408 observations from seconds 145–153 of fight 5. Dashed lines show the thresholds. Circles mark new alerts. Only the specialist controlled guarding. The first recorded hold started 0.220 seconds into the excerpt. A press alone cannot confirm a successful deflection. The plot comes from the [scores](examples/emma-scores.csv) and [input records](examples/emma-inputs.csv).

## What changed over five fights?

| Emma practice fight | Guard controller | Wolf HP bars lost/min | Attacks/min | Emma maximum HP lost/min |
| --- | --- | ---: | ---: | ---: |
| 1 | Shared | 7.59 | 14.25 | 3.21% |
| 4 | Shared, specialist logging only | 7.44 | 16.59 | 4.50% |
| 5 | Emma specialist | **4.43** | **22.83** | **15.93%** |

Each rate uses the full duration of authorized combat. The practice mod restores health, so cumulative damage can exceed one full HP bar. The action recognizer and policy memory also changed before fight 5. These outcomes cannot isolate the effect of the specialist. Capture rates were 48.25, 48.58 and 48.92 FPS. Game speed was unrecorded.

## Try the replay

Run this from the repository root with Python 3.11 or newer. It only uses the standard library and never sends game inputs.

```powershell
python -B -S -m examples.replay
```

Look for this line in the output.

```text
Same 408 frames of #5  |  shared alerts 3, specialist alerts 5
```

This command reads the recorded scores and inputs. The two models raised their alerts at different times. Only the specialist controlled guarding in fight 5. With the separate R3 weight archive you can also [recompute both sets of scores](examples/README.md) and check every alert.

## How it learns

1. **Perception** combines captured frames with position samples already available when each frame was captured. Practice uses purple weapon markers and a transparent Wolf.
2. **Guard timing** uses 12 observations spanning 440 ms. The shared network needs two consecutive scores at or above 0.76. The Emma specialist predicts the first HP or posture event over six 100 ms bins, then estimates the risk covered by a 180 ms hold.
3. **Action selection** uses the shared score, recognized swing phases and past choices. A teacher can suggest bounded experiments during combat using outcomes that have already settled.
4. **Post-fight review** checks inputs and outcomes, clusters repeated movements and updates each opponent’s memory. A specialist must pass calibration on a separate fight before it can control guarding.

## What a new player inherits

Both Windows builds include a read-only R3 snapshot. Both builds can use it after the practice files pass verification. A new profile starts with zero personal fights and can already use the Emma specialist that controlled fight 5.

| Opponent | Recorded fights | Scored choices | Initial guard controller |
| --- | ---: | ---: | --- |
| Genichiro Ashina | 17 | 3,642 | Shared |
| Corrupted Monk (illusion) | 11 | 1,106 | Shared |
| Emma | 5 | 1,086 | Emma specialist |

New scores, recordings and personal models go under `%LOCALAPPDATA%\AiforSekiro\R3`. A personal specialist takes priority once it passes calibration on a separate fight. See [backups and upgrades](portable/README.en.md#backups-and-upgrades).

## Scope and evidence

The R3 archive covers 33 practice fights, 608,994 frames and 5,834 scored choices. The router recognizes 19 rematches. The Folding Screen Monkeys and Divine Dragon are observation-only. The other 17 routes support control, with live evidence available for the three opponents above.

Live practice uses Windows, Steam PC 1.06, Windows Graphics Capture and read-only observations. Core includes the practice module, ME3 and weights. The standalone source archive omits the executable, game data, personal experience databases and guard networks. See [setup instructions](docs/setup.md).

Further reading in Chinese covers the [model architecture](docs/battle-prediction/README.md), [teacher feedback](teacher_training.md), [guard timing study](docs/battle-prediction/guard-trigger.md) and [build and release checklist](portable/README.md).

## Participation and licensing

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Scope and third-party rights](NOTICE.md)

Original code and prose use the [MIT License](LICENSE). The numeric sample, timing chart, weights and historical snapshot use [CC BY-NC 4.0](DATA_LICENSE.md) for the rights the author controls. Credit the author and use those materials only for noncommercial purposes. The repository excludes game footage and practice assets. This independent project is unaffiliated with the game’s developers and publishers.
