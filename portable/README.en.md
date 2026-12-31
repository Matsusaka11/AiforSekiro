# AiforSekiro for Windows

[Project overview](../README.en.md) · [v1.0.0 notes](../docs/releases/v1.0.0.md#english-quick-start) · [中文使用说明](../docs/windows-portable.md) · [Build instructions in Chinese](README.md) · [Third-party components](THIRD_PARTY.md) · [Usage restrictions](../NOTICE.md)

## Choose a starting point

| Files you have | What you can do |
| --- | --- |
| Source from GitHub | Open PowerShell in the folder containing `examples` and run `python -B -S -m examples.replay` with Python 3.11 or later. It reads the recorded decisions. The source archive omits the Windows executable and trained weights. |
| `AiforSekiro-R3-Win64-Core.zip` | Run the two guard networks on the sample, verify the bundled models and run a small CPU training test. Live controls are disabled. |
| `AiforSekiro-R3-Win64-Local.zip` | Includes the practice assets for authorized local use. Keep this archive private. It contains game-derived files. |
| `AiforSekiro-R3-experience.zip` | Historical numeric data for building the app. Both Windows builds already contain this snapshot. Leave your personal data folder untouched. |

The Windows builds include Python, CPU training libraries and ME3. You do not need a separate Python installation, CUDA or Docker. The launcher requires 64-bit Windows and .NET Framework 4.8.

The source code and prose use the MIT License. The bundled weights, sample and historical experience are covered by [CC BY-NC 4.0](../DATA_LICENSE.md) to the extent of the author's rights. Retain attribution and use those materials only for noncommercial purposes.

## First run without the game

1. Verify the ZIP against the SHA-256 supplied with the build. The launcher is unsigned. Use a trusted copy and keep Windows security protections enabled.
2. Extract the entire archive to a short local path. Keep the `app` folder beside `AiforSekiro.exe`.
3. Open `AiforSekiro.exe` and select **离线回放** in section 03. The screenshot below shows the Core build.
4. Look for `Verified both scores and alerts on 408 frames`. The verifier warms up on 49 earlier observations, then compares both sets of scores and alerts against the recorded values. It starts from numerical features and sends no game inputs.

![Core launcher with the offline replay button in the third section, immediately left of the personal folder button.](../docs/media/windows-core.png)

To check CPU training as well, open PowerShell in the directory containing `Start.cmd` and run this command. It uses temporary data and leaves your personal experience untouched.

```powershell
& ".\Start.cmd" --self-test
```

## Reading the Chinese controls

| Button | Meaning | What happens |
| --- | --- | --- |
| 离线回放 | Offline replay | Recomputes the guard decisions in the Emma sample. |
| 打开个人目录 | Open personal folder | Opens the location of your recordings, models and scores. |
| 选择游戏 | Select game | Choose your Steam installation’s `sekiro.exe` if discovery fails. |
| 环境检查 | Check setup | Verifies the executable, practice assets, loader, models and capture components without starting the game. |
| 启动练习 | Start practice | Requests an offline launch with the visual and practice packages. |
| 仅观察 | Observe | Records the fight while you play. No inputs are sent and the experience database stays unchanged. |
| 实战训练 | Live training | After confirmation, the agent can send real keyboard and mouse inputs during a recognized foreground encounter. Verified fights can update personal experience. |
| 停止并保存 | Stop and save | Ends waiting or recording. If review is underway, let it finish before closing the launcher. |

## Local practice

Read [the usage restrictions](../NOTICE.md) before using the Local build. Practice requires the appropriate permissions, your own Steam PC 1.06 installation and Windows Graphics Capture. The game is supplied separately. Back up your save, open Steam and close any running copy of the game.

1. Run **环境检查**. Select **启动练习** only after the checks pass. Keep the combat HUD visible in a 16∶9 window.
2. Confirm that Wolf is transparent and marked enemy weapons are purple. On the Monk’s polearm the marker should extend from the grip collar toward the blade tip. Stop if the visuals differ.
3. Check the bindings. Left mouse attacks, right mouse guards, Space dodges, Shift jumps, U locks on and WASD moves.
4. Choose a rematch and lock on. Try **仅观察** first. Use **停止并保存** and wait for review to finish before switching modes. **实战训练** asks for confirmation before enabling real inputs.

The Folding Screen Monkeys and Divine Dragon always use observation mode. To return to the regular game, close the practice session and launch normally from Steam. The launcher keeps its practice packages outside the game directory.

## Backups and upgrades

The bundled baseline lives under `app\baseline`. The app reads it on startup and keeps new player data separate. Even with zero personal fights, the Local build can use the calibrated Emma specialist. Once your own specialist passes calibration on a separate fight, it takes priority for matching encounters.

Select **打开个人目录** to find your data. The default is `%LOCALAPPDATA%\AiforSekiro\R3`.

| Folder | Contents |
| --- | --- |
| `teacher-memory-r3` | Personal scores, action groups and models for each opponent |
| `teacher-live` | Recorded frames, input records and post-fight reviews. A fight can occupy several GiB. |

Stop recording, wait for review and back up the entire personal folder. Extract each app update to a fresh directory. Keep the personal folder at its original location because training uses saved recording paths. If you set `AIFORSEKIRO_DATA`, keep using the same absolute path outside the application directory.

## Troubleshooting

- **No executable in the folder**. If the folder contains `examples` and `enemy_vision`, use the source instructions above.
- **Practice controls are disabled**. Check the edition in the top right. Core supports offline work. In Local, choose the game executable first.
- **A file fails verification**. Keep your personal data in place. Check the original ZIP and extract a fresh copy into an empty folder.
- **The overlay is missing**. Check the log for a missing Chinese font. Installing Windows Simplified Chinese fonts and reopening the app can restore the overlay.
- **The launcher closed while recording or waiting**. From the same app directory and with the same player profile, request a normal stop. Allow time for review to finish.

```powershell
& ".\Start.cmd" --stop
```

When reporting a problem, include the edition, button name and last few lines of the error. Remove account names and local paths first.
