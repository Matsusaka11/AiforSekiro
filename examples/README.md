# 用永真第五场复查防御时机

[返回首页](../README.md) · [整场数据](../docs/battle-prediction/release-r3.md) · [English](../README.en.md)

这个样例有两种运行方式，都只在本地读取数据。所有命令均从仓库根目录运行。样例、时序图和模型适用[署名－非商业性使用许可](../DATA_LICENSE.md)。

## 只看记录

使用 Python 3.11 或以上版本。即使禁用第三方包，也能打印实际按键、同帧预警和整场统计。

```powershell
python -B -S -m examples.replay
```

第一场在片段开始后的 3.492、5.083 和 6.099 秒按下防御。第五场按下了五次，分别在 0.220、0.996、1.885、4.084 和 6.176 秒。两场对手的动作不同。

再看**同一场的同一批输入**。第五场里，共享模型建议防御 3 次，专属模型建议 5 次。只有专属模型控制防御。二者的建议出现在不同时间，不能据此认定某个模型多防住了两刀。

想知道第 0.220 秒的防御是怎么来的，可以[对照第 8711 帧的分数和按键记录](../enemy_vision/README.md)。用 PowerShell 读两张 CSV 表就能找到这次预警、按下和松开的时间。

## 用模型复算

使用源码复算时，请[下载独立权重包](https://github.com/Matsusaka11/AiforSekiro/releases/download/v1.1.0-rc.3/AiforSekiro-R3-weights.zip)。Windows Core 已内置这些权重，直接点 **离线回放** 即可。把文件放到仓库根目录或在最后一条命令中传入它的实际路径。以下命令在 Windows x64、Python 3.14.3 下使用。

```powershell
python -m venv .venv
```

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\examples\requirements.txt"
```

```powershell
& ".\.venv\Scripts\python.exe" -B -m examples.replay --weights ".\AiforSekiro-R3-weights.zip"
```

在封版环境中，末行输出为 `Verified both scores and alerts on 408 frames. Maximum absolute error 0.`。脚本只将共享权重写到临时目录，退出时清除。永真专属权重直接从压缩包读取。现有权重和经验库不会被修改。

## 怎样复核

| 文件 | 内容 |
| --- | --- |
| [emma-inputs.csv](emma-inputs.csv) | 第一、第五场实际按下的攻击和防御。防御还记录松开时刻。所有时间均相对片段起点，单位为纳秒。 |
| [emma-scores.csv](emma-scores.csv) | 第五场的原录像帧号、相对画面时间、预测完成时画面已过去的时间、两套分数和预警。 |
| [emma-features.npz](emma-features.npz) | 仅含一个 `x` 数组，457 行 × 166 列，单精度浮点。每行对应分数表同一行，内容为当时可见的数值特征。 |
| [emma-results.json](emma-results.json) | 三场的交战时长、计数和按分钟折算的数据。 |
| [weights.sha256](weights.sha256) | 四份模型和校准文件的 SHA-256。兼容原封版 ZIP，v1.0.0 另附 `DATA_LICENSE.md`。读取时会拒绝其他成员或内容不符的许可和权重。 |

取各自原录像 `[145,153)` 秒。第一场原始帧号范围为 `[8700,9181)`，保存了 399 帧。第五场为 `[8700,9180)`，保存了 408 帧。帧号从 0 开始，采集会跳号，不能直接用帧号差计算帧数。两场采集均值为 48.25、48.92 FPS，倍率未记录。

第五场另保留此前 1 秒内的 49 帧供网络建立历史。整段来自同一条有效轨迹。程序按时间顺序把每行特征送入 [SharedStudent.step](../enemy_vision/reflection_guard.py)，将同一个历史窗口交给[永真专属网络](../enemy_vision/specialist_guard.py)，用当时实测的耗时折算[防御覆盖风险](../enemy_vision/guard_forecast.py)。预热帧不参与评分。两套预警须逐帧相同，每个分数允许的绝对误差上限为 `0.00001`。

这个核验从已提取的特征开始，覆盖时间窗口、模型推理和预警触发。它不重新识别原始像素，也不能重建完整战斗或推演另一种操作的战果。

## 重建首页时序图

[`guard_chart.py`](guard_chart.py) 只读取公开 CSV。它按画面时间绘制两条曲线，用白圈标出新预警，再按按下和松开的实测时间绘制黄色区间。下方命令检查图片与数值是否一致，不会覆盖现有文件。

```powershell
python -B -S -m examples.guard_chart --check
```

需要更新图表时，可从仓库根目录执行 `python -B -S -m examples.guard_chart`，再查看[输出图](../docs/media/guard-timing.svg)。

## English quick reference

The first command prints logged guard presses and attack counts with only the Python standard library. For inference, use the three commands under “用模型复算” with the separately supplied ZIP. Keep the ZIP intact. The verifier checks all four member hashes, warms up on 49 observations and compares both scores and alerts on the next 408 frames. This tests inference on previously extracted features. It neither captures the screen nor controls the game.
