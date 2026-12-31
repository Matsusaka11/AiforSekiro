# 使用范围与素材来源

AiforSekiro 是 Matsusaka11 的独立研究项目，与游戏开发商、发行商和第三方工具作者无隶属关系。程序和实验材料分别授权。

| 内容 | 适用范围 |
| --- | --- |
| 原创程序和配套文字 | [MIT 许可证](LICENSE)。使用和分发时请保留版权与许可声明。 |
| 永真数值样例、时序图、独立权重和脱敏经验 | 在作者有权授权的范围内采用 [CC BY-NC 4.0](DATA_LICENSE.md)，须署名并限非商业使用。Windows 包中相同材料也遵循这份许可。 |
| 便携危字识别模型 | 源码与 Windows 包中的 `enemy_vision/peril-signal.json` 单独采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans)。© 2026 Matsusaka11，限作者有权许可的部分。保留署名，注明修改，限非商业使用。 |
| ME3、Python、OpenCV、PyTorch 及其他依赖 | 各自保留原许可。见[第三方组件清单](portable/THIRD_PARTY.md)及随组件提供的版权和许可文本。 |
| 游戏画面、模型、纹理、事件、音频和商标 | 权利归原权利人。上述两份许可均不对这些内容授权。源码和 Core 包不附游戏实战录像、原图、角色模型、标色贴图、危字图像模板或地图事件包。 |

`coverage.txt`、`held-surfaces.txt`、角色编号及地图散列用于核对本机材料。本地整包另含游戏衍生文件，仅在有相应许可的本机环境核验，请勿上传。玩家自己录制的画面和生成的个人资料也不属于本次分发内容。

新版 Core 含本项目的 Windows 练习组件及其许可说明。游戏正常加载角色和场景时，组件在当前进程内应用练习规则。组件不含游戏的角色文件、地图包或游戏压缩库。离线回放不需要加载该组件。

## 实机与发布

请根据所在地、发行渠道和具体用途核对授权。适用时，[Activision 的 Windows 版软件许可协议第 3 条](https://support.activision.com/servlet/servlet.FileDownload?file=00P4P00001FYYHEUA5&retURL=%2Fapex%2Fmanuals)涉及修改、分发及使用未经授权的程序获取优势，包括离线模式。[各地发行方有所不同](https://support.activision.com/sekiro/articles/pc-region-definitions-for-sekiro-shadows-die-twice)。[Steam 订户协议第 4 条](https://store.steampowered.com/subscriber_agreement/#4)对自动操作另有限制。运行离线样例不需要启动游戏。实机控制需另行确认使用权限。

## Scope in English

The numerical warning model in `enemy_vision/peril-signal.json` is separately licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), © 2026 Matsusaka11, to the extent of the author's rights. Keep attribution, identify changes and use it only for noncommercial purposes.

The [MIT License](LICENSE) covers original software and accompanying prose. The [data and model license](DATA_LICENSE.md) covers the author’s rights in the numeric sample, timing chart, weights and historical experience under CC BY-NC 4.0. Commercial use of the code does not grant commercial rights to those materials. Third-party components retain their own terms.

The source and Core distribution omit game footage and game-derived practice packages. Keep the Local build private. Neither project license grants rights in the game, its assets, trademarks or individual player records. Review the applicable publisher and Steam agreements linked above before live use, including restrictions on automation. This independent project is unaffiliated with the game’s developers and publishers.
