# Windows 再战练习组件

本页供维护者使用。玩家使用[Windows Core](../../docs/windows-portable.md)即可。源码开发者可以从同版 Core 导入已经编译的组件、ME3 与权重。

```powershell
python -B -m portable.import_core .\AiforSekiro-R3-Win64-Core.zip
```

## 工作范围

启动器会校验 PC 1.06 的游戏程序与压缩库，检查 10 个安装文件的大小，校验随包组件。自动模式的个人缓存只有版本标记和锁文件。ME3 在离线练习中加载一个模块。旧版缓存按原有方式加载两组文件，两个模式互斥。

[组件](practice.cpp)只在已核对版本的游戏内处理已经完成解压的资源。它不读取游戏档案、记录游戏资源内容或写入存档。遇到未选中的对象时原样返回。遇到选中对象格式错误、指纹不符或空间不足时，保留原缓冲并记录错误。每次替换的长度固定。

- [模型](models.h)按文件名与顶点流指纹核对武器，根据项目审核过的[选择表](../../enemy_weapon_checker/held-surfaces.txt)标记三角面。破戒僧只选择握柄箍朝向刀尖的一侧。狼的可见面索引会清零，生成结果再与 26 项模型摘要核对。
- [材质](material.h)在原空间中合并重复字符串，给选定的武器表面增加纯紫绘制。原来的动作遮罩和顶点流继续使用。系统贴图表中的纯紫图像由[程序](../../enemy_weapon_checker/solid.py)生成。
- [再战](events.h)沿用[原练习事件](../../training_mod/reflection_loop.py)。五张地图的 22 条事件在地图内执行，另外 14 张地图在各自的入口调用 56 条公共事件。指令参数池复用相同的常量。原有事件按顺序保留，原参数替换表、链接和字符串不变。只给匹配到指纹的 19 张再战地图登记练习逻辑。
- [运行检查](../game_practice.py)读取同一游戏进程的载入计数和错误状态。程序在第一次确认一场交战时核对地图、公共事件、角色外观和贴图。此项检查无法代替对战斗画面的核验。

## 独立构建

使用 Windows x64、Python 3.14.3 和 Zig 0.13.0。构建用的 `ziglang-0.13.0-py3-none-win_amd64.whl` 的 SHA-256 是 `b64b2aa936ebbfeecfbb2611df331a5474edebe1246b98c2f56d6ae4d58b71fc`。将 [MinHook](https://github.com/TsudaKageyu/minhook) 的源目录准备好，脚本会逐项核对 [11 份输入](minhook.sha256)，统一使用 LF 换行。候选版采用项目已有的 MinHook 1.3.3 源目录。依赖、编译缓存与二进制输出均保留在 Git 外。

```powershell
python -B -m portable.native_build --zig ".\.build\compiler\ziglang\zig.exe" --minhook ".\.build\input\MinHook" --output ".\.build\native\R3Practice.dll"
Get-FileHash ".\.build\native\R3Practice.dll" -Algorithm SHA256
```

本版两次独立构建的 SHA-256 均为 `af21f77c9310207949ef8f763b99487d6df0b2748e35ad4116f244566a330c0f`。公开包会验证该值。测试版的导出接口只供本地夹具使用，不进入 Core。修改规则时，请核对 [63 份武器顶点摘要](vertices.sha256)、[26 份狼外观摘要](wolf.sha256) 与实际事件内容，重新执行[离线测试](../test_game_practice.py)及实机检查后再更新摘要。

## 验收记录

本次版本的[发布说明](../../docs/releases/v1.1.0-rc.3.md#验证范围)区分了独立原件、测试输入与实际游戏验证。未使用训练数据重训发布权重。
