# R3 Windows 便携版的第三方组件

- v1.1.0-rc.3 的 Core 随包提供本项目的 `R3Practice.dll`。ME3 仅在启动离线练习时加载它。组件使用 [MinHook](https://github.com/TsudaKageyu/minhook) 和 Zig 0.13.0 的 Windows 工具链。随组件保留 [MinHook](native/MinHook-LICENSE.txt)、[MinGW](native/libc-LICENSE.txt)、[libc++](native/libcxx-LICENSE.txt)、[libc++abi](native/libcxxabi-LICENSE.txt) 和 [libunwind](native/libunwind-LICENSE.txt) 的许可文本。组件只处理游戏已加载的目标模型、贴图和再战事件，原版游戏压缩库不随包提供。正常安装的 Steam PC 1.06 无需下载下面的独立文件处理工具。

- 直接处理本机的独立原始文件时会用到 [Yabber 1.3.1](https://github.com/JKAnderson/Yabber/releases/tag/1.3.1) 中的 [SoulsFormats](https://github.com/JKAnderson/SoulsFormats)。这些组件均未随包分发。可离线提供原 ZIP 或对应库，也可在提示时同意下载。程序核对压缩包和 DLL 的 SHA-256，只将该库放入临时工作区，不运行 Yabber 的应用程序。复用旧 Local 整包无需下载。
- 生成器通过 Windows .NET Framework 的编译器在本机编译随包提供的 C# 源码。处理已支持的压缩文件时会从本机游戏目录加载经校验的游戏压缩库。不会将此库复制到程序、练习包或分发附件。

- [ME3 0.13.0](https://github.com/garyttierney/me3/releases/tag/v0.13.0) 使用原有的 `me3.exe`、`me3-launcher.exe` 和 `me3_mod_host.dll`。两份许可文本随组件保存在 `me3/LICENSE-MIT` 和 `me3/LICENSE-APACHE`。没有单独使用 ME3 的标志、安装器或卸载器。[上游许可说明](https://github.com/garyttierney/me3#license)
- [CPython 3.14.3 Windows x64 嵌入包](https://www.python.org/downloads/release/python-3143/) 的许可文本见 `runtime/LICENSE.txt`。应用配置了独立的 `python314._pth`。没有引入开发机的用户目录、pip、全局环境或系统配置。
- Windows 依赖的精确文件名和 SHA-256 见 `portable/windows-x64.sha256`。除 [PyTorch CPU](https://download.pytorch.org/whl/cpu/torch/) 外，Python 轮子来自 [PyPI](https://pypi.org/)。原包的许可证、版权声明和第三方声明随各自的 `runtime/packages/*.dist-info` 目录保留。
- 运行时使用 NumPy、opencv-python、Pillow 和 windows-capture。回放和窗口采集共用 [OpenCV 5.0.0.93](https://pypi.org/project/opencv-python/5.0.0.93/)。复盘训练使用 SciPy、scikit-learn、joblib、threadpoolctl、PyTorch CPU、filelock、fsspec、Jinja2、MarkupSafe、mpmath、NetworkX、setuptools、SymPy 和 typing-extensions。构建时会省略测试目录、部分开发工具、OpenCV 的 FFmpeg 视频后端、可选启动器和静态链接库。运行时无需从网络安装包。
- 运行时附带的 Microsoft 库按相应上游运行时与轮子许可提供。Windows、.NET Framework、Steam 和游戏本体由使用者自行准备。缺少 Windows 运行组件时参考 [Microsoft Visual C++ x64 官方说明](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)。
- 本地练习包中的角色、纹理、界面衍生模板和练习地图含有游戏衍生内容，权利归各自权利人。**不得将本地包视作公开发布授权。** 核心包不包含以上实机资源。项目本身的许可范围见 `NOTICE.md`。

项目的 [MIT 许可证](../LICENSE)和[数据许可](../DATA_LICENSE.md)均不改变第三方组件各自的许可。不同地区游戏发行方及平台的使用限制见[使用范围](../NOTICE.md)。
