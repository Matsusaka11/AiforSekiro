"""Select the bundled, offline PC 1.06 ME3 mod. No archive reader or network."""
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from pathlib import Path
import struct
import sys

from enemy_vision import release_memory
from training_mod import loop_check, reflections
from . import practice_tools
from .versions import verify

APP = Path(__file__).resolve().parents[1]
MODULE = "portable/native/R3Practice.dll"
SHA = "af21f77c9310207949ef8f763b99487d6df0b2748e35ad4116f244566a330c0f"
MARKER = "runtime-106.txt"
ABI = 0x52333106
STATUS = struct.Struct("<9I")
# File lengths only. The game's own loader handles all of its archives.
SIZES = ((137728, 2755237627), (32256, 465298672), (86272, 1643835952),
         (270848, 541402628), (1035520, 6830280950))
LICENSES = ("MinHook", "libc", "libcxx", "libcxxabi", "libunwind")


def module():
    path = APP / MODULE if release_memory.PORTABLE else APP / ".build/native/R3Practice.dll"
    if not path.is_file():
        raise ValueError("找不到 R3 练习组件。请完整解压新版 Windows Core。源码用户可从同版本 Core 导入组件。")
    return verify(path, SHA)


def stock(game):
    return (game / "Data1.bhd").is_file() or (game / "Data1.bdt").is_file()


def check_game(game):
    verify(game / "sekiro.exe", loop_check.GAME_SHA)
    verify(game / "oo2core_6_win64.dll", practice_tools.CODEC)
    for num, pair in enumerate(SIZES, 1):
        for ext, size in zip(("bhd", "bdt"), pair, strict=True):
            f = game / f"Data{num}.{ext}"
            if not f.is_file() or f.resolve() != f or f.stat().st_size != size:
                raise ValueError(f"本机 {f.name} 与已验证的 PC 1.06 安装不符。请在 Steam 核对游戏文件完整性。")


def marker_bytes():
    return f"R3 PC 1.06\n{SHA}\n".encode("ascii")


def selected(root):
    return root is not None and ((root / MARKER).exists() or (root / MARKER).is_symlink())


def verify_profile(root, game):
    path = root / MARKER
    if (root.resolve() != root or path.resolve() != path or not path.is_file()
            or path.stat().st_nlink != 1 or set(root.iterdir()) != {path}
            or path.stat().st_size != len(marker_bytes()) or path.read_bytes() != marker_bytes()):
        raise ValueError("本机练习配置有变化，请重新执行环境准备。")
    check_game(game)
    return module()


def prepared(report=print):
    report("已核对 PC 1.06 和随包的练习组件。无需另备素材。")
    report("点击“启动练习”后，游戏加载角色和地图时会自动应用紫色武器、透明狼与循环再战。")
    report("支持 63 个角色模型、26 份狼外观和 19 张再战地图。进游戏后点“环境检查”可查看实际加载结果。")


@dataclass(frozen=True)
class Progress:
    version: int
    ready: int
    texture: int
    shared: int
    maps: int
    wolf: int
    weapons_low: int
    weapons_high: int
    errors: int

    @property
    def weapons(self):
        return self.weapons_low | (self.weapons_high << 32)

    def validate(self, boss=None):
        if self.version != ABI or self.ready != 1 or self.errors:
            raise ValueError(f"练习组件版本或资源校验异常（{self.errors}）。请退出游戏，用本版 Core 重新启动练习。")
        if boss is not None:
            fight = reflections.BY_KEY[boss]
            if not self.maps & (1 << reflections.ALL.index(fight)) or not self.shared:
                raise ValueError(f"未确认{fight.title}的循环再战事件，已阻止控制。")
            if not self.wolf or not self.texture:
                raise ValueError("透明狼或武器贴图尚未加载，已阻止控制。")
            # These are the attested weapon-bearing models. Unarmed encounters
            # do not necessarily have any held surface.
            if boss in ("genichiro", "monk", "true_monk", "emma", "tomoe") and not self.weapons:
                raise ValueError("本场还未加载标色武器，已阻止控制。")

    def describe(self):
        names = [f.title for i, f in enumerate(reflections.ALL) if self.maps & (1 << i)]
        shared = "已加载" if self.shared else "等待地图"
        tex = "已加载" if self.texture else "等待加载"
        return (f"本次游戏累计加载　紫色贴图{tex}，武器模型 {self.weapons.bit_count()} 份，"
                f"透明狼 {self.wolf.bit_count()} 份，公共事件{shared}。"
                f"再战地图　{'、'.join(names) if names else '等待进入再战'}。")


def snapshot(pid):
    """Open only a mod-owned read-only status page, never create a stale one."""
    k = ct.WinDLL("kernel32", use_last_error=True)
    k.OpenFileMappingW.argtypes = [wt.DWORD, wt.BOOL, wt.LPCWSTR]
    k.OpenFileMappingW.restype = wt.HANDLE
    k.MapViewOfFile.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD, wt.DWORD, ct.c_size_t]
    k.MapViewOfFile.restype = ct.c_void_p
    k.UnmapViewOfFile.argtypes = [ct.c_void_p]
    k.CloseHandle.argtypes = [wt.HANDLE]
    read = 4  # FILE_MAP_READ
    handle = k.OpenFileMappingW(read, False, f"Local\\AiforSekiroPractice-{pid}")
    if not handle:
        raise ValueError("未检测到本次游戏的练习组件。请等游戏启动完成，再从启动器检查环境。")
    try:
        view = k.MapViewOfFile(handle, read, 0, 0, STATUS.size)
        if not view:
            raise ct.WinError(ct.get_last_error())
        try:
            return Progress(*STATUS.unpack(ct.string_at(view, STATUS.size)))
        finally:
            k.UnmapViewOfFile(view)
    finally:
        k.CloseHandle(handle)


def report_running():
    if sys.platform != "win32":
        return
    u = ct.WinDLL("user32", use_last_error=True)
    u.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
    u.FindWindowW.restype = wt.HWND
    u.GetWindowThreadProcessId.argtypes = [wt.HWND, ct.POINTER(wt.DWORD)]
    hwnd = u.FindWindowW(None, "Sekiro")
    if not hwnd:
        print("尚未检测到游戏窗口。本次只检查启动条件。")
        return
    pid = wt.DWORD()
    if not u.GetWindowThreadProcessId(hwnd, ct.byref(pid)):
        raise ct.WinError(ct.get_last_error())
    state = snapshot(pid.value)
    print(state.describe())
    state.validate()
