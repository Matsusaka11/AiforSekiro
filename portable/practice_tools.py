"""Local-only compiler for user-provided PC 1.06 assets. No installer or PATH search."""
from hashlib import sha256
import io
import os
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .versions import verify

APP = Path(__file__).resolve().parents[1]
YABBER = "https://github.com/JKAnderson/Yabber/releases/download/1.3.1/Yabber.1.3.1.zip"
ASSET = "https://api.github.com/repos/JKAnderson/Yabber/releases/assets/13002770"
ARCHIVE = "47a8690e040e61c19995355750d82bf602ba810a8667346ca741d8ace5dcf873"
LIBRARY = "f0c76d4102f7c1164346cf124b3bc8cf90666299c3dcdb953d4c0160b3debc24"
CODEC = "988e8226d129b03011a96f51b476e86d38c0c3e817266375a78a7cf3b85d93c4"
SOURCES = {
    "portable/PracticeBuild.cs": "27d21621f7090348c9a092cfe61d00ba06812a08d4555424c8e0256c71002124",
    "enemy_weapon_checker/Build.cs": "87a9ea318f8a7989ea37f0a3de6d99436a43024badb16fa56d0bebb6ca7e72ee",
    "pose_capture/HideWolf.cs": "f8face0665104db5dc118603b7def833324713440e5976e1d8ec7f7cd8140d14",
    "training_mod/MarkMonk.cs": "2c65eaa494600f4ed7974804c247de20dc333e867d66516e707a9b442668d010",
}
LIB = "SoulsFormats.dll"
TOOL_EXIT = 14


class NeedTool(ValueError):
    """The UI must ask before accessing the network."""


def library_bytes(data):
    if len(data) != 229956 or sha256(data).hexdigest() != ARCHIVE:
        raise ValueError("Yabber 1.3.1 压缩包摘要不符。已停止，未运行下载内容。")
    with ZipFile(io.BytesIO(data)) as archive:
        raw = archive.read("Yabber 1.3.1/lib/" + LIB)
    if sha256(raw).hexdigest() != LIBRARY:
        raise ValueError("SoulsFormats.dll 摘要不符。")
    return raw


def obtain_library(source, cache, fetch):
    """Accept only the pinned release. Do not execute the Yabber applications."""
    for candidate in (cache / LIB, source / LIB, source / "lib" / LIB):
        if candidate.is_file():
            return verify(candidate, LIBRARY).read_bytes()
    for folder in (cache, source):
        archive = folder / "Yabber.1.3.1.zip"
        if archive.is_file():
            return library_bytes(verify(archive, ARCHIVE).read_bytes())
    if not fetch:
        raise NeedTool("生成所需的 SoulsFormats.dll 尚未就绪。可将 Yabber.1.3.1.zip 放在素材目录，或允许下载。")
    for url in (YABBER, ASSET):
        request = Request(url, headers={"User-Agent": "AiforSekiro", "Accept": "application/octet-stream"})
        try:
            with urlopen(request, timeout=30) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("生成工具只允许 HTTPS 下载。")
                return library_bytes(response.read(229957))
        except OSError as exc:
            if url == ASSET:
                raise ValueError("工具下载失败。可从上游获取 Yabber.1.3.1.zip 放入素材目录后重试。") from exc


def _run(command, cwd, env, timeout=600):
    try:
        runtime = subprocess.run(list(map(str, command)), cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                 capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                 timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("本地生成超时，已中止本次操作。") from exc
    if runtime.returncode:
        detail = (runtime.stderr or runtime.stdout).decode("utf-8", "replace").strip()[-700:]
        raise ValueError(f"生成失败，退出码 {runtime.returncode}。{detail}")


class Builder:
    def __init__(self, game, directory, dll):
        system = Path(os.environ["SystemRoot"]).resolve()
        compiler = system / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        if not compiler.is_file():
            raise ValueError("缺少 Windows x64 的 .NET Framework 编译器，请检查 .NET Framework 4.8。")
        self.codec = verify(game / "oo2core_6_win64.dll", CODEC)
        directory.mkdir()
        self.folder = directory
        library = directory / LIB
        library.write_bytes(dll)
        verify(library, LIBRARY)
        self.exe = directory / "PracticeBuild.exe"
        # Keep a player's Python, local compiler overrides and working directory off the search path.
        self.env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "USERPROFILE",
                                              "LOCALAPPDATA", "COMSPEC") if k in os.environ}
        self.env["PATH"] = os.pathsep.join([str(system / "System32"), str(system)])
        self.env["TEMP"] = self.env["TMP"] = str(directory)
        _run([compiler, "/nologo", "/platform:x64", "/codepage:65001", "/utf8output", "/optimize+",
              "/r:SoulsFormats.dll", "/r:System.Numerics.dll", "/main:PracticeBuild",
              "/out:PracticeBuild.exe", *(verify(APP / name, value) for name, value in SOURCES.items())],
             directory, self.env, 90)

    def run(self, action, *args, cwd=None):
        _run([self.exe, self.codec, action, *args], cwd or self.folder, self.env)
