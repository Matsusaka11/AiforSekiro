"""The intentionally small allowlist for the portable loader and R3 release inputs."""
from hashlib import file_digest
from os.path import abspath
from pathlib import Path

ME3 = {
    "bin/me3.exe": "203a726ab40ecac6ee9deaba1aa96f741d87e12def549cdeb48f99e5fe16d52d",
    "bin/me3-launcher.exe": "4195535ac8448d20e620bc911772a18fc75462e4c36668968164842d787d0011",
    "bin/me3_mod_host.dll": "e08af3dd9d7be2655e2f245fa2bfc316aa8c6af74a3f2dc7cb0598f96c769317",
    "LICENSE-MIT": "23f18e03dc49df91622fe2a76176497404e46ced8a715d9d2b67a7446571cca3",
    "LICENSE-APACHE": "62c7a1e35f56406896d7aa7ca52d0cc0d272ac022b5d2796e7d6905db8a3636a",
}
VERSION = "1.1.0-rc.3"
SEALED_WEIGHTS = "9aa33f7d2c62c0b2e866a517e3ac342983e506fd3452fe3faee42ee14cfe3d80"
WEIGHTS = "78327e2fc00ba603889ecfbec6176bd5533d30de3bc3e88056e92e6924009b5b"
WEIGHT_ARCHIVE = "AiforSekiro-R3-weights.zip"
HISTORY_ARCHIVE = "AiforSekiro-R3-experience.zip"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(path, value):
    if path.resolve() != Path(abspath(path)) or digest(path) != value:
        raise ValueError(f"文件版本或内容不匹配，请重新检查来源。{path.name}")
    return path
