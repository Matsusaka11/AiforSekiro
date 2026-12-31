"""Use the verified Windows Core ZIP as a source of ME3, the mod and weights."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from examples.install_weights import install
from . import game_practice as runtime
from .versions import ME3, WEIGHT_ARCHIVE, WEIGHTS, verify

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "AiforSekiro/app/"


def components():
    return {
        runtime.MODULE: ("R3Practice.dll", runtime.SHA),
        **{"me3/" + name: ("me3/" + name, value) for name, value in ME3.items()},
        "baseline/" + WEIGHT_ARCHIVE: (WEIGHT_ARCHIVE, WEIGHTS),
    }


def import_core(core, root=ROOT):
    expected = components()
    data = {}
    with ZipFile(core) as z:
        if z.read(PREFIX + "PORTABLE-R3").strip() != b"R3-20261231 Core":
            raise ValueError("请选择完整的 Windows Core ZIP。")
        for name, (out, digest) in expected.items():
            keys = [item for item in z.infolist() if item.filename.casefold() == (PREFIX + name).casefold()]
            if len(keys) != 1 or keys[0].filename != PREFIX + name or not 0 < keys[0].file_size < 64*1024**2:
                raise ValueError(f"缺少组件或压缩包有冲突。{name}")
            raw = z.read(keys[0])
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Core 版本不符。{name}")
            data[out] = raw
    dest = root / ".build/native"
    if dest.resolve() != dest:
        raise ValueError("本机组件目录不能重定向。")
    if dest.exists():
        if any(p.resolve() != p for p in dest.rglob("*")) or {
                p.relative_to(dest).as_posix() for p in dest.rglob("*") if not p.is_dir()} != set(data):
            raise FileExistsError("目标目录已有其他文件，请先核对 .build/native。")
        for name, digest in expected.values():
            verify(dest / name, digest)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as stage:
            candidate = Path(stage) / "native"
            for name, raw in data.items():
                path = candidate / name
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as out:
                    out.write(raw)
            candidate.rename(dest)
    return install(dest / WEIGHT_ARCHIVE, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path)
    args = parser.parse_args()
    try:
        count = import_core(args.core)
    except (ValueError, OSError, BadZipFile, KeyError) as exc:
        parser.error(str(exc))
    print(f"已核对 ME3、练习组件及封版权重，新增 {count} 份模型或校准文件。未启动游戏。")
