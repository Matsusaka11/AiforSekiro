"""Assemble transparent Wolf with the grip-to-tip Monk marker."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "package"
FRONT_PACKAGE = HERE / "package-monk-front"
MARKERS = HERE.parent / "enemy_weapon_checker" / "package"
WOLF = HERE.parent / "pose_capture" / "package"
# SHA-256 of sorted relative paths and binary file digests for the reviewed 90 archives.
EXPECTED = "3a0fa45a218736f8fdab380a411698d49d95b6bb3cafcf39eaa4ede3cab90d1a"
# Independently pinned final package. No duplicate source assets are needed at play time.
FINAL_FRONT = "044350eee921cbb404692a342cbebcc89f4432e04b538a861c867a56cf3cc786"
# The reviewed blade-only inputs stay pinned by EXPECTED. Only these outputs differ.
MONK_FRONT = {
    "c5005.chrbnd.dcx": bytes.fromhex("db6d3ee3f84786e1a266de56b7fe0f4440ae9ce019a265e539c13e7429655299"),
    "c5000.chrbnd.dcx": bytes.fromhex("e4d59495ece25f7e245f56ff664dd78e25dde9f48437f8ad9d3e17abf849a725"),
}


def digest(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty archive: {path}")
    return hashlib.sha256(path.read_bytes()).digest()


def prepare_models(hashes, destination, *, verify_only, monk=False):
    """Build in isolation, compare all outputs, then install only missing files."""
    steam = Path(os.environ.get("ProgramFiles(x86)", "")) / "Steam/steamapps/common/Sekiro"
    game = Path(os.environ.get("SEKIRO_GAME_DIR") or steam).resolve()
    tools = HERE.parent / ".build/weapon-tools"
    library, index = tools / "SoulsFormats.dll", tools / "Data2.index"
    dependencies = [
        (library, "f0c76d4102f7c1164346cf124b3bc8cf90666299c3dcdb953d4c0160b3debc24"),
        (game / "oo2core_6_win64.dll", "988e8226d129b03011a96f51b476e86d38c0c3e817266375a78a7cf3b85d93c4"),
    ]
    if monk:
        sources = ["/main:MarkMonk", HERE / "MarkMonk.cs", MARKERS.parent / "Build.cs"]
        args = [MARKERS / "chr", "--front-only"]
    else:
        dependencies.append((index, "e6d37f34126317bca5d79f03f30eea02fca68458ce2ef7aec364f1019f2a6cec"))
        sources = [HERE / "BuildShura.cs", WOLF.parent / "HideWolf.cs"]
        args = [index, game / "Data2.bdt", *hashes]
    for path, expected in dependencies:
        if digest(path).hex() != expected:
            raise ValueError(f"Unexpected local build dependency: {path}")
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    with TemporaryDirectory(dir=HERE, prefix="build-models-") as folder:
        work = Path(folder)
        shutil.copyfile(library, work / library.name)
        subprocess.run([compiler, "/nologo", "/platform:x64", "/r:SoulsFormats.dll",
                        "/r:System.Numerics.dll", "/out:Build.exe", *sources], check=True, cwd=work)
        subprocess.run([work / "Build.exe", *args], check=True,
                       cwd=work, env={**os.environ, "PATH": str(game) + os.pathsep + os.environ["PATH"]})
        for name, expected in hashes.items():
            if digest(work / name) != expected:
                raise ValueError(f"Unexpected generated model: {name}")
        if not verify_only:
            destination.mkdir(parents=True, exist_ok=True)
            for name in hashes:
                target = destination / name
                if not target.exists():
                    with (work / name).open("rb") as reader, target.open("xb") as writer:
                        shutil.copyfileobj(reader, writer)


def verify_front(package):
    package = Path(package).absolute()
    if not package.is_dir() or package.resolve() != package:
        raise ValueError("未找到独立的正向紫色武器和透明狼资源目录。")
    entries = {}
    for path in package.rglob("*"):
        if path.is_symlink() or path.is_junction() or path.resolve() != path:
            raise ValueError(f"Unexpected linked asset: {path}")
        if path.is_file():
            entries[path.relative_to(package).as_posix()] = digest(path)
    inventory = hashlib.sha256()
    for name, value in sorted(entries.items()):
        inventory.update(name.encode("utf-8"))
        inventory.update(value)
    if len(entries) != 90 or inventory.hexdigest() != FINAL_FRONT:
        raise ValueError("正向紫色武器或透明狼校验失败，请检查完整的 90 份资源。")
    return entries


def assemble(check, verify_models=False):
    package = FRONT_PACKAGE
    if check and not verify_models and (HERE.parent / "PORTABLE-R3").is_file():
        verify_front(package)
        print("Verified 90 archives using SHA-256 (package-monk-front, grip to tip).")
        return
    # Never import pose_capture/chr or pose_capture/other. Both override marker assets.
    sources = {f"chr/{p.name}": p for p in (MARKERS / "chr").glob("*.chrbnd.dcx")}
    sources["other/systex.tpf.dcx"] = MARKERS / "other/systex.tpf.dcx"
    for p in (WOLF / "parts").glob("*.partsbnd.dcx"):
        sources[f"parts/{p.name}"] = p

    hashes = {name: digest(path) for name, path in sources.items()}
    shura = {}
    for line in (HERE / "shura.sha256").read_text(encoding="ascii").splitlines():
        value, filename = line.split()
        shura[filename] = bytes.fromhex(value)
        hashes[f"parts/{filename}"] = shura[filename]
    manifest = hashlib.sha256()
    for name, value in sorted(hashes.items()):
        manifest.update(name.encode("utf-8"))
        manifest.update(value)
    if manifest.hexdigest() != EXPECTED:
        raise ValueError("Source archives or Shura manifest changed or missing.")

    for path in package.rglob("*"):
        if path.is_file() and path.relative_to(package).as_posix() not in hashes:
            raise ValueError(f"Unexpected file in merged package: {path}")
    for name, value in MONK_FRONT.items():
        del sources[f"chr/{name}"]
        hashes[f"chr/{name}"] = value
    if verify_models or (not check and any(not (package / "chr" / n).exists() for n in MONK_FRONT)):
        prepare_models(MONK_FRONT, package / "chr", verify_only=check, monk=True)
    # Reuse verified outfit files if the original package is already installed.
    if not check and not verify_models:
        for name, value in shura.items():
            old = PACKAGE / "parts" / name
            if old.is_file() and digest(old) == value:
                sources[f"parts/{name}"] = old
    if verify_models or (not check and any(
            f"parts/{n}" not in sources and not (package / "parts" / n).exists() for n in shura)):
        prepare_models(shura, package / "parts", verify_only=check)
    for name, source in sources.items():
        target = package / name
        if not check and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
    for name, expected in hashes.items():
        target = package / name
        if digest(target) != expected:
            raise ValueError(f"Incorrect archive: {target}")
    print(f"Verified 90 archives using SHA-256 ({package.name}, grip to tip).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify only, without writing files")
    parser.add_argument("--front-only", action="store_true", help="confirm the grip-to-tip package")
    parser.add_argument("--verify-models", action="store_true",
                        help="also reconstruct the generated models in a temporary directory")
    try:
        args = parser.parse_args()
        assemble(args.check, args.verify_models)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
