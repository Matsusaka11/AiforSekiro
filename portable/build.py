"""Build a new Windows directory without copying a checkout, user history or game installation."""
import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from enemy_vision import release_memory as bank
from examples.install_weights import install
from training_mod import assemble, reflection_loop
from .versions import ME3, WEIGHTS, WEIGHT_ARCHIVE, digest, verify
from .icon import icon
from .archives import experience_files, write_weights
from . import game_practice

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRODUCT = "AiforSekiro"
EXAMPLES = ("__init__.py", "replay.py", "weights.sha256", "emma-results.json",
            "emma-inputs.csv", "emma-scores.csv", "emma-features.npz")
TRAINING = ("__init__.py", "assemble.py", "loop_check.py", "reflection_loop.py", "reflections.py",
            "reflections-106.sha256", "shura.sha256", "MarkMonk.cs")
PLAYER = ("__init__.py", "player.py", "versions.py", "windows-x64.sha256", "practice_tools.py", "game_practice.py",
          "prepare.py", "practice_recipe.py", "practice_zip.py", "recipe.sha256", "PracticeBuild.cs")


def copy(source, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def unpack(archive, dest, *, python=False):
    """Only pinned, platform-specific wheels and the embeddable CPython distribution."""
    with ZipFile(archive) as files:
        for entry in files.infolist():
            path = PurePosixPath(entry.filename)
            if (path.is_absolute() or ".." in path.parts or ":" in entry.filename
                    or "\\" in entry.filename or (entry.external_attr >> 28) == 10):
                raise ValueError(f"Invalid distribution member {path}")
            if entry.is_dir():
                continue
            if python:
                if entry.filename in ("python314._pth", "pythonw.exe"):
                    continue
            else:
                # Skip upstream examples, tests, headers, debug symbols and package-manager hooks.
                if (path.parts[0].endswith(".data")
                        or path.suffix.lower() in (".pdb", ".pth", ".pyc", ".lib", ".a", ".exe")
                        or path.name.lower().startswith("opencv_videoio_ffmpeg")
                        or set(path.parts).intersection(("tests", "__pycache__"))
                        or path.parts[:2] in (("torch", "include"), ("torch", "test"))):
                    continue
            output = dest / path
            if not output.resolve().is_relative_to(dest.resolve()):
                raise ValueError(f"Invalid runtime path {path}")
            output.parent.mkdir(exist_ok=True, parents=True)
            with files.open(entry) as src, output.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def runtime(dest, cache):
    for line in (HERE / "windows-x64.sha256").read_text("ascii").splitlines():
        expected, name = line.split("  ")
        python = name.endswith(".zip")
        path = verify(cache / ("vendor" if python else "wheels") / name, expected)
        print("Runtime", name, flush=True)
        unpack(path, dest if python else dest / "packages", python=python)
    # No system site, user site, current directory, inherited PYTHONPATH, or .pth execution.
    (dest / "python314._pth").write_text("python314.zip\n.\npackages\n..\n", encoding="ascii")


def baseline(dest, history, weights):
    dest.mkdir()
    write_weights(weights, dest / WEIGHT_ARCHIVE)
    verify(dest / WEIGHT_ARCHIVE, WEIGHTS)
    install(dest / WEIGHT_ARCHIVE, dest, portable=True)
    for name, data in experience_files(history):
        member = dest / "experience" / name
        member.parent.mkdir(parents=True, exist_ok=True)
        member.write_bytes(data)


def local_assets(app, prepared):
    """Consume only completed, independently verified packages. Never open game archives."""
    source = prepared / "training_mod"
    target = app / "training_mod"
    for name in assemble.verify_front(source / "package-monk-front"):
        copy(source / "package-monk-front" / name, target / "package-monk-front" / name)
    assemble.verify_front(target / "package-monk-front")
    reflection_loop.verify_package(source / "loop")
    for fight in reflection_loop.ALL:
        part = Path("loop/event") / fight.file
        copy(source / part, target / part)
    reflection_loop.verify_package(target / "loop")
    # Local installations may retain a verified legacy template. No private recordings are required.
    reference = prepared / "baseline/warning.bin"
    if reference.exists():
        (app / "baseline/warning.bin").write_bytes(bank.checked(reference, bank.GLYPH_SHA))


def program_paths():
    """The bundle builder and the public release verifier use the same source list."""
    sources = (HERE / "modules.txt").read_text("ascii").splitlines()
    for name in sources:
        if Path(name).name != name or not name.endswith(".py"):
            raise ValueError("Unexpected module path")
        yield "enemy_vision/" + name
    for folder, files in (("examples", EXAMPLES), ("training_mod", TRAINING), ("portable", PLAYER),
                          ("enemy_weapon_checker", ("Build.cs", "held-surfaces.txt", "solid.py")),
                          ("pose_capture", ("HideWolf.cs",)), ("enemy_vision", ("peril-signal.json",))):
        for name in files:
            yield folder + "/" + name
    yield from ("NOTICE.md", "LICENSE", "DATA_LICENSE.md", "portable/THIRD_PARTY.md")
    yield from ("portable/native/" + name + "-LICENSE.txt" for name in game_practice.LICENSES)


def program(app):
    for name in program_paths():
        copy(ROOT / name, app / name)
    (app.parent / "Start.cmd").write_text((HERE / "Start.cmd").read_text("ascii"), encoding="ascii")
    (app.parent / "使用说明.txt").write_text((HERE / "Quickstart.txt").read_text("utf8"), encoding="utf-8-sig")
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    with TemporaryDirectory(dir=app.parent.parent) as directory:
        artwork = Path(directory) / "launcher.ico"
        artwork.write_bytes(icon())
        subprocess.run([compiler, "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001", "/optimize+",
                        "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/out:AiforSekiro.exe",
                        "/win32icon:" + str(artwork), HERE / "Launcher.cs"], cwd=app.parent, check=True)


def pack(folder, destination):
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    for p in paths:
        if (p.resolve() != p or p.suffix.lower() in (".sqlite", ".sqlite3", ".bdt", ".bhd", ".pdb", ".pyc")
                or p.name.lower() in ("sekiro.exe", "uninstall.exe", "oo2core_6_win64.dll")):
            raise ValueError(f"Unexpected private file {p}")
    with ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for p in paths:
            z.write(p, p.relative_to(folder.parent).as_posix())
    with ZipFile(destination) as z:
        if z.testzip() is not None or len(z.infolist()) != len(paths):
            raise ValueError("Failed ZIP integrity check")
    result = f"{digest(destination)}  {destination.name}\n"
    destination.with_suffix(".zip.sha256").write_text(result, encoding="ascii")
    print(result, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("cache", "history", "weights", "me3", "destination"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--local-assets", type=Path, help="Local prepared project. Never upload its output.")
    parser.add_argument("--unpacked", action="store_true", help="Build and verify without creating a ZIP")
    parser.add_argument("--native", type=Path, default=ROOT/".build/native/R3Practice.dll",
                        help="Pinned R3Practice build for Core")
    args = parser.parse_args(argv)
    output = args.destination.resolve()
    folder = output / PRODUCT
    app = folder / "app"
    output.mkdir(parents=True, exist_ok=False)
    app.mkdir(parents=True)
    edition = "Local" if args.local_assets else "Core"
    (app / "PORTABLE-R3").write_text(f"R3-20261231 {edition}\n", encoding="ascii")
    program(app)
    if not args.local_assets:
        copy(verify(args.native.resolve(), game_practice.SHA), app/game_practice.MODULE)
    for name, expected in ME3.items():
        copy(verify(args.me3 / name, expected), app / "me3" / name)
    baseline(app / "baseline", args.history, args.weights)
    runtime(app / "runtime", args.cache)
    if args.local_assets:
        local_assets(app, args.local_assets.resolve())
    subprocess.run([app / "runtime/python.exe", "-I", "-B", "-u", "-X", "utf8", "-m", "portable.player",
                    "--self-test"], cwd=folder, check=True)
    if not args.unpacked:
        pack(folder, output / f"AiforSekiro-R3-Win64-{edition}.zip")


if __name__ == "__main__":
    main()
