"""Prepare or verify local v1 release files. This module has no publishing or Git access."""
import argparse
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from shutil import copyfile
from zipfile import BadZipFile, ZipFile

from examples.replay import DATA_LICENSE, license_bytes, read_weights
from .archives import experience_files, write_history, write_weights
from .build import program_paths
from . import game_practice
from .versions import HISTORY_ARCHIVE, ME3, VERSION, WEIGHT_ARCHIVE, WEIGHTS, digest, verify

ROOT = Path(__file__).resolve().parents[1]
CORE = "AiforSekiro-R3-Win64-Core.zip"
NOTES = "RELEASE_NOTES.md"
SUMS = "SHA256SUMS.txt"
ASSETS = (CORE, HISTORY_ARCHIVE, WEIGHT_ARCHIVE, DATA_LICENSE, NOTES)
APP = "AiforSekiro/app/"
# All extracted runtime members from the reviewed wheels and embedded CPython.
RUNTIME = "494b2cd9edbe472652f2e7a2d0fbe979fef3633af4d2e4fa2bae119e26948131"


def check_edition(archive):
    if archive.read(APP + "PORTABLE-R3") not in (b"R3-20261231 Core\n", b"R3-20261231 Core\r\n"):
        raise ValueError("Not the R3 Core build")


def public_names(archive):
    names = archive.namelist()
    if len(names) != len({name.casefold() for name in names}):
        raise ValueError("Duplicate ZIP member")
    for item in archive.infolist():
        name = item.filename
        p = PurePosixPath(name)
        if (not name.startswith("AiforSekiro/") or str(p) != name or ".." in p.parts
                or "\\" in name or ":" in name or item.external_attr >> 28 == 10
                or p.suffix.lower() in (".dcx", ".emevd", ".bhd", ".bdt", ".index", ".dds", ".tpf",
                                        ".flver", ".mp4", ".mkv",
                                        ".log", ".jsonl", ".sqlite", ".sqlite3", ".db", ".webp")
                or p.name.casefold() in ("sekiro.exe", "warning.bin", "oo2core_6_win64.dll",
                                         "soulsformats.dll", "practicebuild.exe", "yabber.1.3.1.zip")
                or any(i.casefold() in {"teacher-live", "package-monk-front", "loop", "practice"}
                       for i in p.parts)):
            raise ValueError(f"Unexpected member in Core archive: {name}")
    return set(names)


def runtime_digest(archive, paths):
    result = sha256()
    for name in sorted(paths):
        result.update(name.encode("utf-8") + b"\0")
        with archive.open(name) as member:
            result.update(file_digest(member, "sha256").digest())
    return result.hexdigest()


def verify_core(core, weights, history):
    """Match both copies of the models and all historical payloads, including the receipts."""
    with ZipFile(core) as archive:
        names = public_names(archive)

        def check(name, expected):
            info = archive.getinfo(name)
            if info.file_size != len(expected) or archive.read(info) != expected:
                raise ValueError(f"Core payload mismatch: {name}")

        check_edition(archive)
        sources = set(program_paths())
        for n in sources:
            check(APP + n, (ROOT / n).read_bytes())
        for n in ME3:
            if sha256(archive.read(APP + "me3/" + n)).hexdigest() != ME3[n]:
                raise ValueError("Wrong bundled ME3 component")
        if sha256(archive.read(APP + game_practice.MODULE)).hexdigest() != game_practice.SHA:
            raise ValueError("Unreviewed native practice module")
        top = {"AiforSekiro/AiforSekiro.exe", "AiforSekiro/Start.cmd", "AiforSekiro/使用说明.txt"}
        for name in top:
            if not archive.getinfo(name).file_size:
                raise ValueError("Incomplete Windows package")
        for filename, source, encoding in (("Start.cmd", "Start.cmd", "ascii"),
                                           ("使用说明.txt", "Quickstart.txt", "utf-8-sig")):
            raw = (ROOT / "portable" / source).read_text(encoding="utf-8")
            check("AiforSekiro/" + filename, raw.replace("\n", "\r\n").encode(encoding))
        prefix = APP + "baseline/"
        checked = set()

        def payload(name, data):
            check(prefix + name, data)
            checked.add(prefix + name)

        payload(WEIGHT_ARCHIVE, weights.read_bytes())
        for name, data in read_weights(weights).items():
            payload(name, data)
        for name, data in experience_files(history):
            payload("experience/" + name, data)
        runtime = {n for n in names if n.startswith(APP + "runtime/")}
        allowed = top | runtime | checked | {APP + "PORTABLE-R3"} | {APP + n for n in sources}
        allowed.update(APP + "me3/" + n for n in ME3)
        allowed.add(APP + game_practice.MODULE)
        if names != allowed:
            raise ValueError("Unexpected files in the public Core package")
        if runtime_digest(archive, runtime) != RUNTIME:
            raise ValueError("Windows runtime differs from the reviewed build")
        # The launcher is freshly compiled for each build. Reading also validates its CRC.
        archive.read("AiforSekiro/AiforSekiro.exe")


def notes():
    return (ROOT / "docs" / "releases" / f"v{VERSION}.md").read_text(encoding="utf-8").encode("utf-8")


def checksums(folder):
    return "".join(f"{digest(folder / n)}  {n}\n" for n in sorted(ASSETS)).encode("utf-8")


def check_release(folder):
    if {p.name for p in folder.iterdir()} != {*ASSETS, SUMS}:
        raise ValueError("The release directory must contain only the listed v1 files")
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected regular files in the release directory")
    if (folder / SUMS).read_bytes() != checksums(folder):
        raise ValueError("Release checksum mismatch")
    if (folder / DATA_LICENSE).read_bytes() != license_bytes() or (folder / NOTES).read_bytes() != notes():
        raise ValueError("Outdated license or notes")
    weights = verify(folder / WEIGHT_ARCHIVE, WEIGHTS)
    history = folder / HISTORY_ARCHIVE
    with ZipFile(history) as z:
        if DATA_LICENSE not in z.namelist():
            raise ValueError("Missing data license")
    verify_core(folder / CORE, weights, history)
    print(f"Verified v{VERSION} Core, weights, experience, data license, notes and checksums.")


def prepare(destination, core, weights, history):
    if core.name != CORE:
        raise ValueError("Choose the public Core ZIP, never the Local package")
    with ZipFile(core) as archive:
        check_edition(archive)
        public_names(archive)
    destination.mkdir(parents=True, exist_ok=False)
    write_weights(weights, destination / WEIGHT_ARCHIVE)
    write_history(history, destination / HISTORY_ARCHIVE)
    copyfile(core, destination / CORE)
    (destination / DATA_LICENSE).write_bytes(license_bytes())
    (destination / NOTES).write_bytes(notes())
    (destination / SUMS).write_bytes(checksums(destination))
    check_release(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="mode", required=True)
    create = sub.add_parser("prepare")
    for key in ("destination", "core", "weights", "history"):
        create.add_argument("--" + key, type=Path, required=True)
    sub.add_parser("check").add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "check":
            check_release(args.directory.resolve())
        else:
            prepare(args.destination.resolve(), args.core.resolve(), args.weights.resolve(), args.history.resolve())
    except (OSError, KeyError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
