"""Build the optional ME3 practice module for Windows x64, without game assets."""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from enemy_weapon_checker.solid import purple_dds
from training_mod import loop_check, reflection_loop as maps
from . import practice_recipe as recipe, practice_tools

BASE = Path(__file__).resolve().parent / "native"
COMMON = "91232e690575c4c7d2338b056654b4ca32f96c382ce75e2321d58b02f3030d7e"
SYSTEM = "2e76d334c52d6d661989ab5d452777ef468d7f02b45b4b95ca463bb1e8834d3f"
# These maps can hold all their original instructions plus our local events.
# Other reflections register functions from the existing shared event table.
LOCAL = {"monkeys", "father", "true_monk", "dragon", "inner_father"}


def sequences():
    common_id = 20008900
    for pos, fight in enumerate(maps.ALL):
        for eid, rest, commands in maps.scripts(fight):
            shared = fight.key not in LOCAL
            yield pos, eid, common_id if shared else 0, rest, commands
            if shared:
                common_id += 1


def rules():
    # Only original practice instructions, selector bitmaps and fingerprints.
    def quoted(b):
        return '"' + ''.join(f'\\x{x:02x}' for x in b) + '"'

    def array(name, values):
        return f"constexpr {name}[] = {{\n" + ",\n".join(values) + "\n};\n"

    lines = [f'constexpr char game_sha[] = "{loop_check.GAME_SHA}", codec_sha[] = "{practice_tools.CODEC}";',
             f'constexpr char common_sha[] = "{COMMON}", texture_sha[] = "{SYSTEM}";',
             f'constexpr char purple_dds[] = {quoted(purple_dds())};']
    hashes = maps.hashes()
    lines.append(array("const char *map_hash", (f'"{hashes[f.map_id]}"' for f in maps.ALL)))
    lines.append(array("const char *map_name", (f'"{f.map_id}"' for f in maps.ALL)))
    instructions, bodies = [], []
    for pos, eid, shared, rest, commands in sequences():
        bodies.append(f"{{{pos},{eid},{shared},{rest},{len(instructions)},{len(commands)}}}")
        for bank, index, p in commands:
            instructions.append(f"{{{bank},{index},{len(p)},{quoted(p)}}}")
    if len(bodies) != 78:
        raise ValueError("R3 practice event count changed")
    lines.append(array("Instruction extra", instructions))
    lines.append(array("Event events", bodies))
    parts = []
    for line in (BASE / "wolf.sha256").read_text("ascii").splitlines():
        digest, name = line.split()
        parts.append(f'{{"{name}","{digest}"}}')
    if len(parts) != 26:
        raise ValueError("Check the Wolf models")
    lines.append(array("Part wolf", parts))
    markers = sorted(Path(s).name.split(".")[0] for s in recipe._markers())
    streams = [s.split() for s in (BASE / "vertices.sha256").read_text("ascii").splitlines()]
    if [name for _, name in streams] != markers:
        raise ValueError("The model fingerprints no longer match the reviewed character list")
    lines.append(array("Part character", (f'{{"{name}","{digest}"}}' for digest, name in streams)))
    faces = []
    for line in recipe.HELD.read_text("ascii").splitlines():
        name, original, mesh, mat, count, selection = line.split()
        mask = base64.b64decode(selection, validate=True)
        if len(mask) != (int(count) + 7) // 8:
            raise ValueError(f"Unexpected vertex mask for {name}")
        faces.append(f'{{"{name}",{int(mesh)},{int(mat)},{int(count)},{quoted(mask)}}}')
    lines.append(array("Surface held", faces))
    return "\n".join(lines).encode("ascii")


def build(zig, minhook, destination, *, test=False):
    if destination.exists():
        raise FileExistsError(destination)
    if subprocess.check_output([zig, "version"], text=True).strip() != "0.13.0":
        raise ValueError("Expected Zig 0.13.0")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="build-", dir=destination.parent, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        (work / "rules.h").write_bytes(rules())
        sources = []
        for line in (BASE / "minhook.sha256").read_text("ascii").splitlines():
            digest, name = line.split()
            b = (minhook / name).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(b).hexdigest() != digest:
                raise ValueError(f"Check the MinHook dependency: {name}")
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b)
            if name.endswith(".c"):
                sources.append(name)
        for name in ("practice.cpp", "events.h", "models.h", "material.h"):
            (work / name).write_bytes((BASE / name).read_bytes().replace(b"\r\n", b"\n"))
        env = dict(os.environ, SOURCE_DATE_EPOCH="0")
        flags = ["-O2", "-DNDEBUG", "-fno-ident", "-ffile-prefix-map=" + str(work) + "=."]
        for name in sources:
            subprocess.run([zig, "cc", *flags, "-c", name, "-o", Path(name).stem + ".o"],
                           cwd=work, env=env, check=True)
        if test:
            flags.append("-DR3_TEST")
        subprocess.run([zig, "c++", "-std=c++17", *flags, "-shared", "-s", "-lbcrypt", "-Iinclude",
                        "practice.cpp", *(Path(s).stem + ".o" for s in sources),
                        "-o", "R3Practice.dll"], cwd=work, env=env, check=True)
        (work / "R3Practice.dll").rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zig", type=Path, required=True)
    p.add_argument("--minhook", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    build(a.zig.resolve(), a.minhook.resolve(), a.output.resolve(), test=a.test)
