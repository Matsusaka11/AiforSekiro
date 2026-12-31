"""Install or verify the pinned public R3 bundle without touching personal models."""
import argparse
from pathlib import Path
from zipfile import BadZipFile

from enemy_vision.release_memory import EMMA_ARCHIVE, SOURCE_EMMA
from .replay import HERE, read_weights


def install(archive, root, *, portable=False):
    """The portable builder already supplies a dedicated read-only root."""
    data = read_weights(archive)
    root = root.resolve()
    paths = {}
    for name, raw in data.items():
        path = root / name
        if not portable and name == EMMA_ARCHIVE.as_posix():
            path = root / "outputs" / SOURCE_EMMA
        if path.resolve() != path or not path.is_relative_to(root) or path.is_symlink():
            raise ValueError(f"Unexpected install path: {path}")
        if path.exists():
            if (not path.is_file() or path.stat().st_nlink != 1
                    or path.stat().st_size != len(raw) or path.read_bytes() != raw):
                raise FileExistsError(f"Conflicting R3 file, nothing replaced: {path}")
            continue
        paths[name] = path
    for name, path in paths.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(data[name])
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        installed = install(args.archive, HERE.parent)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Verified R3 weights, installed {installed} new files. Personal models unchanged.")


if __name__ == "__main__":
    main()
