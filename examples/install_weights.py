"""Install the pinned public R3 bundle into an empty checkout without replacing files."""
import argparse
from pathlib import Path
from zipfile import BadZipFile

from .replay import HERE, read_weights


def install(archive, root):
    data = read_weights(archive)
    root = root.resolve()
    paths = {name: root / name for name in data}
    for path in paths.values():
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Path outside checkout: {path}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Already present: {path}. Use a fresh checkout.")
    for name, path in paths.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(data[name])
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        installed = install(args.archive, HERE.parent)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Installed {installed} verified R3 files under outputs/.")


if __name__ == "__main__":
    main()
