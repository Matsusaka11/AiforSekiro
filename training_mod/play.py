"""Source launcher. Only an explicit --launch reaches ME3."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from portable import player, practice_recipe
from portable.versions import ME3, verify
from .prepare import check


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--launch", action="store_true")
    args = parser.parse_args(argv)
    bundled = player.APP / ".build/native/me3"
    me3 = os.environ.get("ME3")
    if not me3 and bundled.is_dir():
        for name, expected in ME3.items():
            verify(bundled / name, expected)
        me3 = bundled / "bin/me3.exe"
    me3 = me3 or shutil.which("me3.exe")
    if not me3 or not Path(me3).is_file():
        raise ValueError("请将 ME3 环境变量设为 me3.exe 的完整路径，或将它所在的目录加入 PATH。")
    game = player.find_game()
    root = check(game)
    command = player.launch_args(game, executable=Path(me3).resolve(),
                                 packages=(root / practice_recipe.VISUAL, root / practice_recipe.EVENTS))
    if args.launch:
        return subprocess.call(command)
    if args.dry_run:
        print(json.dumps(command, ensure_ascii=False))
    print("已找到 ME3。未启动游戏。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
