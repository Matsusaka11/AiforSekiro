"""Prepare or verify local practice assets. This command never launches the game."""
import argparse
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile

from enemy_vision import release_memory
from portable import game_practice, player, practice_recipe, practice_tools, prepare
from portable.versions import verify
from . import loop_check


def check(game):
    verify(game / "sekiro.exe", loop_check.GAME_SHA)
    prepare.check_location(release_memory.data_root(), game)
    cache = prepare.active_cache()
    if game_practice.selected(cache):
        game_practice.verify_profile(cache, game)
        game_practice.prepared()
        return cache
    root = cache if cache is not None else Path(__file__).resolve().parent
    if not (root / practice_recipe.VISUAL).is_dir():
        raise ValueError("缺少练习资源。请先运行 python -B -m training_mod.prepare")
    count, events = prepare.verify_set(root)
    print(f"已核对 PC 1.06、{count} 份外观、19 张地图和 {events} 个练习事件。")
    print(root)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", "--list-sources", action="store_true", help="Print the loose input list")
    group.add_argument("--check", action="store_true", help="Verify the installation without writing files")
    parser.add_argument("--game", type=Path, help="sekiro.exe or its directory")
    parser.add_argument("--source", type=Path, help="Local materials as a folder or ZIP")
    parser.add_argument("--fetch-tool", action="store_true", help="Allow downloading verified Yabber 1.3.1")
    args = parser.parse_args(argv)
    if (args.list or args.check) and (args.source or args.fetch_tool):
        parser.error("--source and --fetch-tool are for preparation only")
    if args.list:
        print("\n".join(practice_recipe.source_names()))
        return 0
    game = player.find_game(args.game)
    if args.check:
        check(game)
        return 0
    try:
        prepare.prepare(game, source=args.source, fetch=args.fetch_tool)
    except practice_tools.NeedTool as exc:
        print(exc, file=sys.stderr)
        return practice_tools.TOOL_EXIT
    except prepare.NeedSource as exc:
        print(exc, file=sys.stderr)
        return prepare.MISSING_EXIT
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, BadZipFile, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
