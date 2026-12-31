"""Read only the allowlisted practice inputs from a player's local ZIP."""
from pathlib import Path
import shutil
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

from . import practice_recipe as recipe

LOCAL = "AiforSekiro-R3-Win64-Local.zip"
SOURCES = "AiforSekiro-R3-sources.zip"
MAX_TOTAL = 1024 ** 3


def _names(local):
    if local:
        root = "AiforSekiro/app/"
        visuals = recipe._visual_names(recipe.inventory())
        return [root + "training_mod/" + recipe.VISUAL + "/" + name for name in visuals] + [
            root + "training_mod/loop/event/" + f.file for f in recipe.maps.ALL
        ] + [root + "baseline/warning.bin"]
    return [*recipe.source_names(), *("event/" + f.map_id + ".emevd" for f in recipe.maps.ALL)]


def _extract(archive, dest):
    """Paths come from the reviewed recipe, never from arbitrary archive entries."""
    listing = archive.infolist()
    if len(listing) > 50000:
        raise ValueError("素材 ZIP 条目过多。请选择仅包含所需素材的目录。")
    local = any(p.filename == "AiforSekiro/app/PORTABLE-R3" for p in listing)
    names = set(_names(local))
    selected = {}
    total = 0
    for item in listing:
        name = item.filename
        if name not in names:
            continue
        if (name in selected or name != item.orig_filename or item.flag_bits & 1
                or item.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                or item.external_attr >> 28 == 10 or not 0 < item.file_size <= recipe.MAX_FILE):
            raise ValueError(f"素材 ZIP 含有重复或不支持的条目。{name}")
        selected[name] = item
        total += item.file_size
    if not selected or total > MAX_TOTAL:
        raise ValueError("请检查素材 ZIP 的大小和目录。独立素材的 chr、parts、other、event 应放在压缩包根目录。")
    for name in names.intersection(selected):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(selected[name]) as src, target.open("xb") as output:
            shutil.copyfileobj(src, output)
    plan = recipe.inspect(dest)
    if plan is None:
        raise ValueError("素材 ZIP 缺少完整的外观或地图目录。")
    return plan


def stage(path, directory):
    """Ignore the ZIP's programs, DLLs, scripts and data unrelated to this build."""
    path = recipe.regular(Path(path), 2 * MAX_TOTAL)
    try:
        with ZipFile(path) as archive:
            return _extract(archive, directory)
    except (BadZipFile, NotImplementedError, EOFError) as exc:
        raise ValueError("素材 ZIP 损坏或格式不支持。") from exc
