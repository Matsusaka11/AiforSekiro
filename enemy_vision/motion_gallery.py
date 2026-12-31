"""Generate a local, offline inspector using only the user's archived JPEGs."""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from html import escape
import json
import os
from pathlib import Path
from .motion_sequences import snapshot
from urllib.parse import quote


def _source(folder, output):
    try:
        return quote(Path(os.path.relpath(folder, output)).as_posix(), safe="/.")
    except ValueError:  # A database can refer to an archive on another drive.
        return folder.as_uri()


def _strip(folder, numbers, ref, output):
    start, peak, end = (ref[k] for k in ("start", "peak", "end"))
    available = numbers[bisect_left(numbers, start):bisect_left(numbers, end)]
    if not available:
        return None
    targets = [start, (start+peak)/2, peak, (peak+end)/2, end-1]
    picks = [min(available, key=lambda n:abs(n-t)) for t in targets]
    return dict(folder=folder.name, path=_source(folder/"student", output),
                start=start, peak=peak, end=end, picks=picks)


def render(output, frames, rows, summary):
    output = Path(output)
    current = summary["run_id"]
    sequences, archive, sources = snapshot(summary["memory"], summary, rows)
    locations = {key:Path(source) for key,source in sources.items()}
    mode = "x"
    with (output/"sequences.json").open(mode, encoding="utf-8") as stream:
        json.dump(sequences, stream, ensure_ascii=False, indent=2)

    @lru_cache(maxsize=None)
    def numbers(key):
        if key == current:
            return [f["frame"] for f in frames]
        try:
            with (locations[key]/"teacher"/"frames.jsonl").open(encoding="utf-8-sig") as stream:
                return [json.loads(line)["frame"] for line in stream]
        except (OSError, ValueError, KeyError):
            return []

    items = []
    for row in rows:
        ref = row["nearest"]
        other = None
        if ref and ref["run_id"] in locations:
            key = ref["run_id"]
            other = _strip(locations[key], numbers(key), ref, output)
        items.append(dict(status=row["status"], before=row["known_before"], new=row["new_id"],
                          action=row.get("action"),
                          group=row["group_after_session"], segment=row["segment"],
                          left=_strip(locations[current], numbers(current), row, output),
                          right=other, distance=ref and ref["distance"],
                          changes=[v["kind"] for v in row["evidence"]["changes"]],
                          suggestions=[v["status"] for v in row["evidence"]["suggestions"]]))
    learning = summary["learning"]
    speed = "倍率未知" if summary["game_speed"] is None else f"{summary['game_speed']} 倍速"
    subtitle = (f"{locations[current].name}　·　标称 {summary['nominal_fps']} 帧/秒　·　{speed}　·　"
                f"候选 {len(items)} 段　·　沿用编号 {learning['recognized']} 段　·　新增 {len(learning['new_ids'])} 组")
    groups = summary.get("action_groups")
    if groups is not None:
        from .action_gallery import render as grouped
        grouped(output, rows, summary, locations, numbers, mode=mode)
        subtitle = (f"{locations[current].name}　·　标称 {summary['nominal_fps']} 帧/秒　·　{speed}　·　"
                    f"开局动作组认出 {groups['recognized']}/{groups['candidates']} 段，战后新增 "
                    f"{len(groups['new_ids'])} 组。下方逐段核对教师记录的片段编号。")
    payload = json.dumps(items, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("motion_gallery.html").read_text(encoding="utf-8")
    with (output/"index.html").open(mode, encoding="utf-8") as stream:
        compare = '<a href="actions.html">查看教师动作分组和原图 ↗</a>' if groups is not None else ""
        stream.write(html.replace("__COMPARISON__",compare).replace("__SUBTITLE__", escape(subtitle)).replace("__ITEMS__", payload))
    by_id = defaultdict(list)
    for entry in archive:
        key = entry["run_id"]
        strip = _strip(locations[key], numbers(key), entry, output)
        if strip:
            by_id[entry["label"]].append(dict(strip, status=entry["status"]))
    groups = json.dumps(by_id, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    matches = json.dumps(sequences["matches"], ensure_ascii=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("motion_library.html").read_text(encoding="utf-8")
    with (output/"library.html").open(mode, encoding="utf-8") as stream:
        stream.write(html.replace("__MATCHES__", matches).replace("__GROUPS__", groups))
