"""Static local motion viewer, linked to the original WGC JPEGs."""
from collections import defaultdict
from contextlib import closing
from html import escape
import json
from pathlib import Path
import sqlite3

from .motion_gallery import _strip


def _students(check):
    if not check:
        return ""
    if "skipped" in check:
        return "<p>跳过本场学生对照。"+escape(check["skipped"])+"</p>"
    lines = [f'<details><summary>实战选招与两个识别器的对照　·　用此前 {check["training_runs"]} 场训练</summary>',
             '<p>战后重放当时可见的画面与坐标。两路结果分别列出，联合判断才是实战选招所用的编号。只与开局教师库比较。</p>']
    for key, name in (("groups","直接学动作组"),("phases","先认片段，再看所属组"),
                      ("phase_exact","要求组内片段也一致")):
        r = check["trials"][key]
        lines.append(f'<p><b>{name}</b>　本场可核对 {r["classifiable"]} 段，首次稳定判断一致 '
                     f'{r["first_correct"]} 段，不一致 {r["first_wrong"]} 段，未报号 {r["silent"]} 段。'
                     f'另有 {r["not_trained"]} 段的编号不在该学生训练范围内。</p>')
    if check.get("choice_error"):
        lines.append("<p>选择时刻暂不可核对。"+escape(check["choice_error"])+"</p>")
    elif check["choices"]:
        n = check["choices"]
        for key, name in (("combined","联合判断"),("groups","只看动作组"),("phases","只看单次挥刀")):
            if key not in check["at_choices"]:
                continue
            r = check["at_choices"][key]
            note = f'其中 {r["phase_agree"]} 次具体阶段也一致。' if key!="groups" else ""
            if key=="combined":
                note += f'逐次复算与原决策记录有 {r["mismatches"]} 处差异。'
            lines.append(f'<p>{name}在 {n} 个选择时刻报号 {r["identified"]} 次，'
                         f'与教师一致 {r["agree"]} 次，不一致 {r["disagree"]} 次，'
                         f'教师未知 {r["unknown"]} 次。{note}</p>')
    lines.append('<a href="action-students.json">逐段和逐次选择的判断 ↗</a></details>')
    return "".join(lines)


def render(output, rows, summary, locations, numbers, *, mode="x", audit=False):
    groups = summary["action_groups"]
    uid = summary["run_id"]
    examples = defaultdict(list)
    # An old report can be regenerated without importing a later assignment:
    # compare only immutable founding samples of phases visible at this date.
    with closing(sqlite3.connect(Path(groups["memory"]).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        for phase, raw in db.execute("SELECT phase,info FROM samples WHERE founder=1 ORDER BY serial"):
            if str(phase) not in groups["phase_actions"]:
                continue
            ref = json.loads(raw)
            key = ref["run_id"]
            if key in locations:
                strip = _strip(locations[key], numbers(key), ref, output)
                if strip:
                    examples[phase].append(dict(**strip, episode=ref["episode"], same=key==uid))
    items = []
    for row in rows:
        a = row["action"]
        current = _strip(locations[uid], numbers(uid), row, output)
        items.append(dict(view=current, episode=row["episode"], old=row.get("frozen_id"),
                          old_new=row.get("new_id"), changes=len(row.get("evidence", {}).get("changes", [])),
                          **a))
    spans = [json.loads(line) for line in (output/"action-groups.jsonl").read_text("utf-8").splitlines()]
    data = dict(items=items, examples=examples, spans=spans, groups=groups, audit=audit)
    data["groups"] = {k:v for k, v in groups.items() if k != "memory"}
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    speed = summary.get("game_speed")
    rate = "倍率未知" if speed is None else f"{speed} 倍速"
    title = f"{locations[uid].name}　·　标称 {summary['nominal_fps']} 帧/秒　·　{rate}"
    page = Path(__file__).with_name("action_gallery.html").read_text(encoding="utf-8")
    with (output/"actions.html").open(mode, encoding="utf-8") as stream:
        page = page.replace("__STUDENTS__", _students(summary.get("action_students")))
        stream.write(page.replace("__TITLE__", escape(title)).replace("__DATA__", payload))
