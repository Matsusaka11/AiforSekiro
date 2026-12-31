"""Export only numerical R3 history from the frozen project using read-only database connections."""
import argparse
from contextlib import closing
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sqlite3
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from enemy_vision import (action_groups, action_store, arena_memory, encounter_training, encounters,
                          exploration_memory, group_credit, motion_policy, release_memory)
from enemy_vision.action_validation import bundle
from .versions import digest
from examples.replay import DATA_LICENSE, license_bytes


def encode(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def teacher_samples(path, boss):
    """Fixed stage founders only. Do not ship session paths, screenshots, or the SQLite container."""
    import numpy as np
    with readonly(path) as db:
        records = list(db.execute("SELECT target,phase,window FROM samples WHERE founder=1 ORDER BY phase,serial"))
    output = np.empty(len(records), dtype=release_memory.teacher_dtype())
    for i, (target, phase, window) in enumerate(records):
        if target not in encounters.TARGETS[boss] or phase != 1 + i // action_groups.SUPPORT:
            raise ValueError("Invalid R3 teaching samples")
        output[i] = target, phase, action_store._window(window)
    if not len(output) or len(output) % action_groups.SUPPORT:
        raise ValueError("Incomplete R3 teacher")
    return output.tobytes()


def export(project, destination):
    if release_memory.PORTABLE:
        raise ValueError("Export from source only")
    outputs = project.resolve() / "outputs"
    seal = outputs / "releases/R3-20261231/data-files.json"
    sealed = {row["path"]: row["sha256"] for row in json.loads(seal.read_bytes())["weights-memory.zip"]}
    encounters.ROOT = outputs
    items, stats = {}, {}
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("boss", "session_key", "in_action_catalog", "policy", "frame", "episode",
                     "context", "action", "reward", "receipt_status"))
    for boss in release_memory.SEEDED:
        folder = encounters.bank(boss)
        catalog = folder / "motions.sqlite3"
        scores = folder / "exploration.sqlite3"
        models = bundle(catalog)
        actions = action_store.companion(catalog)
        for path in (catalog, scores, actions, models / "manifest.json", models / "groups.npz", models / "phases.npz"):
            if digest(path) != sealed[path.relative_to(outputs.parent).as_posix()]:
                raise ValueError(f"Not the sealed R3 input: {path.name}")
        encounter_training.check_bank(folder)
        view = group_credit.snapshot(scores, models, catalog, archive=outputs / "teacher-live",
                                     target=encounters.PRIMARY[boss])
        record = json.loads(view["snapshot"])
        ids = {uid: f"R{i:02d}" for i, uid in enumerate(record["runs"], 1)}
        legacy = {}
        count = extra = 0
        with readonly(scores) as db:
            for policy, uid, frame, episode, context, action, reward, source in db.execute(
                    "SELECT policy,run_id,frame,episode,context,action,reward,source FROM attempts ORDER BY rowid"):
                if uid not in ids:
                    extra += 1
                    legacy.setdefault(uid, f"H{len(legacy)+1:02d}")
                if not all(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", word)
                           for word in (policy, context, action, source)):
                    raise ValueError("Unexpected rating metadata")
                writer.writerow((boss, ids.get(uid, legacy.get(uid)), int(uid in ids), policy, frame,
                                 episode, context, action, repr(reward), source))
                count += 1
        items[boss + "/" + motion_policy.MODEL_FILE] = view["data"]
        items[boss + "/" + motion_policy.PHASE_FILE] = view["phase_data"]
        items[boss + "/" + motion_policy.SNAPSHOT_FILE] = view["snapshot"]
        items[boss + "/perils.json"] = encode(exploration_memory.load_perils(scores))
        items[boss + "/arena.json"] = encode(arena_memory.prepare(boss))
        items[boss + "/founders.bin"] = teacher_samples(actions, boss)
        stats[boss] = dict(registered=len(ids), ratings=count, student_actions=len(record["labels"]),
                           student_phases=len(record["stages"]["labels"]),
                           trained=len(json.loads((models / "manifest.json").read_bytes())["runs"]),
                           extra_ledger_rows=extra, references=len(record["references"]),
                           legacy_ids=sorted(sha256(uid.encode()).hexdigest() for uid in legacy),
                           excluded_injuries=len(record["held_injuries"]),
                           near_attack_probability=group_credit.probabilities(view["pooled"])["near"]["attack"])
        print(boss, len(ids), count, flush=True)
    items["ratings.csv"] = stream.getvalue().encode("utf-8")
    manifest = dict(schema="aiforsekiro.experience/1", checkpoint="R3-20261231", opponents=stats,
                    files={key: sha256(raw).hexdigest() for key, raw in items.items()})
    raw = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if sha256(raw).hexdigest() != release_memory.HISTORY_SHA:
        raise ValueError(f"Not the reviewed snapshot. Manifest SHA-256 {sha256(raw).hexdigest()}")
    items["manifest.json"] = raw
    items[DATA_LICENSE] = license_bytes()
    with ZipFile(destination, "x") as z:
        for name, data in sorted(items.items()):
            entry = ZipInfo(name, (2026, 12, 31, 0, 0, 0))
            z.writestr(entry, data, compress_type=ZIP_DEFLATED)
    print(digest(destination), destination.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    export(args.project, args.destination)


if __name__ == "__main__":
    main()
