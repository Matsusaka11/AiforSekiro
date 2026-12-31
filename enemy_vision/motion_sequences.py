"""Retrospective repetition and branching of adjacent teacher labels."""

from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

MAX_GAP_NS = 180_000_000
MAX_LENGTH = 6


def _adjacent(x, y):
    return (all(x[k] == y[k] for k in ("run_id","segment","episode","target_id"))
            and 0 <= y["start_ns"] - x["end_ns"] <= MAX_GAP_NS)


def sequences(motions):
    """Count disjoint repeats per pattern. Never jump over an unknown or a gap."""
    groups = defaultdict(list)
    for i, first in enumerate(motions):
        if first["label"] is None:
            continue
        seq = [first["label"]]
        for j in range(i+1, min(i+MAX_LENGTH, len(motions))):
            last = motions[j]
            if not last["label"] or not _adjacent(motions[j-1], last):
                break
            seq.append(last["label"])
            found = groups[tuple(seq)]
            if found and found[-1]["run_id"] == first["run_id"] and found[-1]["end"] > first["start"]:
                continue
            following = motions[j+1] if j+1 < len(motions) else None
            after = following["label"] if following and _adjacent(last, following) else None
            found.append(dict(run_id=first["run_id"], segment=first["segment"],
                              start=first["start"], end=last["end"], following=after))
    return groups


def snapshot(memory, summary, rows):
    """Use only classes that already existed before this fight for comparisons.

    Earliest exemplars can have been indexed retrospectively. Restrict to the
    prior run set AND to the prior class range to avoid using new promotions.
    """
    last_id = summary["learning"]["classes_before"]
    current = summary["run_id"]
    history, archive = [], []
    path = Path(memory).resolve()
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        sources = {}
        for key, source in db.execute("SELECT run_id,source FROM runs ORDER BY rowid"):
            if key == current:
                break
            sources[key] = source
        for key, label, info, status, evidence in db.execute(
                "SELECT run_id,label,info,status,evidence FROM motions ORDER BY rowid"):
            if key not in sources and key != current:
                continue
            item = json.loads(info)
            if key in sources:
                prior = f"{label:03d}" if label is not None and label <= last_id else None
                history.append(dict(item, label=prior))
            # Rebuilding a past report must never expose a label created later.
            if label is not None and label <= summary["learning"]["classes_after"]:
                archive.append(dict(item, label=f"{label:03d}", status=status, evidence=json.loads(evidence)))
    current_hits = [dict(r, label=r["frozen_id"]) for r in rows]
    old, observed = sequences(history), sequences(current_hits)
    known = {k:v for k,v in old.items() if len(v) >= 2}
    shared = []
    for key, hits in known.items():
        if key in observed:
            shared.append(dict(labels=key, historical=hits, observations=observed[key],
                               continuations=dict(Counter(h["following"] for h in hits if h["following"]))))
    shared.sort(key=lambda s:(-len(s["labels"]), -len(s["observations"]), s["labels"]))
    report = dict(max_gap_ms=MAX_GAP_NS//1_000_000, min_length=2, max_length=MAX_LENGTH,
                  historical_patterns=len(known), repeated_patterns=len(shared),
                  distinct_lengths=dict(Counter(str(len(item["labels"])) for item in shared)),
                  matches=shared)
    sources[current] = summary["source"]
    return report, archive, sources

