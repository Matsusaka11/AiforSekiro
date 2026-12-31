"""Compare warning responses on private, held-out recordings without loading game controls."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from enemy_vision.exploration import Warning
from enemy_vision.warning_features import MODEL_SHA


def onsets(rows, field):
    """Time-only probe using two hits, a 250 ms reset and a 1.1 s cooldown.

    This intentionally omits the actual controller's targeting and action conditions.
    """
    active = False
    segment = last = triggered = None
    count = 0
    result = []
    for key, ns, old, new in rows:
        if key != segment:
            last = triggered = None
            count = 0
            active = False
            segment = key
        if last is not None and ns - last >= 250_000_000:
            active = False
            count = 0
        if (old, new)[field] < .72:
            count = 0
            continue
        count += 1
        last = ns
        if count >= 2 and not active and (triggered is None or ns - triggered >= 1_100_000_000):
            result.append((key, ns))
            triggered = ns
            active = True
    return result


def compare(run):
    path = run / "teacher/exploration.jsonl"
    with path.open(encoding="utf-8") as stream:
        plan = json.loads(stream.readline()).get("wall_plan") or {}
        detector = Warning(closeup=bool(plan.get("local") or plan.get("collect_local")), numeric=True)
        pairs = []
        previous = -1
        for row in map(json.loads, stream):
            if row.get("kind") != "plan" or "warn" not in row or row["warn"] is None:
                continue
            frame = int(row["frame"])
            if frame <= previous or (pairs and row["source_ns"] <= pairs[-1][1]):
                raise ValueError("Expected strictly increasing frame numbers and source times")
            previous = frame
            jpg = run / "student" / f"{frame:08d}.jpg"
            if not jpg.is_file():
                raise ValueError("Evaluation needs the complete original recording")
            image = cv2.imdecode(np.frombuffer(jpg.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode frame {frame}")
            new = detector(image, row.get("lock"))
            pairs.append((row["segment"], row["source_ns"], row["warn"], new))
    return metrics(pairs)


def metrics(pairs):
    if not pairs:
        raise ValueError("No warning observations")
    scores = np.asarray([row[-2:] for row in pairs]).T
    if not np.isfinite(scores).all():
        raise ValueError("Invalid warning observation")
    a, b = scores >= .72
    old, new = onsets(pairs, 0), onsets(pairs, 1)
    remaining = list(old)
    matches = []
    for key, t in new:
        hit = next(((k, s) for k, s in remaining if key == k and abs(s - t) <= 150_000_000), None)
        if hit:
            remaining.remove(hit)
            matches.append((t - hit[1]) / 1e6)
    delta = np.abs(matches)
    return dict(frames=len(pairs), old=int(a.sum()), new=int(b.sum()), both=int((a & b).sum()),
                changed_soft=int(np.sum((scores[0] >= .45) != (scores[1] >= .45))),
                changed_hard=int((a != b).sum()), same_tick=matches.count(0),
                old_onsets=len(old), new_onsets=len(new), paired_150ms=len(matches),
                unpaired_old=len(remaining), unpaired_new=len(new)-len(matches),
                median_delta_ms=round(float(np.median(delta)), 2) if matches else None,
                max_delta_ms=round(float(delta.max()), 2) if matches else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if len({p.resolve(strict=True) for p in args.runs}) != len(args.runs):
        parser.error("Specify each recording once")
    cv2.setNumThreads(1)
    print("peril-signal SHA-256", MODEL_SHA)
    for i, run in enumerate(args.runs, 1):
        print(i, json.dumps(compare(run)), flush=True)
