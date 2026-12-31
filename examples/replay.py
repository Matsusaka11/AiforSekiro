"""Read the public Emma excerpt. Optionally rerun both R3 guards on its original inputs."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

HERE = Path(__file__).resolve().parent
SHARED = "outputs/weapon-geometry/reflection-guard-1/guard.npz"
EMMA = "outputs/teacher-memory-r3/emma/enemy-guard-3-front-unspecified.npz"
SECOND = 1_000_000_000
TOLERANCE = 1e-5
DATA_LICENSE = "DATA_LICENSE.md"


def license_bytes():
    """Use LF for the notice even in a CRLF checkout."""
    return (HERE.parent / DATA_LICENSE).read_text(encoding="utf-8").encode("utf-8")


def check_members(archive, expected, message):
    """Accept the sealed R3 payload or the same files plus the exact v1 notice."""
    names = archive.namelist()
    members = list(expected)
    if DATA_LICENSE in names:
        notice = license_bytes()
        item = archive.getinfo(DATA_LICENSE)
        if item.file_size != len(notice) or archive.read(item) != notice:
            raise ValueError("Unexpected R3 data license")
        members.append(DATA_LICENSE)
    if sorted(names) != sorted(members):
        raise ValueError(message)


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_excerpt():
    rows = read_csv("emma-scores.csv")
    inputs = read_csv("emma-inputs.csv")
    previous = (-1, -SECOND - 1)
    for row in rows:
        frame, t, age = (int(row[k]) for k in ("frame", "time_ns", "age_ns"))
        if not (frame > previous[0] and previous[1] < t < 8 * SECOND and 0 <= age < SECOND):
            raise ValueError(f"Invalid timing at frame {frame}")
        for key in ("shared", "specialist"):
            if not 0 <= float(row[key]) <= 1 or row[key + "_alert"] not in ("0", "1"):
                raise ValueError(f"Invalid {key} output at frame {frame}")
        previous = (frame, t)
    if not rows or int(rows[0]["time_ns"]) > -500_000_000:
        raise ValueError("Missing warm-up frames")
    return rows, inputs


def read_weights(archive):
    # Never unpack arbitrary archive members or deserialize Python objects.
    hashes = {}
    for line in (HERE / "weights.sha256").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        hashes[name] = digest
    with ZipFile(archive) as z:
        check_members(z, hashes, "Expected the four files in AiforSekiro-R3-weights.zip")
        files = {}
        for name, expected in hashes.items():
            if z.getinfo(name).file_size > 1_000_000:
                raise ValueError(f"Unexpected file size for {name}")
            data = z.read(name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            files[name] = data
    return files


def reproduce(rows, archive):
    files = read_weights(archive)
    import numpy as np
    from enemy_vision import guard_forecast, reflection_guard, specialist_guard

    with TemporaryDirectory() as folder:
        path = Path(folder) / "guard.npz"
        path.write_bytes(files[SHARED])
        baseline = reflection_guard.SharedStudent("emma", path=path)
    expert = specialist_guard.Network.load(files[EMMA], "emma", "front", None)
    alert = guard_forecast.Alert(expert.info["cutoff"])
    with np.load(HERE / "emma-features.npz", allow_pickle=False) as data:
        x = data["x"]
    if x.shape != (len(rows), 166) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Invalid R3 features")
    # The whole excerpt has one uninterrupted track and one authorization.
    # Absolute clocks and recording identifiers have been removed.
    stamp = dict(run_id="emma-example", target_id=1110900, segment=1, episode=1, track_start_ns=0)
    checked, max_error = 0, 0.0
    for i, (row, sample) in enumerate(zip(rows, x, strict=True)):
        t = int(row["time_ns"]) + SECOND
        frame = dict(stamp, source_ns=t, frame=int(row["frame"]))
        shared = baseline.step(frame, i > 0, sample[:96] if sample[160] else None,
                               sample[96:160] if sample[162] else None)
        _, prob = expert.forecast(baseline.current)
        if prob is None or shared["score"] is None:
            raise ValueError(f"Missing observation at frame {frame['frame']}")
        risk = float(guard_forecast.risk(prob, int(row["age_ns"])))
        suggested = alert.step(t, i > 0, risk)
        if t < SECOND:
            continue
        for name, score, fired in (("shared", shared["score"], shared["suggest"]),
                                   ("specialist", risk, suggested)):
            error = abs(score - float(row[name]))
            if not math.isfinite(error) or error > TOLERANCE or bool(fired) != bool(int(row[name + "_alert"])):
                raise ValueError(f"{name} output differs at frame {frame['frame']} (error {error:.3g})")
            max_error = max(max_error, error)
        checked += 1
    return checked, max_error


def summarize(rows, inputs):
    visible = [r for r in rows if int(r["time_ns"]) >= 0]
    lines = ["Emma  |  145-153 s of two separate practice fights  |  logged inputs"]
    for fight, title in (("1", "Shared    "), ("5", "Specialist")):
        events = [e for e in inputs if e["fight"] == fight]
        times = [int(e["press_ns"]) / SECOND for e in events if e["action"] == "guard"]
        attacks = sum(e["action"] == "attack" for e in events)
        when = ", ".join(f"+{t:.3f}" for t in times)
        lines.append(f"  #{fight} {title}  {attacks} attacks, {len(times)} guard presses (s)  {when}")
    shared = sum(int(r["shared_alert"]) for r in visible)
    expert = sum(int(r["specialist_alert"]) for r in visible)
    lines.append(f"Same {len(visible)} frames of #5  |  shared alerts {shared}, specialist alerts {expert}")
    lines.append("Only the specialist controlled guard in #5. A press does not confirm a deflection.")
    lines.append("\nFull fights  |  per active minute, with automatic healing")
    lines.append("  Fight    Wolf HP bars lost    Attacks    Emma HP lost")
    for record in json.loads((HERE / "emma-results.json").read_text(encoding="utf-8")):
        rates = record["per_minute"]
        attacks = 60 * record["counts"]["attacks"] / record["active_seconds"]
        lines.append(f"  #{record['fight']}       {rates['wolf_max_hp_loss']:>6.2f}              "
                     f"{attacks:>5.2f}       {rates['enemy_max_hp_loss']:>6.2%}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, metavar="ZIP",
                        help="validate the R3 bundle and rerun both guards on fight #5")
    args = parser.parse_args(argv)
    try:
        rows, inputs = load_excerpt()
        print(summarize(rows, inputs))
        if args.weights:
            frames, error = reproduce(rows, args.weights)
            print(f"\nVerified both scores and alerts on {frames} frames. Maximum absolute error {error:.3g}.")
        else:
            print("\nLog replay only. Use --weights with the separate R3 ZIP to run inference.")
    except (OSError, ValueError, BadZipFile, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
