"""Fit the optional warning signal using private recordings and legacy numeric scores.

Use independent training runs. This offline experiment never installs a model,
changes the R3 defender or reads a validation run on its own.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from enemy_vision.exploration import Warning
from enemy_vision.warning_features import BINS, VERSION, WINDOW, _strokes, basis, candidate


def rows(folder):
    paths = sorted(folder.glob("*.jpg"))
    if not paths:
        raise ValueError(f"No student frames in {folder.name}")
    for path in paths:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable frame {path.name}")
        if image.shape != (540, 960, 3):
            image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
        pair = candidate(image)
        if pair is not None:
            yield pair[0]


def examples(pixels, teacher, rng):
    """Use peaks, their neighbours and background windows with soft teacher scores."""
    channels = pixels, _strokes(pixels)
    scores = np.stack([cv2.matchTemplate(x, ref[index], cv2.TM_CCOEFF_NORMED)
                       for index, x in enumerate(channels) for ref in teacher.patterns], axis=-1)
    h, w = scores.shape[:2]
    peak = scores.reshape(-1, 4).argmax(0)
    dy, dx = rng.integers(-2, 3, (2, 4))
    near = np.clip(peak // w + dy, 0, h-1) * w + np.clip(peak % w + dx, 0, w-1)
    idx = np.concatenate((peak, peak, near, rng.integers(h*w, size=4)))
    patches = [np.lib.stride_tricks.sliding_window_view(x, (WINDOW, WINDOW))[idx//w, idx%w]
               for x in channels]
    return np.stack(patches).astype(np.float32), scores.reshape(-1, 4)[idx]


def fit(frames, teacher):
    """Ridge regression on window frequencies. Retain only batch statistics between steps."""
    if len(teacher.patterns) != 2:
        raise ValueError("Expected two private teacher references")
    a = basis()
    n = BINS * BINS
    gram = np.zeros((2, n, n), np.float64)
    cross = np.zeros((2, n, 2), np.float64)
    count = 0
    batch = []

    def accumulate():
        xs, ys = zip(*batch)
        labels = np.concatenate(ys)
        for j, windows in enumerate(np.concatenate(xs, axis=1)):
            windows -= windows.mean((1, 2), keepdims=True)
            windows /= np.maximum(windows.std((1, 2), keepdims=True), .4)
            features = (a @ windows @ a.T).reshape(-1, n).astype(np.float64)
            gram[j] += features.T @ features
            cross[j] += features.T @ labels[:, j*2:j*2+2]
        batch.clear()

    rng = np.random.default_rng(505)
    with threadpool_limits(limits=1):
        for pixels in frames:
            batch.append(examples(pixels, teacher, rng))
            count += 1
            if len(batch) == 128:
                accumulate()
        if batch:
            accumulate()
        if count < 100 or not np.any(cross):
            raise ValueError("Too few useful candidate windows")
        weights = np.stack([np.linalg.solve(g + np.eye(n), c).T for g, c in zip(gram, cross)])
    payload = dict(license="CC BY-NC 4.0", author="Matsusaka11", version=VERSION,
                   weights=np.round(weights.reshape(2, 2, BINS, BINS), 9).tolist())
    return count, (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--reference", type=Path, required=True, help="Legacy private reference student folder")
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="Independent student folders")
    parser.add_argument("--output", type=Path, required=True, help="New JSON for review. Never auto-installed.")
    args = parser.parse_args()
    directories = {p.resolve(strict=True) for p in [args.reference, *args.training]}
    if len(directories) != len(args.training) + 1 or not all(p.is_dir() for p in directories):
        parser.error("Use distinct directories for the reference and each training run")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Specify a new output file")
    cv2.setNumThreads(1)
    count, raw = fit((frame for folder in args.training for frame in rows(folder)), Warning(args.reference))
    with args.output.open("xb") as out:
        out.write(raw)
    print(count, "candidate frames,", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
