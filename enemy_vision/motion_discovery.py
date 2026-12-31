"""Unsupervised, retrospective action proposals for a continuous WGC fight.

No student signals, button events, game outcomes, names or labelled cuts are
inputs. A candidate's endpoints use later frames so they are not predictions.
"""
from dataclasses import dataclass

import numpy as np

from .motion_features import BLADE, POSE, WIDTH
from .recording import connected
from .weapon_track import GAP_NS
from . import swing_cycle

STEP = 40_000_000  # Resample by camera time, independent of skipped frame slots.
PHASES = 13


@dataclass
class Motion:
    info: dict
    trace: np.ndarray


def _smooth(x):
    """Three-sample smoothing that ignores missing channels."""
    observed = np.isfinite(x)
    values = np.where(observed, x, 0.)
    def blend(a):
        p = np.pad(a.astype(np.float32), ((1, 1), (0, 0)), mode="edge")
        return (p[:-2] + 2*p[1:-1] + p[2:]) / 4
    weights = blend(observed)
    return np.where(weights >= .5, blend(values)/np.maximum(weights, .01), np.nan)


def _energy(x):
    # Change across 80 ms, robust to occasional incorrect blade components.
    delta = x[2:] - x[:-2]
    position = np.linalg.norm(delta[:, :2], axis=1)
    angle = np.linalg.norm(delta[:, 2:4], axis=1)
    length = np.abs(delta[:, 4])
    blade = np.minimum(position + .45*angle + .25*length, 2.5)
    pose = np.minimum(np.linalg.norm(delta[:, POSE], axis=1), 1.)
    movement = np.linalg.norm(x[1:-1, 7:10], axis=1)
    activity = (np.nan_to_num(blade) + .48*np.nan_to_num(pose)
                + .055*np.minimum(10., np.nan_to_num(movement)))
    return np.convolve(np.pad(activity, 1), [.2, .6, .2], mode="same")


def _nearest(times, query):
    high = np.searchsorted(times, query).clip(1, len(times)-1)
    return high - (query-times[high-1] <= times[high]-query)


def _block(frames, vectors, extra):
    times = np.asarray([f["source_ns"] for f in frames], dtype=np.int64)
    if times[-1] - times[0] < 7 * STEP:
        return
    grid = np.arange(times[0], times[-1]+1, STEP)
    indices = _nearest(times, grid)
    raw = vectors[indices]
    x = _smooth(raw)
    # Short occlusions affect the activity estimate only. No imputed pixels
    # or coordinates are handed to a template or a real-time student.
    energy = _energy(_smooth(swing_cycle.bridge_for_energy(raw, times[indices])))
    gaps = swing_cycle.clearance(raw, extra[indices,3] if extra is not None else None)
    for swing in swing_cycle.cycles(energy, gaps, np.isfinite(raw[:,0])):
        left, center, right = swing.start, swing.peak, swing.end
        passage = frames[indices[swing.passage]]
        # Sample by accumulated movement. A tiny shift between two near-equal
        # peaks must not stretch the first half of a motion into the second.
        start, peak, end = (frames[indices[i]] for i in (left, center, right))
        if not start["frame"] < passage["frame"] < end["frame"]:
            continue
        mass = np.cumsum(.18 + energy[left:right])
        ids = left + np.searchsorted(mass, (np.arange(PHASES)+.5)*mass[-1]/PHASES)
        trace = x[ids].copy()
        seen = vectors[indices[left:right]]
        blade = float(np.isfinite(seen[:, BLADE.start]).mean())
        body = float(np.isfinite(seen[:, POSE.start]).mean())
        world = float(np.isfinite(seen[:, 5]).mean())
        # Keep weak proposals in the audit, but never promote a glimpse or
        # a run of missing observations into a new movement prototype.
        usable = (body >= .55 and blade >= .50 and
                  np.isfinite(trace[:, 0]).sum() >= 7 and
                  np.isfinite(trace[:, POSE.start]).sum() >= 7)
        info = dict(run_id=start["run_id"], segment=start["segment"], episode=start["episode"],
                    target_id=start["target_id"], start=start["frame"], peak=peak["frame"],
                    end=end["frame"], start_ns=start["source_ns"], peak_ns=peak["source_ns"],
                    end_ns=end["source_ns"], peak_energy=round(float(energy[center]), 4),
                    blade_coverage=round(blade, 3), body_coverage=round(body, 3),
                    world_coverage=round(world, 3), usable=bool(usable))
        info["swing"] = dict(version=swing_cycle.VERSION, passage=passage["frame"],
                             passage_ns=passage["source_ns"], projection=swing.route,
                             complete=swing.complete)
        info["usable"] = bool(info["usable"] and swing.complete)
        yield Motion(info, trace)


def discover(frames, vectors, valid, *, extra=None):
    """Return ordered non-overlapping proposals without crossing a break."""
    if vectors.shape != (len(frames), WIDTH) or len(valid) != len(frames):
        raise ValueError("教师画面与动作特征数量不符。")
    if extra is not None and len(extra)!=len(frames):
        raise ValueError("锁定点与动作画面数量不一致。")
    start = None
    for i, frame in enumerate(frames):
        if i and (frame["source_ns"] <= frames[i-1]["source_ns"] or frame["frame"] <= frames[i-1]["frame"]):
            raise ValueError("教师动作要求时间和帧号严格递增。")
        if start is not None and (not valid[i] or not connected(frames[i-1], frame)
                                  or frame["source_ns"] - frames[i-1]["source_ns"] > GAP_NS):
            yield from _block(frames[start:i], vectors[start:i], None if extra is None else extra[start:i])
            start = None
        if valid[i] and start is None:
            start = i
    if start is not None:
        yield from _block(frames[start:], vectors[start:], None if extra is None else extra[start:])


def _direction(current, bank):
    """Penalize orthogonal or opposite blade travel despite similar blade angles."""
    # Use two-bin displacements to reduce jitter; only compare co-visible pairs.
    move = current[2:, :2] - current[:-2, :2]
    others = bank[:, 2:, :2] - bank[:, :-2, :2]
    seen = np.isfinite(others[:, :, 0]) & np.isfinite(move[:, 0])
    a = np.where(seen[:, :, None], move, 0.)
    b = np.where(seen[:, :, None], others, 0.)
    product = np.sqrt(np.sum(a*a, axis=(1, 2))*np.sum(b*b, axis=(1, 2)))
    similarity = np.sum(a*b, axis=(1, 2))/np.maximum(product, .001)
    penalty = .21 * np.clip(1 - similarity/.55, 0., 1.)
    return np.where((product > .20) & (seen.sum(axis=1) >= 4), penalty, .0)


def distances(motion, bank):
    """Distance to each stored trajectory. Allow a small shift around the peak."""
    if not bank:
        return np.empty(0, dtype=float)
    past = np.stack([m.trace for m in bank])
    now = motion.trace
    if past.shape[1:] != (PHASES, WIDTH) or now.shape != (PHASES, WIDTH):
        raise ValueError("教师动作库的特征维度不符。")
    length = motion.info["end_ns"] - motion.info["start_ns"]
    lengths = np.array([m.info["end_ns"]-m.info["start_ns"] for m in bank])
    duration = np.abs(np.log(lengths/length))
    # Marginalize over a one-bin disagreement of the activity maxima.
    def compare(offset):
        a, b = (slice(1, None), slice(None, -1)) if offset > 0 else (
            (slice(None, -1), slice(1, None)) if offset < 0 else (slice(None), slice(None)))
        d = now[a] - past[:, b]
        pos = np.linalg.norm(d[:, :, :2], axis=2)
        rot = np.linalg.norm(d[:, :, 2:4], axis=2)
        scale = np.abs(d[:, :, 4])
        blade = .53*pos + .30*rot + .17*scale
        pose = np.linalg.norm(d[:, :, POSE], axis=2)
        # Keep absolute separation a soft cue. Body-relative coordinates
        # and undirected blade lines allow the camera azimuth to vary.
        state = (.24*np.abs(d[:, :, 5]) + .36*np.abs(d[:, :, 6]) +
                 .06*np.linalg.norm(d[:, :, 7:10], axis=2))
        score = (.66*np.minimum(1.65, np.nan_to_num(blade, nan=1.0))
                 + .18*np.nan_to_num(pose, nan=1.0)
                 + .16*np.minimum(1.5, np.nan_to_num(state, nan=.65)))
        common = np.sum(np.isfinite(blade), axis=1)
        penalty = _direction(now[a], past[:, b])
        return np.where(common >= 6, score.mean(axis=1) + .022*abs(offset) + penalty, np.inf)
    best = np.minimum.reduce([compare(i) for i in (-1, 0, 1)])
    return best + .085*duration
