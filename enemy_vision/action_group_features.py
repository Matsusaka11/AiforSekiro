"""One pixel descriptor for both ordinary students and their grouping teacher.

Each template covers one completed swing in [start,end). A repeatable
movement peak aligns observations. The estimated passage is not a hit label.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .motion_discovery import STEP, _nearest, _smooth
from .motion_features import POSE, WIDTH, describe
from .position_pairs import past_sample
from .recording import connected
from .weapon_track import GAP_NS

# Enemy's own velocity (approach, lateral, speed), reticle Y, colored area,
# and the distribution of *all* purple pixels. A drawn bow can have several
# components and a very different shape from a single straight blade.
EXTRA = 3 + 1 + 1 + 49
RADIUS = 13
DIM = 78
SHAPE = (2*RADIUS+1, DIM)
# 13 unscaled kinematics and masks, 3 enemy speeds, reticle, 16 HOG bins,
# purple area + 49 spatial bins, and validity of speed, HOG and color.
CHANNELS = 13 + 3 + 1 + 16 + 50 + 3


@dataclass
class Fragment:
    info: dict
    window: np.ndarray | None


def observe(out, stamp, image, row, recent):
    """Use the same image and the already confirmed sample chosen by Geometry."""
    world, visual = row["world"], row["visual"]
    if world and world["velocity"] is not None:
        _, sample = past_sample(stamp, recent, None)
        if (sample and sample["sample_ns"] == world["sample_ns"]
                and sample.get("enemy_velocity") is not None):
            dx, _, dz = np.subtract(sample["wolf_xyz"], sample["enemy_xyz"])
            u, _, w = sample["enemy_velocity"]
            dist = max(.1, np.hypot(dx, dz))
            out[:3] = (u*dx + w*dz)/dist, (u*dz - w*dx)/dist, np.hypot(u, w)
    if not visual or visual["lock"] is None:
        return
    cx, cy = visual["lock"]
    out[3] = cy
    side = min(320., max(80., 1400. / (3.8 + (world["distance"] if world else 2.))))
    small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (135, 80, 48), (166, 255, 255))
    mask[:9] = mask[160:] = 0
    mask[:, :18] = mask[:, -18:] = 0
    ys, xs = np.nonzero(mask)
    out[4:] = 0.
    if len(ys) >= 4:
        xy = (np.stack((xs, ys), axis=1)*3. + 1.5 - (cx, cy))*(2/side)
        out[4] = min(2., len(ys)*550/(side*side))
        x, y = np.floor(xy*2. + 3.5).astype(int).clip(0, 6).T
        out[5:] = np.sqrt(np.bincount(x+7*y, minlength=49)/len(ys))


def _encode(x, extra):
    blade = np.clip(x[:, :5], [-1.3, -1.2, -1., -1., .16], [1.3, 1.2, 1., 1., 1.85])
    blade[:, 4] -= .85
    blade *= np.array([.68, .68, .40, .40, .42])*.63
    velocity = np.arcsinh(extra[:, :3]/[1.9, 1.7, 1.9])*[1., .6, .45]*.45
    separation = np.clip(x[:, 5:6]-1.15, -.8, .85)*.08
    visibility = np.column_stack((np.isfinite(x[:, 0])*.48, np.isfinite(extra[:, 0])*.25))
    reticle = np.clip((extra[:, 3:4]-225)/60, -1.5, 1.5)*.40
    # Pool the local HOG (4 x 4 x 8) to 2 x 2 x 4 to save template space.
    body = x[:, POSE].reshape(len(x), 2, 2, 2, 2, 4, 2).mean(axis=(2, 4, 6)).reshape(len(x), 16)
    body /= np.maximum(np.linalg.norm(body, axis=1, keepdims=True), .01)
    color = extra[:, 4:].copy()
    color[:, 0] *= .5
    signal = np.hstack((blade, velocity, separation, visibility, reticle, body*.35, color*.31))
    return np.nan_to_num(signal, nan=0.).astype(np.float32)


def student_rows(vectors, extra):
    """Encode BEFORE any retrospective smoothing. Zero is not a visibility flag.

    Keep the raw blade/distance (the teacher clips these for matching) plus
    every additional channel used by _encode. No stats across time or rows.
    """
    n = len(vectors)
    if vectors.shape != (n, WIDTH) or extra.shape != (n, EXTRA):
        raise ValueError("普通动作需要同一帧的武器、轮廓、几何和紫色区域。")
    encoded = _encode(vectors, extra)
    valid = np.isfinite(vectors[:, :10])
    result = np.empty((n, CHANNELS), dtype=np.float32)
    result[:, :10] = np.where(valid, vectors[:, :10], 0.)
    result[:, 10:13] = valid[:, [0, 5, 7]]
    result[:, 13:16] = encoded[:, 5:8]
    result[:, 16:-3] = encoded[:, 11:]
    result[:, -3] = np.isfinite(extra[:, 0])
    result[:, -2] = np.isfinite(vectors[:, POSE.start])
    result[:, -1] = np.isfinite(extra[:, 4])
    return result


def current_row(stamp, image, row, recent):
    """One unsmoothed observation shared by the two real-time classifiers."""
    if image is None or not row or not row.get("visual") or row["visual"]["lock"] is None:
        return None
    x = describe(image, row)
    extra = np.full(EXTRA, np.nan, np.float32)
    observe(extra, stamp, image, row, recent)
    return student_rows(x[None], extra[None])[0]


def _cycle_grid(times, starts, peaks, stops):
    """Preserve the fast part at camera cadence and fit both tails in 27 slots.

    Keep the central +/-240 ms on a 40 ms grid. Stretch only the outer seven
    steps on a long side. A short side holds its own endpoint. Do not borrow
    an observation from the adjacent action, even at the exclusive stop.
    """
    last = times[np.searchsorted(times, stops)-1]
    # A missing tail must stay missing. Preserve the expected endpoint when
    # the final picture is separated from it by a camera discontinuity. The
    # timestamp and track checks below will mask the unsupported samples.
    last = np.where(stops-last>GAP_NS,stops-1,last)
    offsets = np.arange(-RADIUS,RADIUS+1)
    span = np.where(offsets<0,(peaks-starts)[:,None],(last-peaks)[:,None])
    distance = np.abs(offsets)
    base = np.minimum(STEP*distance,span)
    tail = np.maximum(0,span-STEP*RADIUS)*np.maximum(0,distance-6)//(RADIUS-6)
    return peaks[:,None]+np.sign(offsets)*(base+tail)


def fragments(frames, vectors, valid, extra, proposals):
    """Use only the uninterrupted track containing the peak, even while smoothing."""
    if (vectors.shape != (len(frames), WIDTH) or extra.shape != (len(frames), EXTRA)
            or len(valid) != len(frames)):
        raise ValueError("动作分组的画面、坐标和特征数量不一致。")
    if not proposals:
        return []
    if len(frames) < 2:
        raise ValueError("动作分组缺少连续画面。")
    t = np.array([f["source_ns"] for f in frames], dtype=np.int64)
    breaks = np.array([not connected(a, b) for a, b in zip(frames, frames[1:])])
    breaks |= (np.diff(t) > GAP_NS) | ~valid[:-1] | ~valid[1:]
    blocks = np.cumsum(np.r_[True, breaks])
    centers = np.array([p.info["peak_ns"] for p in proposals], dtype=np.int64)
    # Keep alignment separate from the camera projection used for contact.
    starts = np.array([p.info["start_ns"] for p in proposals], np.int64)
    stops = np.array([p.info["end_ns"] for p in proposals], np.int64)
    pivots = np.array([p.info["swing"]["passage_ns"] for p in proposals], np.int64)
    if np.any((starts>=pivots)|(pivots>=stops)):
        raise ValueError("挥刀通过时刻必须处于动作边界内。")
    grid = _cycle_grid(t, starts, centers, stops)
    ids = _nearest(t, grid)
    peaks = _nearest(t, centers)
    missing = (blocks[ids] != blocks[peaks, None]) | (np.abs(t[ids]-grid) > 26_000_000)
    missing |= (t[ids]<starts[:,None]) | (t[ids]>=stops[:,None])
    signals = np.hstack((vectors, extra))[ids]
    signals[missing] = np.nan
    out = []
    for p, k, raw, mask in zip(proposals, peaks, signals, missing, strict=True):
        info = {field:p.info[field] for field in (
            "run_id", "segment", "episode", "target_id", "start", "peak", "end",
            "start_ns", "peak_ns", "end_ns")}
        if (not valid[k] or frames[k]["frame"] != info["peak"] or t[k] != info["peak_ns"]
                or any(frames[k][field] != info[field]
                       for field in ("run_id", "segment", "episode", "target_id"))):
            raise ValueError("分组中心与原始画面不符。")
        info["block"] = int(blocks[k])
        info["swing"] = dict(p.info["swing"])
        values = _smooth(raw)
        core = values[RADIUS-8:RADIUS+9]
        window = None
        if (info["swing"]["complete"] and np.isfinite(core[:,0]).sum()>=7
                and np.isfinite(core[:,POSE.start]).sum()>=11):
            window = _encode(values[:, :WIDTH], values[:, WIDTH:])
            window[mask] = 0.
        out.append(Fragment(info, window))
    return out
