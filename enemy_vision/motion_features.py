"""Offline teacher observations from the full fight, independent of button logs."""

import math
from pathlib import Path

import cv2
import numpy as np

from .combat_filter import combat_visible
from .recording import image_at
from .weapon_geometry import Geometry
from .recording import online_pairs

# Divide the local pose into 4 x 4 cells, each with eight edge orientations.
# Cell contrast normalization reduces sensitivity to bright skies and dark walls.
_CELL = np.arange(16).reshape(4, 4).repeat(16, axis=0).repeat(16, axis=1).ravel()
POSE_SIZE = 16 * 8
BLADE = slice(0, 5)
WORLD = slice(5, 10)
POSE = slice(10, 10 + POSE_SIZE)
WIDTH = POSE.stop
FEATURE_VERSION = 2


def _pose(small):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    length, angle = cv2.cartToPolar(gx, gy)
    bins = np.rint(angle.ravel() * (8 / np.pi)).astype(int) % 8
    hist = np.bincount(_CELL*8 + bins, weights=length.ravel(), minlength=POSE_SIZE).reshape(16, 8)
    hist /= np.maximum(1., np.linalg.norm(hist, axis=1, keepdims=True))
    return hist.ravel() / max(float(np.linalg.norm(hist)), 1.e-6)


def fill_kinematics(x, row):
    """The first ten channels shared by the motion student and the offline teacher."""
    visual, world = row["visual"], row["world"]
    if not visual:
        return None
    distance = 2.
    if world:
        distance = world["distance"]
        x[5:7] = math.log1p(distance), world["height"]
        if world["velocity"] is not None:
            dx, _, dz = world["relative_xyz"]
            vx, vy, vz = world["velocity"]
            sideways = (vx*dz - vz*dx)/max(.1, world["horizontal"])
            x[7:10] = world["closing"], vy, sideways
    lock = visual["lock"]
    if lock is None:
        return None
    cx, cy = lock
    # Width of a crop around the torso in the tracker's 960 x 540 coordinates.
    # Camera standoff is approximate. No fixed enemy-to-player reach is assumed.
    side = min(320., max(80., 1400. / (3.8 + distance)))
    blade = visual["blade"]
    if blade:
        angle = 2 * blade["angle"]  # An undirected line is periodic over pi.
        x[BLADE] = ((blade["x"]-cx)*2/side, (blade["y"]-cy)*2/side,
                    math.cos(angle), math.sin(angle), blade["length"]*2/side)
    return cx, cy, side


def describe(image, row):
    """Express blade pose in the lock-on frame, velocities in the line-of-sight frame."""
    x = np.full(WIDTH, np.nan, dtype=np.float32)
    crop_frame = fill_kinematics(x, row)
    if crop_frame is None:
        return x
    cx, cy, side = crop_frame
    h, w = image.shape[:2]
    # Normalize scale around the opponent. Don't use the HUD to match poses.
    left, right = (round((cx+s*side)*w/960) for s in (-.5, .5))
    top, bottom = (round((cy+s*side)*h/540) for s in (-.38, .62))
    crop = image[max(top, round(h*.14)):min(bottom, round(h*.82)), max(0, left):min(w, right)]
    if min(crop.shape[:2]) >= 32:
        small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
        x[POSE] = _pose(small)
    return x


def extract(run, frames, states, *, action_features=None, choice_replay=None):
    """Rebuild from pixels or retained features, with only confirmed coordinates."""
    if (Path(run)/"teacher/recording-retention.json").is_file():
        if choice_replay is not None:
            raise ValueError("这场已精简。逐帧复核需要完整录像。")
        from .recording_features import motion
        return motion(Path(run),frames,action_features)
    geometry = Geometry()
    vectors = np.full((len(frames), WIDTH), np.nan, dtype=np.float32)
    valid = np.zeros(len(frames), dtype=bool)
    for i, (stamp, recent) in enumerate(online_pairs(frames, states)):
        if i and i%5000==0:
            print(f"提取动作特征，已处理 {i:,} / {len(frames):,} 帧。",flush=True)
        image = image_at(run, stamp)
        if choice_replay is not None:
            choice_replay.observe(stamp, image, recent)
        if stamp["duplicate_image"] or not combat_visible(image):
            geometry = Geometry()
            continue
        row = geometry.observe(stamp, image, recent)
        sample = row["world"]
        if sample and sample["sample_ns"] > min(stamp["capture_start_ns"], stamp["source_ns"]):
            raise ValueError("教师动作提取收到了后续的坐标。")
        if row["visual"] is not None:
            valid[i] = True
            vectors[i] = describe(image, row)
            if action_features is not None:
                from .action_group_features import observe
                observe(action_features[i], stamp, image, row, recent)
    return vectors, valid
