"""Inputs and inference for the deployed 12-sample, 166-channel guard."""
from collections import deque
import math

import cv2
import numpy as np

from .guard_control import MS
from .recording import identity
from .weapon_track import GAP_NS

# The feature archive uses this identifier for the first 96 channels.
VERSION = "guard-sequence-1"
LAGS_MS = tuple(range(440, -1, -40))
STEP = 40 * MS
COOLDOWN_NS = 200 * MS


def geometry_features(row):
    """32 fixed-scale values. No learned normalization or outcome fields."""
    v = row["visual"] or {}
    b, motion, world = v.get("blade"), v.get("motion"), row["world"]
    lock = v.get("lock")
    distance = world["distance"] if world else 2.
    scale = min(320., max(80., 1400./(3.8+distance)))
    result = [(1. if lock else 0.), (lock[0]-480)/200 if lock else 0.,
              (lock[1]-245)/120 if lock else 0.]
    if b:
        a = 2*b["angle"]
        result.extend([1., (b["x"]-480)/230, (b["y"]-225)/150, math.sin(a), math.cos(a),
                       b["length"]/190, b["quality"], b["pixels"]/650, v["gap"]/120,
                       b["length"]/scale, b["pixels"]/(b["length"]+2)/5])
    else:
        result.extend([0.]*11)
    result.extend([(b["x"]-lock[0])/scale*2, (b["y"]-lock[1])/scale*2] if b and lock else [0.,0.])
    if motion:
        result.extend([1., motion["vx"]/1100, motion["vy"]/1100, motion["spin"]/9,
                       abs(motion["spin"])/9, motion["growth"]/1100, motion["inward"]/900,
                       motion["fit_error"]/22])
    else:
        result.extend([0.]*8)
    result.extend([1., math.log1p(distance)-1., world["height"], world["horizontal"]/3]
                  if world else [0.]*4)
    velocity = world["velocity"] if world else None
    if velocity is not None:
        vx, vy, vz = velocity
        x, _, z = world["relative_xyz"]
        result.extend([1., world["closing"]/5, vy/4, (vx*z-vz*x)/max(.1, world["horizontal"])/5])
    else:
        result.extend([0.]*4)
    return np.asarray(result, dtype=np.float32).clip(-3,3)


def local_view(image, row, *, body=True):
    """Pool marked pixels in a lock-centered crop. Keep HUD bands outside the crop."""
    vis, world = row["visual"], row["world"]
    result = np.zeros((2,16,16), np.float32)
    if not vis or not vis["lock"]:
        return result
    cx, cy = vis["lock"]
    distance = world["distance"] if world else 2.
    side = min(480., max(160., 2350./(3.8+distance)))
    h, w = image.shape[:2]
    s = 96/side
    transform = np.array([[s*960/w,0,48-cx*s],[0,s*540/h,48-cy*s]], np.float32)
    crop = cv2.warpAffine(image, transform, (96,96))
    y = cy + (np.arange(96)-48)/s
    crop[(y < 80) | (y >= 435)] = 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (135,80,48), (166,255,255))
    result[0] = cv2.resize(mask, (16,16), interpolation=cv2.INTER_AREA)/255.
    if body:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8))
        result[1] = cv2.resize(gradient, (16,16), interpolation=cv2.INTER_AREA)/255.
    return result


def features(row, image):
    """The archived mask was rounded to fp16 before pooling. Preserve that order."""
    mask = local_view(image, row, body=False)[0].astype(np.float16).astype(np.float32)
    pooled = mask.reshape(8, 2, 8, 2).mean((1, 3))
    return np.concatenate((geometry_features(row), np.sqrt(pooled.ravel()) * 2))


def body_view(image, x):
    """Use only the same HUD-masked lock crop as guard_sequence, including at replay."""
    if not x[0]:
        return None
    lock = (480. + float(x[1])*200, 245. + float(x[2])*120)
    distance = float(np.expm1(1. + float(x[25]))) if x[24] else 2.
    view = local_view(image, {"visual": {"lock": lock}, "world": {"distance": distance}})
    return view[1].astype(np.float16).astype(np.float32).reshape(8, 2, 8, 2).mean((1, 3)).ravel() * 4


class PastWindow:
    def __init__(self):
        self.buffer = deque()
        self.previous = None

    def push(self, now, linked, sample):
        if self.previous is not None and now <= self.previous:
            raise ValueError("时序学生需要严格递增的画面时间。")
        if (not linked or sample is None or self.previous is None
                or now-self.previous > GAP_NS):
            self.buffer.clear()
        self.previous = now
        if sample is None:
            return None
        self.buffer.append((now,sample))
        while self.buffer[0][0] < now-(LAGS_MS[0]+40)*MS:
            self.buffer.popleft()
        j = len(self.buffer)-1
        out = np.zeros((len(LAGS_MS),len(sample)),np.float32)
        for i in range(len(LAGS_MS)-1,-1,-1):
            target = now - LAGS_MS[i]*MS
            while j >= 0 and self.buffer[j][0] > target:
                j -= 1
            if j >= 0 and target-self.buffer[j][0] <= 40*MS:
                out[i] = self.buffer[j][1]
        return out


class StreamingWindow:
    """Independent streaming path. Timestamps are stored as offsets in a deque, never float32."""
    def __init__(self):
        self.window = PastWindow()
        self.track = None

    def push(self, stamp, linked, x, edge=None):
        key = identity(stamp)
        t = stamp["source_ns"]
        sample = None
        if x is not None:
            sample = np.zeros(166, dtype=np.float32)
            sample[:96] = x
            sample[160] = 1
            if edge is not None and x[0]:
                sample[96:160] = edge
                sample[162] = 1
        packed = self.window.push(t, linked and self.track == key, sample)
        self.track = key
        if packed is None:
            return None
        cursor = len(self.window.buffer) - 1
        for j in reversed(range(len(LAGS_MS))):
            tick = t - LAGS_MS[j]*MS
            while cursor >= 0 and self.window.buffer[cursor][0] > tick:
                cursor -= 1
            if packed[j, 160]:
                packed[j, 161] = (tick - self.window.buffer[cursor][0]) / STEP
        return packed[:, :96], packed[:, 96:]


def temporal_state(layers, x):
    """Batch of 12 samples to the deployed 32-dimensional state, preserving the last stride."""
    for i,(w,b) in enumerate(layers[:4]):
        if i in (1,2):
            stride = i
            if i == 2:
                # Preserve the three older groups. Only the final group
                # moves from (6,7,8) to (7,8,9) of ten hidden positions.
                last = x[:, -3:].reshape(len(x), -1)
            x = np.concatenate((x[:,:-2:stride], x[:,1:-1:stride], x[:,2::stride]),axis=-1)
            if i == 2:
                x[:, -1] = last
        if i == 3:
            x = x.transpose(0,2,1).reshape(len(x),1,-1)
        x = x @ w + b
        x /= 1. + np.exp(np.clip(-x,-80,80))
    return x


def temporal_probability(layers, window):
    """The original frozen scalar head, still the only owner of actual controls."""
    w, b = layers[4]
    x = temporal_state(layers, window[None]) @ w + b
    return float((1./(1.+np.exp(np.clip(-x,-80,80)))).mean())


class Pulse:
    """Two consecutive high scores, then at most one suggestion per 200 ms."""

    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.last = self.suggested = None
        self.above = self.fired = False

    def step(self, now, continuous, score):
        high = score is not None and score >= self.cutoff
        if not high or not continuous or self.last is None or now-self.last > GAP_NS:
            self.above = self.fired = False
        pulse = (high and self.above and not self.fired and
                 (self.suggested is None or now-self.suggested >= COOLDOWN_NS))
        if pulse:
            self.suggested = now
            self.fired = True
        self.last, self.above = now, high
        return pulse
