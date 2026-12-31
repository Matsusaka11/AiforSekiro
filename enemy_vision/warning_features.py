"""Detect warning signals from normalized local brightness and stroke frequencies."""
import json
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).with_name("peril-signal.json")
MODEL_SHA = "36086a9968cde170772638ab9e2a7bf2aa5ed0ef8ef2d70127dc4892907aa8ee"


def _red(roi):
    b, g, r = cv2.split(roi)
    return cv2.subtract(cv2.subtract(r, cv2.max(b, g)), cv2.absdiff(g, b)), r


def _strokes(patch):
    return cv2.subtract(patch, cv2.GaussianBlur(patch, (7, 7), 1.7), dtype=cv2.CV_32F)


def candidate(image):
    red, r = _red(cv2.resize(image[82:398, 296:664], (184, 158)))
    mask = cv2.threshold(red, 68, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(mask) < 55:
        return None
    _, peak, _, (x, y) = cv2.minMaxLoc(cv2.boxFilter(mask, -1, (25, 25)))
    if peak < 16:
        return None
    roi = np.s_[max(0, y-32):y+32, max(0, x-32):x+32]
    return cv2.addWeighted(red[roi], .35, r[roi], .65, 0), red[roi]


WINDOW = 28
BINS = 21
VERSION = "peril-frequency-1"


def basis():
    """Low and middle spatial frequencies, shared by training and inference."""
    return cv2.dct(np.eye(WINDOW, dtype=np.float32), flags=cv2.DCT_ROWS).T[:BINS].copy()


def _responses(pixels, filters):
    """Score every valid window without constructing a feature tensor for each pixel."""
    x = pixels.astype(np.float32, copy=False)
    anchor = WINDOW // 2
    valid = np.s_[anchor:x.shape[0]-WINDOW+anchor+1, anchor:x.shape[1]-WINDOW+anchor+1]
    mean = cv2.boxFilter(x, -1, (WINDOW, WINDOW))[valid]
    variance = cv2.sqrBoxFilter(x, cv2.CV_32F, (WINDOW, WINDOW))[valid] - mean * mean
    dev = np.sqrt(np.maximum(variance, .16))
    return np.stack([(cv2.filter2D(x, -1, w)[valid] - mean*w.sum()) / dev for w in filters])


class NumericSignal:
    """Four learned regressors. No runtime access to example images or a training run."""
    def __init__(self):
        from .release_memory import checked
        raw = json.loads(checked(MODEL, MODEL_SHA))
        weights = np.asarray(raw.get("weights"), np.float32)
        if (raw.get("version") != VERSION or weights.shape != (2, 2, BINS, BINS)
                or not np.isfinite(weights).all()):
            raise ValueError("危字数值模型结构不正确。")
        # Fold the fixed linear transform into each filter once at startup.
        a = basis()
        self.color, self.stroke = a.T @ weights @ a

    def score(self, pixels, red, *, overlap=False):
        # Constant panels contain no strokes. Do not amplify convolution round-off.
        if pixels.min() == pixels.max():
            return 0.
        color = _responses(pixels, self.color)
        peak = float(color.max())
        if overlap:
            if peak < .80:
                return 0.
            stroke = _responses(_strokes(pixels), self.stroke)
            return float(np.any((color >= .80) & (stroke >= .23)))
        if peak >= .68 and _responses(_strokes(pixels), self.stroke).max() < .23:
            return 0.
        return min(1., max(0., peak))
