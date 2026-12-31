"""A conditional first-event forecast for the next six 100 ms bins. No input backend."""
import numpy as np

from .guard_sequence import COOLDOWN_NS, GAP_NS, MS
from .weapon_guard import RELEASE_NS

BINS = 6
BIN_NS = 100 * MS
HORIZON = BINS * BIN_NS
OUTPUTS = 2 * BINS + 1
EDGES = np.arange(BINS, dtype=np.int64) * BIN_NS
# The deployed scalar guard originated in the same joint student as this time head.
SOURCE = "92de4e00cbca77d02ea876834c89adc4ee2836c5f396d07236ec81cd49544e22"
CALIBRATION = "76a54c232db070ee33239b53eb1e9d17c6a0ed08bb3f1f1c1a9f93886eebe3b2"
TEMPERATURE = 1.25


def conditional(logits, temperature):
    """Per-bin probabilities of continuation, HP drop, posture only, given no earlier event."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def distribution(logits, temperature):
    """Disjoint mass: 6 first HP bins, 6 first posture bins, and no event by 600 ms."""
    p = conditional(logits, temperature)
    alive = np.cumprod(p[..., 0], axis=-1)
    prior = np.concatenate((np.ones_like(alive[..., :1]), alive[..., :-1]), axis=-1)
    return np.concatenate((prior*p[..., 1], prior*p[..., 2], alive[..., -1:]), axis=-1).astype(np.float32)


def risk(prob, age_ns):
    """Overlap of each bin with a hold starting now. Uniform time inside a 100 ms bin."""
    age = np.asarray(age_ns, dtype=np.int64)[..., None]
    span = np.minimum(age + RELEASE_NS, EDGES + BIN_NS) - np.maximum(age, EDGES)
    mass = prob[..., :BINS].astype(np.float64) + prob[..., BINS:2*BINS]
    return np.minimum(1., np.sum(mass * np.maximum(0, span), axis=-1) / BIN_NS)


class Alert:
    """One warning upon entering a high-risk window. No two-frame confirmation."""
    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.previous = self.last = None
        self.fired = False

    def step(self, now, linked, score):
        high = score is not None and score >= self.cutoff
        if not high or not linked or self.previous is None or now-self.previous > GAP_NS:
            self.fired = False
        self.previous = now
        if high and not self.fired and (self.last is None or now-self.last >= COOLDOWN_NS):
            self.last, self.fired = now, True
            return True
        return False
