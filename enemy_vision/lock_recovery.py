"""Conservative recovery of a missing lock dot. U toggles, so false losses matter."""
from math import hypot

from .guard_control import MS
from .guard_marker import marker


LOST_MS = 400
ACQUIRE_MS = 900
RETRY_MS = 1400
ATTEMPTS = 2
STABLE_FRAMES = 3
CHECK_MS = 60


class LockRecovery:
    """Observe only the current segment. Never treat a key receipt as a restored lock."""

    def __init__(self):
        self.next_try = 0
        self.reset()

    def reset(self):
        self.confirmed = False
        self.streak = self.attempts = 0
        self.previous = self.missing = self.probe = None

    def observe(self, now, lock, duplicate):
        if lock:
            self.missing = self.probe = None
            if not duplicate:
                close = self.previous and hypot(lock[0]-self.previous[0], lock[1]-self.previous[1]) <= 48
                self.streak = self.streak + 1 if close else 1
                self.previous = lock
                if self.streak >= STABLE_FRAMES:
                    self.confirmed = True
                    self.attempts = 0
        else:
            self.streak, self.previous = 0, None
            if self.missing is None and not duplicate:
                self.missing = now

    def request(self, now, image, *, duplicate, view, sample_ns, axis, height, closing, score, threat, sweep):
        if (self.missing is None or image is None or duplicate or now < self.next_try
                or self.attempts >= ATTEMPTS or not view or sample_ns is None or sample_ns > now
                or not axis or height is None or abs(height) > .85 or closing is None
                or closing >= 3.5 or score is None or score >= .10 or sweep
                or threat is None or threat >= .45):
            return None
        # A refill can start a new segment without a dot. Give that camera and
        # very close occlusions more time, without carrying an old target over.
        delay = LOST_MS if self.confirmed and view.distance >= 1.5 else ACQUIRE_MS
        if now-self.missing < delay*MS or (self.probe and now-self.probe[0] < CHECK_MS*MS):
            return None
        if marker(image() if callable(image) else image, wide=True)[0] > 90:
            self.missing = now
            self.probe = None
            return None
        # Two distinct images and coordinate samples must agree. Never toggle
        # on a lone clear frame or on a check from before an interruption.
        if not self.probe or now-self.probe[0] > 180*MS or sample_ns <= self.probe[1]:
            self.probe = now, sample_ns
            return None
        self.probe = None
        self.attempts += 1
        self.next_try = now+RETRY_MS*MS
        return dict(attempt=self.attempts, missing_ms=round((now-self.missing)/MS, 1),
                    previously_locked=self.confirmed)
