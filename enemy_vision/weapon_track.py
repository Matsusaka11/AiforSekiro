"""Streaming weapon-axis measurements from the marked 16:9 view.

All screen coordinates use a 960 x 540 reference plane. The endpoints have
persistent order within a track, but neither is assumed to be the tip.
"""
from collections import deque
from dataclasses import dataclass, replace
from math import atan2, cos, exp, hypot, log, pi, sin, sqrt

import cv2
import numpy as np

from .guard_marker import marker
from .game_window import NS


@dataclass(frozen=True)
class ScreenBody:
    """Fallback projection, in fractions of the client area. Not an engine hitbox."""
    x: float = .49
    y: float = .655
    rx: float = .064
    ry: float = .115

    def __post_init__(self):
        if not all(0 < value < 1 for value in (self.x, self.y, self.rx, self.ry)):
            raise ValueError("Expected normalized body center and radii in (0, 1)")


WIDTH, HEIGHT = 960, 540
SCALE = WIDTH / 512
GAP_NS = NS // 20
FIT_NS = 80_000_000
# More than a few frames of straight-line projection is unreliable during a turn.
HORIZON = .200
BODY = ScreenBody()


def clip(x, low, high):
    return max(low, min(high, x))


def wrap_axis(radians):
    """A line has period pi, including when PCA returns its opposite direction."""
    return (radians + .5*pi) % pi - .5*pi


@dataclass(frozen=True)
class Blade:
    x: float
    y: float
    angle: float
    length: float
    quality: float
    pixels: int

    @property
    def ends(self):
        dx, dy = .5*self.length*cos(self.angle), .5*self.length*sin(self.angle)
        return (self.x-dx, self.y-dy), (self.x+dx, self.y+dy)


def _fit(xs, ys):
    # Fit the axis to the actual colored points. Dilation is only for grouping.
    xy = np.column_stack((xs, ys)).astype(np.float32)
    center, axes, values = cv2.PCACompute2(xy, mean=None)
    major, minor = map(float, values[:, 0])
    if major < 2:
        return None
    projection = (xy - center) @ axes[0]
    n = len(xy)
    trim = n // 50
    projection.partition((trim, n-1-trim))
    lo, hi = float(projection[trim]), float(projection[n-1-trim])
    length = SCALE * (hi-lo)
    if not 9 <= length <= 550:
        return None
    x, y = (center[0] + (.5*(lo+hi))*axes[0] + .5)*SCALE
    straight = clip(1 - sqrt(max(0., minor)/major), 0., 1.)
    quality = straight * min(1., length / 38.) * min(1., n/24)
    return Blade(float(x), float(y), atan2(axes[0, 1], axes[0, 0]), length, quality, n)


def candidates(bgr):
    """Keep several possible weapons, including separated pieces of the same line."""
    scaled = cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(scaled, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (135, 80, 48), (166, 255, 255))
    mask[:12] = mask[256:] = 0
    mask[:, :28] = mask[:, -28:] = 0
    contours = cv2.findContours(cv2.dilate(mask, None, iterations=2),
                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    parts = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) < 8 or w > 302 or h > 214:
            continue
        # Exclude disjoint objects inside a nearby component's bounding box.
        roi = mask[y:y+h, x:x+w]
        if len(contours) > 1:
            keep = cv2.drawContours(np.zeros_like(roi), [c], 0, 255, -1, offset=(-x, -y))
            roi = cv2.bitwise_and(roi, keep)
        ys, xs = np.nonzero(roi)
        if not 8 <= len(xs) <= 7000:
            continue
        xs, ys = xs+x, ys+y
        blade = _fit(xs, ys)
        if blade and blade.quality > .04:
            parts.append((blade, xs, ys))
    found = [a[0] for a in parts]
    for i, (a, xs, ys) in enumerate(parts):
        for b, xx, yy in parts[i+1:]:
            if abs(wrap_axis(a.angle - b.angle)) > .31:
                continue
            dx, dy = b.x-a.x, b.y-a.y
            if (abs(dx*sin(a.angle)-dy*cos(a.angle)) <= 8 and
                    hypot(dx, dy) <= .5*(a.length+b.length)+46):
                joined = _fit(np.r_[xs, xx], np.r_[ys, yy])
                if joined and joined.quality >= .5:
                    found.append(joined)
    return found


@dataclass(frozen=True)
class Motion:
    vx: float
    vy: float
    spin: float
    growth: float
    fit_error: float
    inward: float
    angular_accel: float | None = None


def _gap(x, y, ux, uy, body=BODY):
    """Shortest distance of a segment to the ellipse in normalized units."""
    x, y = (x-body.x*WIDTH)/(body.rx*WIDTH), (y-body.y*HEIGHT)/(body.ry*HEIGHT)
    ux, uy = ux/(body.rx*WIDTH), uy/(body.ry*HEIGHT)
    q = clip(-(x*ux+y*uy) / max(1e-9, ux*ux+uy*uy), -1., 1.)
    return hypot(x+q*ux, y+q*uy)-1.


def gap(blade):
    half = blade.length * .5
    return _gap(blade.x, blade.y, half*cos(blade.angle), half*sin(blade.angle))


def _rates(points):
    """Linear fit in seconds over the last 3–5 observations with real spacing."""
    now = points[-1][0]
    dt = [(t-now)/NS for t, _, _ in points]
    mean = sum(dt)/len(dt)
    denom = sum((t-mean)**2 for t in dt)
    if len(dt) < 3 or denom < .0001:
        return None
    weight = [(t-mean)/denom for t in dt]

    def slope(get):
        return sum(w*get(b) for w, (_, b, _) in zip(weight, points))

    vx, vy = slope(lambda b: b.x), slope(lambda b: b.y)
    spin, growth = slope(lambda b: b.angle), slope(lambda b: log(b.length))
    inward = -sum(w*d for w, (_, _, d) in zip(weight, points))
    current = points[-1][1]
    error = sum(hypot(b.x-current.x-vx*t, b.y-current.y-vy*t)
                for t, (_, b, _) in zip(dt, points))/len(dt)
    # Fit a quadratic term orthogonal to the intercept and slope. The angle is
    # already unwrapped by association. Do not extrapolate noisy acceleration.
    accel = None
    if len(dt) >= 4 and -dt[0] >= .04:
        centered = [t-mean for t in dt]
        slope2 = sum(u**3 for u in centered)/denom
        q = [u*u-denom/len(dt)-slope2*u for u in centered]
        scale = sum(t*t for t in q)
        if scale > 1.e-10:
            accel = 2*sum(u*(b.angle-current.angle) for u, (_, b, _) in zip(q, points))/scale
    return Motion(vx, vy, spin, growth, error, inward, accel)


def sweep(blade, motion):
    """Earliest projected segment/ellipse contact, in seconds.

    Rotate around the point on the axis with minimum fitted transverse speed.
    This follows a slow wrist during a swing, yet still supports translation.
    """
    if gap(blade) <= 0:
        return None, "overlap"
    vx, vy, spin = motion.vx, motion.vy, motion.spin
    half = blade.length*.5
    if abs(spin) > 38 or hypot(vx, vy) > 4500 or motion.fit_error > 42:
        return None, "discontinuous"
    ux, uy = cos(blade.angle), sin(blade.angle)
    pivot = clip((vx*uy-vy*ux)/spin, -half, half) if abs(spin) > 1.5 else 0.
    px, py = blade.x+pivot*ux, blade.y+pivot*uy
    pvx, pvy = vx-spin*pivot*uy, vy+spin*pivot*ux
    # Limited expansion is useful with a weapon approaching the camera.
    growth = clip(motion.growth, -2., 4.)
    # Half-frame steps, shortened for very fast sweeps to avoid jumping over the body.
    n = max(24, min(96, int((hypot(pvx, pvy) + abs(spin)*blade.length)*HORIZON/30)+1))
    for i in range(1, n+1):
        t = i*HORIZON/n
        if abs(spin*t) > pi*.85:
            break
        angle = blade.angle + spin*t
        ax, ay = cos(angle), sin(angle)
        dx, dy = px+pvx*t-pivot*ax, py+pvy*t-pivot*ay
        size = half*clip(1.+growth*t, .70, 1.45)
        if _gap(dx, dy, size*ax, size*ay) <= 0:
            return t, "sweep"
    return None, "outside"

class WeaponTracker:
    """Causal observation of one weapon. No future, outcome or game input."""

    def __init__(self, *, follow_lock=True):
        self.follow_lock = follow_lock
        self.serial = 0
        self.reset()

    def reset(self):
        self.points = deque(maxlen=5)
        self.motion = self.last_lock = self.last_ns = self.shape = None
        self.reticle = None

    def _lock(self, bgr):
        # Preserve the fixed detector for ordinary views. A wall can push the
        # reticle out of the crop. Retry around the previous real observation.
        merit, x, y = marker(bgr)
        prior = self.reticle
        self.reticle = None
        center = (float(x*WIDTH), float(y*HEIGHT)) if merit > 0 else None
        if not self.follow_lock:
            return center, "center" if center else "missing"
        if center and (not prior or hypot(center[0]-prior[0], center[1]-prior[1]) <= 84):
            self.reticle = center
            return self.reticle, "center"
        if prior and (.045 < abs(prior[0]/WIDTH-.5) < .225 or prior[1]/HEIGHT > .57):
            merit, x, y = marker(bgr, center_x=prior[0]/WIDTH, center_y=prior[1]/HEIGHT)
            point = (float(x*WIDTH), float(y*HEIGHT))
            outside = abs(x-.5) >= .085 or y >= .65
            if outside and merit >= 65 and hypot(point[0]-prior[0], point[1]-prior[1]) <= 84:
                self.reticle = point
                return point, "follow"
        if center:
            self.reticle = center
            return center, "center"
        return None, "missing"

    def _select(self, blades, now, lock):
        def strength(b):
            merit = b.quality + .42*min(1., b.length/145.) + .15*min(1., b.pixels/160.)
            if lock:
                # A long weapon can be held far from the torso.
                near = min(hypot(x-lock[0], y-lock[1]) for x, y in b.ends)
                merit -= min(1., near/420.)*.6
            return merit

        if self.points:
            t, prev, _ = self.points[-1]
            dt = (now-t)/NS
            dx = dy = da = 0.
            if self.motion:
                dx, dy = self.motion.vx*dt, self.motion.vy*dt
                da = clip(self.motion.spin*dt, -.85, .85)
            if lock and self.last_lock:
                dx += clip((lock[0]-self.last_lock[0]-dx)*.25, -14., 14.)
                dy += clip((lock[1]-self.last_lock[1]-dy)*.25, -14., 14.)
            matched = []
            for b in blades:
                shift = hypot(b.x-prev.x-dx, b.y-prev.y-dy)
                size = abs(log(b.length/prev.length))
                turn = wrap_axis(b.angle-prev.angle-da)
                if (shift > min(205., 38.+dt*3500+.27*prev.length)
                        or size > 1.36 or abs(turn) > min(1.52, .52+dt*35)):
                    continue
                cost = shift/(28+dt*1500) + size + abs(turn)*.85
                matched.append((strength(b)-.65*cost,
                                replace(b, angle=prev.angle+da+turn)))
            if matched:
                return max(matched, key=lambda item: item[0])[1]
        self.points.clear()
        self.serial += 1
        return max(blades, key=strength)

    def observe(self, now, bgr):
        if self.last_ns is not None:
            if now <= self.last_ns:
                raise ValueError("武器跟踪需要严格递增的画面时间")
            if now-self.last_ns > GAP_NS or self.shape != bgr.shape:
                self.reset()
        self.last_ns, self.shape = now, bgr.shape
        if self.points and now-self.points[-1][0] > GAP_NS:
            self.points.clear()
            self.last_lock = self.motion = None
        lock, lock_source = self._lock(bgr)
        blades = candidates(bgr)
        row = dict(lock=lock, lock_source=lock_source, candidates=len(blades), track=None, blade=None,
                   motion=None, gap=None, ttc_ms=None, reliability=0., status="lost")
        if not blades:
            return row
        b = self._select(blades, now, lock)
        self.last_lock = lock
        while self.points and now-self.points[0][0] > FIT_NS:
            self.points.popleft()
        d = gap(b)
        self.points.append((now, b, d))
        self.motion = m = _rates(self.points)
        t, status = sweep(b, m) if m else (None, "warming")
        quality = b.quality*exp(-m.fit_error/24.) if m else 0.
        row.update(track=self.serial, count=len(self.points), gap=d,
                   blade=dict(x=b.x, y=b.y, angle=b.angle, length=b.length,
                              ends=b.ends, quality=b.quality, pixels=b.pixels),
                   motion=vars(m) if m else None,
                   ttc_ms=t*1000 if t is not None else None, status=status,
                   reliability=quality)
        return row
