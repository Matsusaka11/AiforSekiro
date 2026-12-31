"""Unlabelled, retrospective swing cycles in camera time.

A blade crossing is a geometric hypothesis. No health, inputs or outcomes here.
Only a completed approach/pass/recovery may become an ordinary template.
"""
from dataclasses import dataclass
import numpy as np

from .guard_control import MS
from .motion_features import BLADE, POSE
from .weapon_track import BODY, WIDTH, HEIGHT

VERSION = "swing-cycle-2"


@dataclass(frozen=True)
class Cycle:
    start: int
    peak: int
    passage: int
    end: int
    route: str
    complete: bool


def bridge_for_energy(raw, times):
    """Bridge a brief blade dropout for finding valleys only. Never fill a template."""
    x = raw.copy()
    visible = np.flatnonzero(np.isfinite(raw[:, BLADE]).all(axis=1))
    for k in np.flatnonzero((np.diff(visible) >= 2) & (np.diff(visible) <= 3)):
        i, j = visible[k:k+2]
        span = times[j] - times[i]
        if not 0 < span <= 140*MS or not np.isfinite(raw[i:j+1, POSE.start]).all():
            continue
        a, b = raw[i, BLADE], raw[j, BLADE]
        if (np.linalg.norm(b[:2]-a[:2]) > 1 or min(a[4],b[4]) <= 0 or
                max(a[4],b[4]) > 2*min(a[4],b[4]) or a[2:4] @ b[2:4] < 0):
            continue
        delta = (times[i+1:j]-times[i])/span
        segment = a + delta[:, None]*(b-a)
        segment[:,2:4] /= np.maximum(np.linalg.norm(segment[:,2:4], axis=1, keepdims=True), 1e-6)
        x[i+1:j,BLADE] = segment
    return x


def clearance(x, reticle_y):
    """Distance from the visible blade segment to the nominal player ellipse.

    In old archives only reticle height was retained. Use the same centered
    horizontal approximation for new captures. This is never a confirmed hit.
    """
    out = np.full(len(x), np.nan)
    if reticle_y is None:
        return out
    known = np.isfinite(x[:, :6]).all(axis=1) & np.isfinite(reticle_y)
    z = x[known]
    side = np.clip(1400. / (3.8 + np.expm1(z[:,5])),80.,320.) / 2
    dx = (z[:,0]*side + (.5-BODY.x)*WIDTH)/(BODY.rx*WIDTH)
    dy = (z[:,1]*side + reticle_y[known] - BODY.y*HEIGHT)/(BODY.ry*HEIGHT)
    angle = .5*np.arctan2(z[:,3],z[:,2])
    half = z[:,4]*side*.5
    ux = half*np.cos(angle)/(BODY.rx*WIDTH)
    uy = half*np.sin(angle)/(BODY.ry*HEIGHT)
    t = np.clip(-(dx*ux + dy*uy)/np.maximum(1.e-9, ux*ux + uy*uy), -1, 1)
    out[known] = np.hypot(dx + t*ux, dy + t*uy) - 1
    return out


def _peaks(e):
    possible = [i for i in range(2,len(e)-2)
                if e[i] >= .64 and e[i-1] < e[i] >= e[i+1]
                and e[i]-max(min(e[max(0,i-10):i]), min(e[i+1:i+11])) >= .20]
    keep = []
    for i in sorted(possible, key=lambda j:-e[j]):
        if all(abs(i-j) >= 4 for j in keep):
            keep.append(i)
    return sorted(keep)


def _valley(energy, lo, hi, *, left):
    region = energy[lo:hi+1]
    quiet = np.flatnonzero(region <= region.min()+.015)
    return lo+int(quiet[-1 if left else 0])


def _minimum(gap):
    keep = gap[np.isfinite(gap)]
    return float(keep.min()) if len(keep) else np.inf


def _separate(e, gap, a, b):
    """A pause on the body is not a rearm. Two distinct passes can be fast."""
    valley = _valley(e,a+1,b-1,left=False)
    middle = (a+b)//2
    left = np.arange(max(0,a-2),middle)
    right = np.arange(middle+1,min(len(gap),b+3))
    x, y = _minimum(gap[left]), _minimum(gap[right])
    if max(x,y) <= .35 and b-a >= 5:
        first = int(left[np.nanargmin(gap[left])])
        second = int(right[np.nanargmin(gap[right])])
        # The blade must retreat *between* two passages. A distant sample
        # before the first approach or after the return proves nothing.
        indices = np.arange(max(a+1,first+2),min(b,second-1))
        away = indices[gap[indices] > max(.2,max(x,y)+.45)]
        if len(away):
            return int(away[np.argmax(gap[away])])
    held = _minimum(gap[max(a,valley-1):min(b,valley+2)])
    quiet = e[valley] < .55*min(e[a],e[b]) and e[valley] < .54
    if held <= .12 and b-a <= 12:
        return None
    # A fast combination need not come to an absolute standstill. A sustained
    # second acceleration after at least 320 ms can start the next swing even
    # if the intervening trough stays above the quiet-motion threshold.
    renewed = b-a >= 8 and e[valley] < .64*min(e[a],e[b])
    if (b-a >= 6 and quiet) or renewed or b-a >= 14:
        return valley
    return None


def cycles(e, gap, seen):
    """Locate one passage with motion on both sides, including a deceleration.

    All indices are on the same 40 ms grid. A missing last recovery or a
    glimpse of a single blade is retained only as an incomplete proposal.
    """
    peaks = _peaks(e)
    if not peaks:
        return
    blocks = [[peaks[0]]]
    splits = [0]
    for a,b in zip(peaks,peaks[1:]):
        split = _separate(e,gap,a,b)
        if split is None and b-blocks[-1][0] < 19:
            blocks[-1].append(b)
        else:
            splits.append(split if split is not None else _valley(e,a+1,b-1,left=False))
            blocks.append([b])
    splits.append(len(e)-1)
    for k,block in enumerate(blocks):
        first,last = block[0],block[-1]
        left = _valley(e,max(splits[k],first-14),max(splits[k],first-2),left=True)
        right = _valley(e,min(splits[k+1],last+2),min(splits[k+1],last+14),left=False)
        # Include the transition into/out of the trough, while never taking
        # samples assigned to a different swing or extending a long pause.
        left = max(splits[k], left-1)
        right = min(splits[k+1], right+1)
        if right-left < 6:
            continue
        peak = max(block,key=lambda j:e[j])
        candidates = np.arange(left+3,right-2)
        # Prefer a local minimum near the moving weapon. Missing samples cannot
        # create a new crossing, even if they were bridged for the energy curve.
        valid = candidates[seen[candidates] & np.isfinite(gap[candidates])]
        passage = int(np.clip(peak,left+3,right-3))
        route = "unresolved"
        if len(valid):
            cost = gap[valid] + .025*np.abs(valid-peak)
            best = valid[cost.argmin()]
            if gap[best] <= .25:
                passage,route = int(best),"projected_pass"
            elif len(valid) >= .55*len(candidates):
                passage,route = int(best),"outside_projection"
        if route=="unresolved" and len(block)>1:
            passage = int(np.clip((first+last)//2,left+3,right-3))
        # A flat valley between a forward swing and its return is part of the
        # same cycle. A new split requires a separate pass or a fresh windup.
        approach = seen[left:passage].sum() >= 2 and max(e[left:passage]) >= .38
        recover = seen[passage+1:right].sum() >= 2 and max(e[passage+1:right]) >= .32
        settled = (min(e[right-1:right+1]) <= max(.48,.70*e[peak]) or
                   k+1 < len(blocks) and right==splits[k+1])
        complete = bool(approach and recover and settled and
                        (min(e[left:left+2]) <= max(.48,.70*e[peak]) or k and left==splits[k]))
        yield Cycle(left,peak,passage,right,route,complete)
