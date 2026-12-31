"""Causal follow-ups to a guard or Space receipt. No HP, posture or outcome labels."""
from math import isfinite

import cv2
import numpy as np

from .guard_control import FRAME_LIMIT, MS


def flash(image):
    """Look for a horizontal orange flare with a bright core, outside both HUDs."""
    if image.shape[:2] != (540,960):
        image = cv2.resize(image, (960,540), interpolation=cv2.INTER_AREA)
    small = cv2.resize(image[74:450,32:928], (448,188), interpolation=cv2.INTER_AREA)
    b,g,r = cv2.split(small)
    warm = (cv2.subtract(r,b)>38) & (cv2.subtract(r,g)>12) & (r>105)
    # Require a peak above BOTH sides. A bright sunset below a dark eave
    # produces a horizontal edge but no local peak across the image.
    background = cv2.max(r[:-10],r[10:])
    mask = warm[5:-5] & (cv2.subtract(r[5:-5],background)>12)
    rows = mask.sum(axis=1)
    y = int(np.argmax(rows))+5
    band = np.s_[max(0,y-18):y+19,95:-95]
    core = np.count_nonzero(warm[band] & (r[band]>222) & (g[band]>140))
    half = min(mask[y-5,:224].sum(), mask[y-5,224:].sum())
    return int(rows[y-5]), int(core), int(half), 74+2*y


def strong_flash(flare):
    width,core,half,_ = flare
    return width>=95 and core>=350 and half>=12


class CounterWatch:
    """At most one opportunity per actual receipt. Clear it on any control break."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.context = self.contact = self.confirmed = self.rebound = None
        self.anchor = self.receipt = self.segment = self.previous = None
        self.flares = 0

    def arm(self, context, frame, segment, receipt_ns, source_ns):
        if context not in ("after_deflect","after_mikiri"):
            raise ValueError("未知反击情境。")
        self.clear()
        self.context = context
        self.anchor, self.segment = frame,segment
        self.receipt, self.previous = receipt_ns,source_ns

    def accept(self, plan, guard, keys, *, replay=False):
        """Only a sent down can open a watch. A proposed dodge is not a dodge."""
        frame,segment,now = plan["frame"],plan["segment"],plan["source_ns"]
        if plan["result"] == "blocked":
            self.clear()
        elif guard["request"]=="press" and guard["result"] in ("sent","simulated"):
            self.arm("after_deflect",frame,segment,now if replay else guard["send_end_ns"],now)
        elif plan.get("action")=="step" and plan["result"] in ("sent","simulated"):
            down = next((k for k in keys if k["frame"]==frame and k["down"] and k["key"]=="space"
                         and k["result"]==plan["result"]),None)
            if down is None:
                raise ValueError("识破跟踪缺少空格键按下记录。")
            self.arm("after_mikiri",frame,segment,now if replay else down["end_ns"],now)
        elif plan.get("choice") or plan.get("action"):
            self.clear()

    def observe(self, scene, frame, image, *, cached_flash=None, duplicate=False):
        if self.context is None:
            return None
        now = scene["now"]
        if (scene["segment"] != self.segment or not 0 < now-self.previous < FRAME_LIMIT
                or scene["warn"] < 0):
            self.clear()
            return None
        self.previous = now
        elapsed = (now-self.receipt)/MS
        if elapsed <= 0:
            return None
        signal = dict(context=self.context, anchor=self.anchor, receipt_ns=self.receipt,
                      phase="watch", frame=frame)
        def end(why):
            self.clear()
            return dict(signal,phase=why)

        if self.context == "after_deflect":
            if scene["warn"] >= .72:
                return end("new_warning")
            if self.confirmed is None:
                if elapsed > 365:
                    return end("no_flash")
                if duplicate:
                    self.contact = None
                    self.flares = 0
                elif elapsed >= 55:
                    width,core,half,y = flash(image) if cached_flash is None else cached_flash
                    signal.update(width=width, core=core, weaker_half=half, line_y=y)
                    if strong_flash((width,core,half,y)):
                        if not self.flares:
                            self.contact = now
                        self.flares += 1
                        if self.flares >= 2:
                            self.confirmed = now
                    else:
                        self.flares = 0
                        self.contact = None
            earliest, latest = 0, 420
        else:
            # A thrust closes the gap. In the successful step animation the
            # fighters separate rapidly and then pause at a characteristic gap.
            if scene["warn"] >= .72 and elapsed > 420:
                return end("new_warning")
            v, height = scene["view"],scene["height"]
            if self.confirmed is None:
                if elapsed > 850 or (self.contact and now-self.contact>470*MS):
                    return end("no_recoil")
                if v and height is not None and scene["sample_ns"] is not None:
                    d = v.distance
                    if not isfinite(d) or not abs(height) <= .55:
                        return end("vertical_motion")
                    if self.contact is None:
                        if 0 < elapsed <= 420 and .50 <= d <= 1.20:
                            self.contact = now
                    elif 1.40 <= d <= 2.04:
                        if self.rebound is None and now-self.contact <= 240*MS:
                            self.rebound = now
                        if (self.rebound is not None and now-self.rebound >= 100*MS
                                and now-self.contact >= 180*MS):
                            self.confirmed = now
                    elif self.rebound is not None and (d < 1.28 or d > 2.18):
                        return end("no_recoil")
            # The stamp animation can hide the lock for a moment. Wait for
            # recovery and require a fresh, centered lock at the actual decision.
            earliest, latest = 1410, 1940
        if self.contact is not None:
            signal["contact_ns"] = self.contact
        if self.rebound is not None:
            signal["rebound_ns"] = self.rebound
        if self.confirmed is not None:
            age = (now-self.contact)/MS
            signal["confirmed_ns"] = self.confirmed
            if age > latest:
                return end("expired")
            signal["phase"] = "ready" if age>=earliest else "confirmed"
        return signal
