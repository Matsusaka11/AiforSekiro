"""Continue a close exchange after a real attack. No outcome data is available here."""
from .counter_intent import flash, strong_flash
from .guard_control import FRAME_LIMIT, MS

VERSION = "attack-pressure-1"
# Start from the left-button receipt. Reserve the teacher's existing short
# scoring interval and allow a buffered riposte to actually reach its target.
NEXT_MS = {"near":700, "pressure":700, "after_deflect":780, "after_mikiri":820}
YIELD_MS = 600
VISIBLE_MS = 1500
CONTACT_MIN_MS = 250
CONTACT_MAX_MS = 900


class PressureWatch:
    """At most one follow-up per receipt. A fresh attack can start another."""
    def __init__(self, *, intervals=None):
        self.intervals = NEXT_MS if intervals is None else intervals
        self.clear()

    def clear(self):
        self.anchor = self.receipt = self.segment = self.previous = None
        self.first = self.confirmed = None
        self.prior = None

    def arm(self,frame,segment,source,receipt,context):
        # A queued follow-up may be sent before the previous strike's flare
        # arrives. During the new attack's startup only the older can match.
        prior = None
        if (self.anchor is not None and self.segment==segment and self.confirmed is None
                and self.previous==source and 0<receipt-self.receipt<=CONTACT_MAX_MS*MS):
            prior = (self.anchor,self.receipt)
        self.clear()
        self.prior = prior
        self.anchor,self.segment = frame,segment
        self.previous,self.receipt = source,receipt
        self.ready = receipt + self.intervals[context]*MS

    def source_for_flash(self,now):
        if self.receipt is None:
            return None
        if CONTACT_MIN_MS*MS<=now-self.receipt<=CONTACT_MAX_MS*MS:
            return self.anchor,self.receipt
        if self.prior and CONTACT_MIN_MS*MS<=now-self.prior[1]<=CONTACT_MAX_MS*MS:
            return self.prior
        return None

    def accept(self,plan,guard,keys,*,replay=False):
        if (plan["result"] in ("blocked","failed") or guard["request"]=="press"
                or guard.get("held_after") or guard.get("student_suggest")):
            self.clear()
        elif plan.get("action") in ("attack","thrust") and plan["result"] in ("sent","simulated"):
            down = next((k for k in keys if k["frame"]==plan["frame"] and k["key"]=="left"
                         and k["down"] and k["result"]==plan["result"]),None)
            if not down:
                raise ValueError("追击缺少对应的左键按下回执。")
            receipt = plan["source_ns"] if replay else down["end_ns"]
            self.arm(plan["frame"],plan["segment"],plan["source_ns"],receipt,plan["context"])
        elif plan.get("action") or plan.get("choice"):
            self.clear()

    def observe(self,scene,frame,pixels,*,duplicate=False,cached=None):
        if self.anchor is None:
            return None
        now = scene["now"]
        age = now-self.receipt
        v = scene["view"]
        if (scene["segment"]!=self.segment or not 0<now-self.previous<FRAME_LIMIT
                or scene["warn"]<0 or scene["warn"]>=.72
                or (self.confirmed is None and (age>VISIBLE_MS*MS or v and v.distance>2.8))):
            self.clear()
            return None
        self.previous = now
        if age<=0:
            return None
        sig = dict(anchor=self.anchor,frame=frame,receipt_ns=self.receipt,ready_ns=self.ready)
        if self.confirmed is not None:
            if now>=self.confirmed+YIELD_MS*MS:
                self.clear()
                return None
            return dict(sig,phase="yield",confirmed_ns=self.confirmed)
        # Earlier sparks can belong to Wolf's preceding deflection. Require
        # two distinct observations near the enemy's reticle, after the swing.
        lock = scene["lock"]
        source = self.source_for_flash(now)
        if (source and not duplicate and v and v.distance<=2.35 and lock
                and scene["sample_ns"] is not None and scene["sample_ns"]<=now):
            flare = cached if cached is not None else flash(pixels())
            width,core,half,line_y = flare
            centered = abs(line_y-lock[1])<=32 and abs(lock[0]-480)<=100
            sig.update(width=width,core=core,weaker_half=half,line_y=line_y,centered=centered)
            if centered and strong_flash(flare):
                if self.first is not None:
                    self.confirmed = now
                    first,anchor,receipt = self.first
                    return dict(sig,phase="enemy_deflect",first_ns=first,confirmed_ns=now,
                                anchor=anchor,receipt_ns=receipt)
                self.first = (now,*source)
                # Do not start a swing in the one-frame confirmation gap.
                return dict(sig,phase="possible")
        self.first = None
        return dict(sig,phase="ready" if now>=self.ready else "recover")
