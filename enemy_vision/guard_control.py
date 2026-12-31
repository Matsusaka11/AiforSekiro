"""Auditable, single-owner guard button. Ordinary policies receive pixels only."""

from collections import Counter, deque
import json
from threading import Lock
import time

import cv2
import numpy as np

from .combat_filter import combat_visible
from .guard_input import InterlockChanged, WAITING_FOREGROUND
from .practice import REFILL


MS = 1_000_000
FRAME_LIMIT = 50 * MS
HOLD_LIMIT = 200 * MS
MAX_RELEASE_TRIES = 3
FRAME_KEYS = ("run_id", "segment", "frame", "image", "source_ns", "capture_end_ns")


class Simulation:
    binding = "simulate"
    live = False

    def blocked_reason(self, held):
        return None

    def send(self, down):
        pass


def decode(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("学生画面解码失败。")
    return image


class GuardControl:
    """The writer supplies frames. The capture supervisor can release independently.

    Neither inference nor file I/O holds the button lock. Only the recording
    thread flushes the event queue, then the supervisor after joining it.
    """

    observe_paused = False

    def __init__(self, path, *, backend=None, policy,
                 clock=time.perf_counter_ns, active=lambda segment: True, refill_after=None):
        self.backend = Simulation() if backend is None else backend
        self.policy = policy
        self.clock, self.active = clock, active
        if refill_after is not None and (not self.observe_paused or not self.backend.live):
            raise ValueError("仅持续防御实发允许跨练习重置保留授权。")
        self.refill_after, self.in_progress = refill_after, None
        self.carried_refills = self.watchdog_refreshes = 0
        self.held = self.stopped = False
        self.pressed_ns = self.last_seen_ns = None
        self.last = self.previous = self.decision = None
        self.release_tries = 0
        self.failures = self.seq = 0
        self.counts = Counter()
        self.lock, self.pending = Lock(), deque()
        self.log = path.open("x", encoding="utf-8")

    def preparing(self, stamp):
        """Track the single verified image being encoded. Never a send permission."""
        with self.lock:
            self.in_progress = stamp

    def _refill(self, old, new):
        return (self.refill_after is not None and self.backend.armed
                and new == old + 1 and self.refill_after(old) == new)

    def _watch_ref(self, now):
        old, new = self.previous, self.in_progress
        if (not self.held and new and self.observe_paused and self.backend.live
                and now - min(old["source_ns"], old["capture_end_ns"]) > FRAME_LIMIT
                and old["run_id"] == new["run_id"] and new["frame"] > old["frame"]
                and 0 < new["source_ns"] - old["source_ns"] < FRAME_LIMIT
                and new["capture_end_ns"] <= now
                and now - min(new["source_ns"], new["capture_end_ns"]) <= FRAME_LIMIT
                and (old["segment"] == new["segment"] or self._refill(old["segment"], new["segment"]))):
            self.watchdog_refreshes += 1
            return new
        return old

    def _frame_block(self, ref, now):
        if self.stopped:
            return "stopped"
        boundary = None
        if not self.active(ref["segment"]):
            if self._refill(ref["segment"], ref["segment"] + 1):
                # A previous-segment decision can never be sent. Still
                # check manual takeover, focus and frame expiry.
                boundary = REFILL
            else:
                if self.backend.live:
                    self.backend.disarm("inactive_track")
                return "inactive_track"
        if now < ref["capture_end_ns"] or now - min(ref["source_ns"], ref["capture_end_ns"]) > FRAME_LIMIT:
            if self.backend.live:
                self.backend.disarm("stale_frame")
            return "stale_frame"
        return boundary

    def _block(self, ref, now):
        boundary = self._frame_block(ref, now)
        if boundary and boundary != REFILL:
            return boundary
        try:
            return self.backend.blocked_reason(self.held) or boundary
        except OSError:
            if self.backend.live:
                self.backend.disarm("input_unavailable")
            return "input_unavailable"

    def _emit(self, ref, kind, request, start, decision, reason=None):
        """Called under lock. State changes only on a successful down/up."""
        before = self.held
        send_start = send_end = error = None
        if reason and kind != "safety":
            result = "blocked"
        elif request == "wait":
            result = "wait"
        elif (request == "press") == self.held:
            result = "unchanged"
        else:
            if request == "release":
                self.release_tries += 1
            send_start = self.clock()
            try:
                self.backend.send(request == "press")
            except InterlockChanged as exc:
                # The button was never sent. A pause is not an OS insertion failure.
                if request != "press":
                    raise
                result, reason, send_start = "blocked", exc.strerror, None
            except OSError as exc:
                error = str(exc)
                result = "failed"
                self.failures += 1
                self.stopped = True
            else:
                self.held = request == "press"
                self.release_tries = 0
                self.pressed_ns = send_start if self.held else None
                result = "sent" if self.backend.live else "simulated"
            if send_start is not None:
                send_end = self.clock()
        self.seq += 1
        self.counts[kind] += 1
        self.counts[result] += 1
        self.pending.append(dict(ref, seq=self.seq, kind=kind, binding=self.backend.binding,
                                 timeline="live",
                                 decision_start_ns=start, decision_ns=decision, request=request,
                                 send_start_ns=send_start, send_end_ns=send_end,
                                 result=result, reason=reason, error=error,
                                 held_before=before, held_after=self.held))
        if kind != "safety":
            self.decision = self.pending[-1]

    def _release(self, reason):
        if reason == "frame_timeout" and self.backend.live:
            self.backend.disarm(reason)
        while self.held and self.release_tries < MAX_RELEASE_TRIES:
            now = self.clock()
            self._emit(self.last, "safety", "release", now, now, reason)

    def _expired(self, now):
        if self.held:
            if now - self.pressed_ns >= HOLD_LIMIT:
                return "hold_limit"
            if now - self.last_seen_ns >= FRAME_LIMIT:
                return "frame_timeout"
        return None

    def supervise(self, *, stop=False):
        """Called outside the disk thread, even if no more frames arrive."""
        with self.lock:
            self.stopped |= stop
            if stop and self.observe_paused and self.backend.live:
                self.backend.disarm("shutdown")
            if self.previous and (self.held or self.backend.live):
                now = self.clock()
                reason = "shutdown" if stop else self._expired(now) or self._block(self._watch_ref(now), now)
                if reason:
                    self._release(reason)

    def _decide(self, stamp, bgr, recent):
        return self.policy(bgr)

    def observe(self, stamp, bgr, recent=None):
        ref = {k: stamp[k] for k in FRAME_KEYS}
        if self.previous is not None and (ref["run_id"] != self.previous["run_id"]
                                          or ref["frame"] <= self.previous["frame"]
                                          or ref["source_ns"] <= self.previous["source_ns"]):
            raise ValueError("操作记录要求同一场严格递增的帧号与时间。")
        visible = combat_visible(bgr)
        with self.lock:
            self.in_progress = None
            keep = False
            now = self.clock()
            if self.previous and self.previous["segment"] != ref["segment"]:
                keep = (ref["source_ns"] - self.previous["source_ns"] < FRAME_LIMIT
                        and (not self.held or now-min(self.previous["source_ns"],
                                                     self.previous["capture_end_ns"]) <= FRAME_LIMIT)
                        and self._refill(self.previous["segment"], ref["segment"]))
                if self.backend.live and not keep:
                    self.backend.disarm("segment_changed")
                self._release(REFILL if keep else "segment_changed")
            elif (self.observe_paused and self.backend.live and self.previous and
                  ref["source_ns"] - self.previous["source_ns"] >= FRAME_LIMIT):
                self.backend.disarm("frame_timeout")
                self._release("frame_timeout")
            self.previous = ref
            expired = self._expired(now)
            if expired:
                self._release(expired)
            reason = self._block(ref, now)
            if not visible:
                if self.backend.live:
                    self.backend.disarm("hud_hidden")
                reason = "hud_hidden"
            elif (reason == WAITING_FOREGROUND and self.observe_paused and self.backend.live
                  and not self.held and self.backend.confirm_frame(stamp, recent)):
                # Only the writer may enable on a new combat frame. Recheck focus,
                # manual input and freshness before this frame may lead to a press.
                reason = self._block(ref, self.clock())
            if reason:
                self._release(reason)
            if stamp["duplicate_image"]:
                reason = reason or "duplicate_image"
            if keep and not reason and self.backend.armed:
                self.carried_refills += 1
            # A valid observation can teach us something even while manual control
            # is active. Never queue such a request for a later authorization.
            infer = not reason or (self.observe_paused and not stamp["duplicate_image"]
                                   and reason in (WAITING_FOREGROUND, "already_pressed", "modifier_pressed",
                                                  "cursor_outside", "swapped_buttons"))
            if not infer:
                self._emit(ref, "skip", None, now, now, reason)
            else:
                self.last_seen_ns = now
                self.last = ref
                generation = getattr(self.backend, "generation", None)

        if infer:
            start = self.clock()
            request = self._decide(stamp, bgr, recent)
            decision = self.clock()
            if request not in ("press", "release", "wait"):
                raise ValueError("学生只能请求按下防御、松开防御或等待。")
            with self.lock:
                final = self._block(ref, self.clock())
                if not final and request == "press" and self.backend.live:
                    # Native focus/button checks may themselves take time or
                    # allow the sampling thread to publish another segment.
                    final = self._frame_block(ref,self.clock())
                if final:
                    self._release(final)
                reason = reason or final
                if not reason and generation != getattr(self.backend, "generation", None):
                    reason = "authorization_changed"
                self._emit(ref, "decision", request, start, decision, reason)
                if self.failures:
                    self._release("send_failure")
        self.flush()
        if self.failures:
            raise OSError("防御输入发送失败，记录见 teacher/actions.jsonl。")

    def flush(self):
        with self.lock:
            rows, self.pending = self.pending, deque()
        for row in rows:
            self.log.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.log.flush()

    def close(self):
        try:
            self.supervise(stop=True)
            self.flush()
        finally:
            self.log.close()
        stats = dict(binding=self.backend.binding, live_input=self.backend.live,
                     replay=False, counts=dict(self.counts), rows=self.seq,
                     held_at_end=self.held, failures=self.failures)
        presses = getattr(self.backend, "sent_presses", None) if self.backend.live else 0
        if type(presses) is int:
            stats["sent_presses"] = presses
        if self.observe_paused and self.backend.live:
            stats.update(carried_refills=self.carried_refills, watchdog_refreshes=self.watchdog_refreshes)
        return stats
