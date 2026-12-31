"""One calibrated guard for a pinned opponent. All physical edges stay in GuardControl."""
from copy import copy
from pathlib import Path

from . import encounters, guard_forecast as forecast, reflection_guard as shared, specialist_guard as weights
from .guard_control import FRAME_LIMIT
from .recording import identity


def descriptor(net):
    """Do not allow an archived observer, a cold-start model or a failed calibration to drive."""
    info = net.info
    scope = info["scope"]
    metrics = info.get("metrics")
    if (scope["version"]!=weights.VERSION or scope.get("activation")!="explicit-calibrated"
            or info["cutoff"] is None or not info["calibration"] or not isinstance(metrics,dict)
            or not 0<metrics.get("matched",0)<=metrics.get("references",0)
            or not 0<=metrics.get("unmatched_per_min",-1)<=6.):
        raise ValueError("专属防御未通过独立场次校准。")
    return dict(scope=scope, model=net.digest, cutoff=info["cutoff"], temperature=info["temperature"],
                training=info["train"], calibration=info["calibration"])


def validate(card, boss, marker):
    if (not isinstance(card,dict) or set(card)!={"scope","model","cutoff","temperature","training","calibration"}
            or not isinstance(card["scope"],dict) or card["scope"]!=weights.scope(boss,marker,card["scope"].get("speed"))
            or not isinstance(card["model"],str) or len(card["model"])!=64
            or any(c not in "0123456789abcdef" for c in card["model"])
            or type(card["cutoff"]) not in (int,float) or not 0<card["cutoff"]<=1
            or type(card["temperature"]) not in (int,float) or not .65<=card["temperature"]<=1.85
            or not isinstance(card["training"],list) or not card["training"]
            or not all(isinstance(uid,str) and uid for uid in card["training"]+[card["calibration"]])
            or len(set(card["training"]+[card["calibration"]]))!=len(card["training"])+1):
        raise ValueError("专属防御模型身份、校准来源或再战范围不符。")


def _opening(boss, marker, speed):
    """Only a valid, calibrated local model can displace a matching R3 expert."""
    from .release_memory import expert
    path = weights.location(boss, marker, speed)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raw = None
    if raw is not None:
        candidate = weights.Network.load(raw, boss, marker, speed)
        if candidate.info["cutoff"] is not None:
            return raw
    return expert(boss, marker, speed) or raw


def choose(boss, marker, speed, requested):
    """Resolve one opening. Missing training data is normal, an invalid package is not."""
    if boss not in encounters.BY_KEY or requested not in ("shared","specialist","specialist-only"):
        raise ValueError("未确认再战身份或防御模式。")
    card = None
    if not shared.supports_combat(boss):
        reason = "special_objective"
    elif requested == "shared":
        reason = "shared_default"
    else:
        raw = _opening(boss,marker,speed)
        if raw is None:
            reason = "no_package"
        else:
            net = weights.Network.load(raw,boss,marker,speed)
            if net.info["cutoff"] is None:
                reason = "uncalibrated"
            else:
                card = descriptor(net)
                reason = "calibrated"
    if requested == "specialist-only" and card is None:
        raise ValueError(shared.SELECTION_TEXT[reason])
    return card, dict(requested=requested,reason=reason)


def select(boss, marker, speed):
    """Strict selection for a single trial or explicit model inspection."""
    return choose(boss,marker,speed,"specialist-only")[0]


def open_driver(folder, spec, uid, *, recording=False):
    """Pin exact bytes before the fight. All subsequent verification uses only the opening copy."""
    boss,marker,card = spec["boss"],spec["marker"],spec["controller"]
    validate(card,boss,marker)
    if not uid or spec["mode"]!="specialist" or spec["cutoff"]!=card["cutoff"]:
        raise ValueError("缺少本场专属防御授权。")
    speed = card["scope"]["speed"]
    snapshot = Path(folder)/weights.OPENING
    raw = _opening(boss,marker,speed) if recording else snapshot.read_bytes()
    if raw is None:
        raise ValueError("开场专属防御已移除。")
    net = weights.Network.load(raw,boss,marker,speed,uid)
    if descriptor(net)!=card:
        raise ValueError("本场专属防御与开场权重不符。")
    if recording:
        with snapshot.open("xb") as f:
            f.write(raw)
    return Driver(net,uid)


class Driver:
    """Propose before the send interlock. Only accepted decisions advance the alert state."""
    def __init__(self, net, uid):
        descriptor(net)
        if uid in net.info["train"]+[net.info["calibration"]]:
            raise ValueError("本场专属防御与训练或校准场次重叠。")
        self.net,self.uid = net,uid
        self.alert = forecast.Alert(net.info["cutoff"])
        self.key = self.pending = None
        self.previous_seq = 0

    def predict(self, frame, base, window, clock, authorization, enabled):
        if (frame["run_id"]!=self.uid or frame["target_id"] not in self.net.info["scope"]["targets"]
                or base["guard_owner"]!="specialist" or base["student_cutoff"]!=self.net.info["cutoff"]
                or (window is None)!=(base["base_score"] is None)):
            raise ValueError("专属防御输入与本场身份或共享观察不符。")
        scalar,prob = self.net.forecast(window)
        ready = clock()
        age = ready-frame["source_ns"]
        score = None if prob is None else float(forecast.risk(prob,age))
        valid = (enabled and base["guard_abstention"] is None and 0<=age<=FRAME_LIMIT
                 and ready>=frame["capture_end_ns"])
        key = (identity(frame),authorization)
        alert = copy(self.alert)
        signal = alert.step(frame["source_ns"],base["guard_continuous"] and self.key==key,
                            score if valid else None)
        self.pending = alert,key
        base.update(student_score=score,student_suggest=bool(signal),raw_suggest=bool(signal),
                    forecast=dict(ready_ns=ready,authorization=authorization,enabled=enabled,aux=scalar,
                                  prob=None if prob is None else prob.tolist()))

    def finish(self, event):
        if event["kind"]=="safety":
            return
        if event["kind"]=="skip" or event["result"] in ("blocked","failed"):
            self.key = None
        else:
            self.alert,self.key = self.pending
        self.pending = None

    def verify(self, frame, event, base, window):
        timing = event.get("forecast")
        if not isinstance(timing,dict):
            raise ValueError("专属防御缺少动作前的时序预测。")
        ready = timing.get("ready_ns")
        serial,enabled = timing.get("authorization"),timing.get("enabled")
        live = event["binding"]=="right-mouse"
        if (type(ready) is not int or not event["decision_start_ns"]<=ready<=event["decision_ns"]
                or type(enabled) is not bool
                or live and type(serial) is not int
                or not live and (serial is not None or not enabled)
                or event["result"] not in ("blocked","failed") and
                   (not enabled or serial!=event.get("authorization") or live and not event.get("armed")
                    or not 0<=ready-frame["source_ns"]<=FRAME_LIMIT)):
            raise ValueError("专属防御的预测时间或操作权限无法复现。")
        self.predict(frame,base,window,lambda:ready,serial,enabled)
        # A watchdog up can arrive between selecting a release and recording that decision.
        consecutive = event["seq"]==self.previous_seq+1
        if (event["request"]=="press" and not base["student_suggest"]
                or consecutive and event["result"]!="blocked" and not event["held_before"]
                and (event["request"]=="press")!=base["student_suggest"]):
            raise ValueError("防御按下请求与专属预警不一致。")
        self.previous_seq = event["seq"]
        self.finish(event)
