"""Verified shared perception, optional specialist defense, and reproducible score routing."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import encounters
from .guard_sequence import (LAGS_MS, Pulse, StreamingWindow, body_view, features,
                             temporal_probability)
from .recording import identity
from .weapon_track import GAP_NS

ROLE = "reflection_guard"
VERSION = "reflection-guard-2"
PACKAGE = "reflection-guard-1"
EXPORT = encounters.WEIGHTS / "weapon-geometry" / PACKAGE / "guard.npz"
WEIGHT_SHA256 = "5a8601035706a274b0fe43613295e0f22343ab4e4a2930e2ef0ff56f36722624"
CUTOFF = .76
SHAPES = ((166, 48), (144, 48), (144, 48), (192, 32), (32, 1))
MARKERS = ("unknown", "front")
SELECTION_TEXT = {
    "special_objective": "特殊任务只观察，不发送按键。",
    "shared_default": "本次指定使用共享防御。",
    "no_package": "当前对手、涂装和倍率尚无匹配的专属防御包。",
    "uncalibrated": "专属防御尚未独立校准，暂时只能评分。",
    "calibrated": "专属防御已通过独立场次校准。",
}
# An archived two-model journal must never enter the active learning path.
ARCHIVE_FIELDS = frozenset(("shared_score", "shared_suggest", "exploration_score",
                            "reference_score", "reference_suggest", "reference_cutoff"))


def supports_combat(boss):
    # These encounters need separate objective/phase controllers (R6).
    from .approach_policy import supported
    return supported(boss)


def scope():
    return {b: dict(map_id=f.map_id, targets=list(encounters.TARGETS[b]),
                    gauges=[list(p) for p in f.actors], combat=supports_combat(b))
            for b, f in encounters.BY_KEY.items()}


class SharedStudent:
    """The package is immutable. A recording owns one history and one pulse."""
    cutoff = CUTOFF

    def __init__(self, boss, path=None):
        if boss not in encounters.TARGETS:
            raise ValueError("未确认再战身份。")
        self.boss = boss
        self.targets = encounters.TARGETS[boss]
        raw = (EXPORT if path is None else Path(path)).read_bytes()
        self.file_digest = sha256(raw).hexdigest()
        if self.file_digest != WEIGHT_SHA256:
            raise ValueError("共享防御包与实机核验版不一致。")
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(len(SHAPES))]
        if (meta["scope"] != scope() or meta["role"] != ROLE or meta["version"] != PACKAGE
                or meta["shadow_only"] is not False or meta["cutoff"] != self.cutoff
                or meta["observation"] != "lock-body-1" or meta["calibration_boss"] != encounters.MIBU
                or tuple(meta["verified_export"]["lags_ms"]) != LAGS_MS):
            raise ValueError("共享防御权重、再战清单或校准参数不匹配。")
        for (w, b), (a, n) in zip(self.layers, SHAPES, strict=True):
            if (w.shape != (1, a, n) or b.shape != (1, 1, n)
                    or any(t.dtype != np.float32 or not np.isfinite(t).all() for t in (w, b))):
                raise ValueError("共享防御参数无效。")
            w.flags.writeable = b.flags.writeable = False
        self.layers = tuple(self.layers)
        self.excluded = frozenset(meta["excluded_runs"])
        self.window = StreamingWindow()
        self.current = None
        self.pulse = Pulse(self.cutoff)
        self.uid = None

    def step(self, frame, linked, x, edge):
        if (frame["target_id"] not in self.targets or frame["run_id"] in self.excluded
                or self.uid is not None and self.uid != frame["run_id"]):
            raise ValueError("防御学生只允许当前再战和一场独立录制。")
        self.uid = frame["run_id"]
        t = frame["source_ns"]
        linked = bool(linked and self.window.track == identity(frame)
                      and t - self.window.window.previous <= GAP_NS)
        pair = self.window.push(frame, linked, x, edge)
        self.current = None
        score = None
        if pair is not None:
            # StreamingWindow already masks absent rows, invisible crops and
            # the unsigned direction.
            packed = np.concatenate(pair, axis=1)
            if not np.isfinite(packed).all():
                raise ValueError("实时预测输入包含非有限值。")
            score = temporal_probability(self.layers, packed)
            if not np.isfinite(score):
                raise ValueError("实时防御分数无效。")
            # Expose the exact, already masked input only after resolving shared inference.
            packed.flags.writeable = False
            self.current = packed
        return dict(score=score, suggest=self.pulse.step(t, linked, score))

    def observe(self, frame, row, image):
        world = row["world"]
        if (frame["source_ns"] != row["source_ns"] or frame["frame"] != row["frame"]
                or world is not None and not frame["track_start_ns"] <= world["sample_ns"]
                <= min(frame["source_ns"], frame["capture_start_ns"])):
            raise ValueError("防御画面与已确认的几何采样不一致。")
        x = edge = None
        if row["visual"] is not None:
            x = features(row, image)
            edge = body_view(image, x)
        return self.step(frame, row["continuous"], x, edge)


def gauge(boss, target):
    fight = encounters.BY_KEY[boss]
    if target not in encounters.TARGETS[boss]:
        raise ValueError("当前角色不属于已确认的再战。")
    owner = fight.primary if fight.kind == "puzzle" else target
    return owner, dict(fight.actors)[owner]


def profile(boss, first, *, binding, marker="unknown", controller=None):
    target = first["target_id"]
    owner, gauge_id = gauge(boss, target)
    if (first.get("gauge_target_id", owner) != owner or first.get("gauge_id", gauge_id) != gauge_id
            or binding not in ("right-mouse", "simulate") or marker not in MARKERS
            or binding == "right-mouse" and not supports_combat(boss)):
        raise ValueError("再战角色、血条或实发权限不匹配。")
    plan = dict(version=VERSION, boss=boss, first_target=target, map_id=encounters.BY_KEY[boss].map_id,
                gauge_target_id=owner, gauge_id=gauge_id, mode="shared", binding=binding,
                marker=marker, marker_source="unknown" if marker == "unknown" else "operator",
                combat=supports_combat(boss), bank=boss, calibration_boss=encounters.MIBU,
                cutoff=CUTOFF, score_sources=dict(guard="shared", approach="shared", exploration="shared"))
    if controller is not None:
        from .specialist_control import validate
        validate(controller,boss,marker)
        plan.update(mode="specialist",controller=controller,cutoff=controller["cutoff"],calibration_boss=boss)
        plan["score_sources"]["guard"] = "specialist"
    return plan


def validate_profile(spec, boss, binding):
    expected = profile(boss, dict(spec, target_id=spec["first_target"]),binding=binding,marker=spec["marker"],
                       controller=spec.get("controller"))
    if spec != expected:
        raise ValueError("再战防御配置与录制身份不一致。")


def validate_selection(route, spec):
    """Check the recorded choice against the pinned owner, never today's model files."""
    if "guard_selection" not in route:  # Older recordings predate automatic selection.
        return
    choice = route["guard_selection"]
    if not isinstance(choice,dict) or set(choice)!={"requested","reason"}:
        raise ValueError("缺少本场防御选择的入口或原因。")
    requested, reason = choice["requested"], choice["reason"]
    if not spec["combat"]:
        valid = requested in ("shared","specialist") and reason=="special_objective"
    elif spec["mode"]=="specialist":
        valid = requested in ("specialist","specialist-only") and reason=="calibrated"
    else:
        valid = (requested=="shared" and reason=="shared_default"
                 or requested=="specialist" and reason in ("no_package","uncalibrated"))
    if not valid:
        raise ValueError("防御入口、选择原因与本场控制权不符。")


def verify_config(cfg, boss, uid):
    spec = cfg["reflection"]
    validate_profile(spec, boss, cfg["binding"])
    net = SharedStudent(boss)
    policy = cfg.get("exploration", {})
    card = spec.get("controller")
    if card is not None:
        if (cfg.get("shared_sha256")!=net.file_digest or "specialist_guard" in cfg
                or uid in card["training"]+[card["calibration"]]):
            raise ValueError("专属防御开场身份、对照模型或场次隔离不符。")
    elif "shared_sha256" in cfg:
        raise ValueError("共享防御模式混入了其他控制器。")
    if (cfg.get("student_type") != ROLE or cfg.get("model_sha256") != (card["model"] if card else net.file_digest)
            or cfg.get("cutoff") != spec["cutoff"] or uid in net.excluded
            or cfg.get("live_input") is not (spec["binding"] == "right-mouse")
            or cfg.get("policy") != "weapon_live" or policy.get("mode") != "peril"
            or any(k in cfg for k in ("exploration_model_sha256", "shared_model_sha256", "battle_guard"))
            or policy.get("frozen") or policy.get("guard_timing")
            or cfg.get("replay") or cfg.get("failures") or cfg.get("held_at_end") or policy.get("held_at_end")
            or bool(policy.get("approach_version")) != spec["combat"]):
        raise ValueError("共享模型、控制权或选招来源无法核对。")
    return spec


def check_recording(meta):
    cfg = meta["guard_test"]
    boss = meta["boss"]
    spec = verify_config(cfg, boss, meta["run_id"])
    route = meta.get("routing") or {}
    validate_selection(route,spec)
    if (route.get("mode") != "auto" or route.get("reflection") != spec
            or spec["mode"]=="specialist" and spec["controller"]["scope"]["speed"]!=meta.get("game_speed")
            or any(route.get(k) != spec[k] for k in ("boss", "first_target", "map_id"))
            or type(route.get("prior_runs")) is not int or route["prior_runs"] < 0
            or route.get("specialist") is not bool(cfg["exploration"].get("motion_version"))
            or cfg["live_input"] and not (meta.get("practice_loop") and meta.get("auto_foreground"))):
        raise ValueError("实战路由与防御记录不符。")
    folder = encounters.bank(boss)
    score, motion = Path(route["score_store"]), Path(route["motion_store"])
    isolated = not cfg["live_input"]
    encounters.check_destination(boss, score, motion)
    if (score.resolve() != (folder/"exploration.sqlite3").resolve()
            or isolated and (motion.parts[-2:] != ("isolated","motions.sqlite3")
                             or motion.resolve().is_relative_to(encounters.bank(encounters.DEFAULT).resolve()))
            or not isolated and motion.resolve() != (folder/"motions.sqlite3").resolve()):
        raise ValueError("防御场次的评分库或动作库与再战身份不一致。")
    return spec


def check_positions(meta, states):
    """Verify the original teacher stream before using any of its outcomes."""
    boss = meta["boss"]
    if not states or len(states) != meta["samples"]:
        raise ValueError("缺少本场完整的教师坐标。")
    gauges = {actor: gauge(boss, actor) for actor in encounters.TARGETS[boss]}
    previous = None
    for s in states:
        actor = s["target_id"]
        if (actor not in gauges or s["run_id"] != meta["run_id"]
                or s["sample_ns"] != s["sample_end_ns"] or s["sample_start_ns"] > s["sample_ns"]
                or s.get("gauge_id", gauges[actor][1]) != gauges[actor][1]
                or s.get("gauge_target_id", gauges[actor][0]) != gauges[actor][0]):
            raise ValueError("坐标所属的角色、血条或场次无法确认。")
        if previous is not None and (
                previous["sample_ns"] >= s["sample_ns"]
                or previous["segment"] > s["segment"] or previous["episode"] > s["episode"]
                or previous["segment"] == s["segment"] and (
                    previous["target_id"] != actor or previous["episode"] != s["episode"]
                    or previous["track_start_ns"] != s["track_start_ns"])):
            raise ValueError("教师坐标失序或换阶段时没有切断旧轨迹。")
        previous = s


def decision(answer, spec, row):
    """Preserve common observation gates. A specialist must supply its own recommendation."""
    reason = None
    if not spec["combat"]:
        reason = "special_objective"
    elif row["visual"] is None or answer["score"] is None:
        reason = "missing_observation"
    elif not row["visual"].get("lock") and row["world"] is None:
        reason = "no_lock_or_geometry"
    result = dict(student_score=answer["score"], student_cutoff=spec["cutoff"],
                student_suggest=bool(reason is None and answer["suggest"]),
                raw_suggest=answer["suggest"], guard_owner=spec["mode"], guard_abstention=reason,
                guard_lock=None if row["visual"] is None else bool(row["visual"].get("lock")),
                guard_continuous=bool(row.get("continuous")), pairing=row["pairing"],
                position_sample_ns=row["world"]["sample_ns"] if row["world"] is not None else None)
    if spec["mode"]=="specialist":
        result.update(base_score=answer["score"],base_suggest=answer["suggest"],
                      student_score=None,student_suggest=False,raw_suggest=False)
    return result


def policy_score(event):
    """Approach and exploration retain their original scale, including in a specialist trial."""
    return event["base_score"] if event.get("guard_owner")=="specialist" else event.get("student_score")


class Verifier:
    """Reproduce the original decision before any learning or score writes."""
    def __init__(self, spec, run=None, uid=None):
        validate_profile(spec, spec["boss"], spec["binding"])
        self.spec = spec
        self.student = SharedStudent(spec["boss"])
        self.driver = None
        if spec["mode"]=="specialist":
            from .specialist_control import open_driver
            if run is None or uid is None:
                raise ValueError("核对专属防御需要本场开场快照。")
            self.driver = open_driver(Path(run)/"teacher",spec,uid)

    def skip(self):
        if self.driver is not None:
            self.driver.finish({"kind":"skip"})

    def verify(self, frame, guard, row, image):
        answer = self.student.observe(frame,row,image)
        self.check(frame,guard,decision(answer,self.spec,row))

    def check(self, frame, guard, expect):
        if not ARCHIVE_FIELDS.isdisjoint(guard):
            raise ValueError(f"第 {frame['frame']} 帧含有旧版双模型字段。")
        if self.driver is not None:
            self.driver.verify(frame,guard,expect,self.student.current)
        elif any(k in guard for k in ("base_score","base_suggest","forecast")):
            raise ValueError("共享防御记录混入了专属控制字段。")
        for key, value in expect.items():
            if key not in guard or type(guard[key]) is not type(value) or guard[key] != value:
                raise ValueError(f"第 {frame['frame']} 帧无法复现防御记录 {key}。")
        if guard["request"] == "press" and not expect["student_suggest"]:
            raise ValueError(f"第 {frame['frame']} 帧的按下请求缺少防御建议。")
