"""R3 on disk. The immutable, versioned release is never a training destination."""
from hashlib import sha256
import json
import os
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
PORTABLE = (APP / "PORTABLE-R3").is_file()
BASE = APP / "baseline" if PORTABLE else None
HISTORY_SHA = "72240b145d4be74ac2a1d9086a9ec8281dc0036cec9a961e224db2e2d692324c"
GLYPH_SHA = "5530865dab1a8b00efd058960077beb8bcb226da3e7c3cb1259d3ddbdb15e178"
EMMA_SHA = "33fb53cdd977696c3e5d42f38fd459936027221ecf0d493c4974866441a4f38a"
EMMA_SCOPE = ("emma", "front", None)
EMMA_ARCHIVE = Path("outputs/teacher-memory-r3/emma/enemy-guard-3-front-unspecified.npz")
SOURCE_BASE = Path("r3-baseline")
SOURCE_EMMA = SOURCE_BASE / "emma" / EMMA_ARCHIVE.name
SEEDED = ("genichiro", "monk", "emma")


def edition():
    if not PORTABLE:
        return None
    marker = APP / "PORTABLE-R3"
    if marker.resolve() != marker:
        raise ValueError("便携包版本文件不能重定向。")
    name = marker.read_text("ascii").strip()
    if name not in ("R3-20261231 Core", "R3-20261231 Local"):
        raise ValueError("未知便携包版本。")
    return name.split()[-1]


def data_root():
    if BASE is None:
        return APP / "outputs"
    choice = os.environ.get("AIFORSEKIRO_DATA")
    root = Path(choice) if choice else Path(os.environ["LOCALAPPDATA"]) / "AiforSekiro" / "R3"
    if not root.is_absolute():
        raise ValueError("个人数据目录必须使用绝对路径。")
    root = root.resolve()
    install = APP.parent if PORTABLE else APP
    if (root.is_relative_to(install) or install.is_relative_to(root)
            or root.is_relative_to(BASE.resolve()) or root == Path(root.anchor)):
        raise ValueError("个人数据目录必须独立于程序和封版经验。")
    for name in ("teacher-memory-r3", "teacher-live"):
        if (root / name).resolve() != root / name:
            raise ValueError("个人经验和录像目录不允许重定向。")
    return root


def checked(path, expected):
    if path.resolve() != path.absolute():
        raise ValueError(f"封版文件不能重定向。{path.name}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"封版文件损坏，请重新解压完整版本。{path.name}")
    return data


def manifest():
    raw = checked(BASE / "experience/manifest.json", HISTORY_SHA)
    return json.loads(raw)


def summary(boss):
    if BASE is not None and boss in SEEDED:
        return manifest()["opponents"][boss]
    return None


def source(path):
    """Only actual player banks use release totals. Scratch/rebuild stores stay separate."""
    if BASE is None:
        return None
    from . import encounters
    path = Path(path).absolute()
    for boss in SEEDED:
        if path == encounters.bank(boss) / "exploration.sqlite3":
            encounters.check_destination(boss, path)
            return boss
    return None


def artifact(boss, name):
    key = f"{boss}/{name}"
    expected = manifest()["files"][key]
    return checked(BASE / "experience" / key, expected)


def legacy_expert(outputs):
    """Only the exact v1.0 source install counts as a legacy release, never a player's model."""
    path = outputs / EMMA_ARCHIVE.relative_to("outputs")
    if not path.is_file() or path.stat().st_size > 1_000_000:
        return None
    if path.resolve() != path.absolute():
        raise ValueError("旧版永真模型不能重定向。")
    raw = path.read_bytes()
    return raw if sha256(raw).hexdigest() == EMMA_SHA else None


def expert(boss, marker, speed):
    if (boss, marker, speed) != EMMA_SCOPE:
        return None
    if BASE is not None:
        return checked(BASE / EMMA_ARCHIVE, EMMA_SHA)
    from . import encounters
    path = encounters.ROOT / SOURCE_EMMA
    if path.exists() or path.is_symlink():
        return checked(path, EMMA_SHA)
    return legacy_expert(encounters.ROOT)


def field(boss, personal):
    if personal and not personal["sources"] and summary(boss):
        from .arena_memory import valid_plan
        plan = json.loads(artifact(boss, "arena.json"))
        if not valid_plan(plan) or plan["boss"] != boss:
            raise ValueError("封版场地与再战不符。")
        if plan["sources"]:
            return plan
    return personal


def perils(boss):
    if not boss:
        return {}
    from . import encounters
    book = json.loads(artifact(boss, "perils.json"))
    for i, (name, item) in enumerate(book.items(), 1):
        if name != f"P{i:03d}" or item["template"]["target"] not in encounters.TARGETS[boss]:
            raise ValueError("封版危招编号或对手不符。")
    return book


def check_ledger(db, boss, *, writing=False):
    """A peril ID is meaningful only relative to its original ordered template set."""
    if not boss:
        return
    key = manifest()["files"][boss + "/perils.json"]
    if db.execute("PRAGMA table_info(r3_base)").fetchone():
        if db.execute("SELECT boss,perils FROM r3_base").fetchall() != [(boss, key)]:
            raise ValueError("个人经验使用了其他版本的危招编号，请保留原目录并使用对应版本。")
    elif db.execute("SELECT 1 FROM attempts LIMIT 1").fetchone():
        raise ValueError("旧评分库未记录封版来源，不能直接混用。请使用单独的个人目录。")
    elif writing:
        db.execute("CREATE TABLE r3_base(boss TEXT PRIMARY KEY, perils TEXT NOT NULL)")
        db.execute("INSERT INTO r3_base VALUES(?,?)", (boss, key))


def check_new_runs(boss, runs):
    if boss:
        runs = set(runs)
        frozen = json.loads(artifact(boss, "choice-groups.json"))["runs"]
        legacy = summary(boss)["legacy_ids"]
        if runs.intersection(frozen) or any(sha256(uid.encode()).hexdigest() in legacy for uid in runs):
            raise ValueError("封版场次不能重复计入个人库。")


def teacher_dtype():
    import numpy as np
    from .action_group_features import SHAPE
    return np.dtype([("target", "<i4"), ("phase", "<i4"), ("window", "<f4", SHAPE)])


def teachers(boss):
    """Read only the four independent founders per stage, including as-yet untrained stages."""
    import numpy as np
    from . import encounters
    from .action_groups import SUPPORT
    raw = artifact(boss, "founders.bin")
    items = np.frombuffer(raw, dtype=teacher_dtype()).reshape(-1, SUPPORT)
    groups = {}
    for phase, group in enumerate(items, 1):
        target = int(group[0]["target"])
        if (target not in encounters.TARGETS[boss] or not (group["target"] == target).all()
                or not (group["phase"] == phase).all() or not np.isfinite(group["window"]).all()):
            raise ValueError("封版建组样例与对手或阶段不符。")
        groups.setdefault(target, {})[phase] = group["window"]
    return groups


def review_teacher(db, samples, by_target, records, batch):
    """A second, fixed teacher scores complete swings after combat, without seeing rewards."""
    if BASE is None or not by_target:
        return
    from . import encounters
    from .action_groups import recognize
    from .action_store import companion
    import numpy as np
    boss = encounters.key(next(iter(by_target)))
    if boss not in SEEDED:
        return
    owner = companion(encounters.bank(boss) / "motions.sqlite3")
    stores = {name: path for _, name, path in db.execute("PRAGMA database_list")}
    if Path(stores["acts"]).resolve() != owner.resolve():
        return
    frozen = teachers(boss)
    for target, indices in by_target.items():
        if target not in frozen:
            continue
        for start in range(0, len(indices), batch):
            window = indices[start:start + batch]
            votes, _, _ = recognize(np.stack([samples[i].window for i in window]), frozen[target])
            for i, phase in zip(window, votes, strict=True):
                if phase:
                    records[i]["release_phase"] = int(phase)
                    records[i]["release"] = HISTORY_SHA


def player_trials(boss, path, target, stages):
    """Only verified B votes independently recognized by the frozen teacher can refine B scores."""
    from contextlib import closing
    import sqlite3
    from .action_store import attach, companion
    from .group_credit import _references
    catalog = Path(path).with_name("motions.sqlite3")
    if not catalog.is_file() or not Path(path).is_file():
        return []
    with closing(sqlite3.connect(catalog.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        attach(db, companion(catalog), frozen=True)
        db.execute("ATTACH DATABASE ? AS experience", (Path(path).resolve().as_uri() + "?mode=ro",))
        rows, _ = _references(db, set(stages.values()), expected=target,
                              foundation=(HISTORY_SHA, stages))
    check_new_runs(boss, (row["run_id"] for row in rows))
    return rows


def add_pools(base, personal):
    """Add sufficient statistics before computing weights. Never average probabilities."""
    from .exploration_learning import probabilities
    probabilities(base)
    probabilities(personal)
    for context, actions in personal.items():
        for action, (count, value) in actions.items():
            if count:
                entry = base[context][action]
                entry[0] += count
                entry[1] = round(entry[1] + value, 6)
    probabilities(base)
    return base


def _foundation(boss):
    """Bxxx and Axxx have separate meanings even if their numeric suffixes coincide."""
    from . import motion_policy as policy
    saved = json.loads(artifact(boss, policy.SNAPSHOT_FILE))
    if saved["model"] != manifest()["files"][boss + "/" + policy.MODEL_FILE]:
        raise ValueError("封版动作学生来源不一致。")
    for mapping in (saved["labels"], saved["stages"]["labels"]):
        for key, label in mapping.items():
            mapping[key] = "B" + label[1:]
    for rows in [saved["references"], *saved["stages"]["transitions"].values()]:
        for row in rows:
            row["label"] = "B" + row["label"][1:]
    return saved


def opening(boss, path, target, personal=None, *, verify=False):
    """Build the same pinned, self-contained snapshot for live inference and later audit."""
    from . import encounters, motion_policy as policy
    from .exploration_memory import load
    from .group_credit import restore_books
    if target != encounters.PRIMARY[boss] or source(path) != boss:
        raise ValueError("请求的动作学生与经验目录不匹配。")
    base = _foundation(boss)
    weights = artifact(boss, policy.MODEL_FILE)
    phases = artifact(boss, policy.PHASE_FILE)
    if sha256(phases).hexdigest() != base["stages"]["model"]:
        raise ValueError("封版阶段学生来源不一致。")
    if verify:
        if summary(boss)["student_phases"] > sum(map(len, teachers(boss).values())):
            raise ValueError("缺少封版教师样例。")
        folder = BASE / "experience" / boss
        cue = policy.open_model(folder / policy.MODEL_FILE, base["model"], None, labels=base["labels"],
                                target=target, stages=base["stages"])
        if cue.model.meta["runs"] != base["runs"][:summary(boss)["trained"]]:
            raise ValueError("封版训练来源不一致。")
    trials = player_trials(boss, path, target, base["stages"]["labels"])
    base["references"].extend(trials)
    if personal is None:
        snapshot = base
        snapshot["runs"].extend(dict.fromkeys(row["run_id"] for row in trials))
        add_pools(snapshot["pooled"], load(path))
        result = dict(data=weights, phase_data=phases)
    else:
        snapshot = json.loads(personal["snapshot"])
        if not {row["run_id"] for row in trials}.issubset(snapshot["runs"]):
            raise ValueError("个人分组和封版评分所依据的场次不一致。")
        if set(snapshot["runs"]).intersection(base["runs"]):
            raise ValueError("封版场次不能重复计入个人动作库。")
        snapshot["pooled"] = add_pools(base["pooled"], snapshot["pooled"])
        snapshot["stages"]["foundation"] = dict(model=base["model"], labels=base["labels"],
                                                 stages=base["stages"])
        snapshot["foundation"] = dict(runs=base["runs"], references=base["references"],
                                      held_injuries=base["held_injuries"])
        result = dict(data=personal["data"], phase_data=personal["phase_data"],
                      base_data=weights, base_phases=phases)
    payload = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode("utf-8")
    restore_books(snapshot, None)
    extra = snapshot.get("foundation", {})
    refs = snapshot["references"] + extra.get("references", [])
    result.update(model=snapshot["model"], totals=snapshot["totals"], pooled=snapshot["pooled"],
                  labels=snapshot["labels"], stages=snapshot["stages"], phase_scores=snapshot["phase_scores"],
                  snapshot=payload, references=len(refs), reassigned=sum(r["from_pool"] for r in refs),
                  late_posture=sum("late_posture" in r for r in refs),
                  held_injuries=len(snapshot["held_injuries"]) + len(extra.get("held_injuries", [])))
    return result
