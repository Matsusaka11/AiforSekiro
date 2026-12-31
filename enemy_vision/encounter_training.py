"""Inspect and load only the current reflection's memory and specialist."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from . import encounters as fights
from . import release_memory as release
from .action_store import VERSION as ACTION_VERSION, companion
from .action_validation import bundle


def _query(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)


def check_bank(folder, *, outputs=None):
    """Validate the identity inside all stores, even after a file was copied."""
    folder = Path(folder)
    boss = fights.bank_owner(folder,outputs)
    title = fights.title(boss)
    targets = fights.TARGETS[boss]
    scores = folder/"exploration.sqlite3"
    memory = folder/"motions.sqlite3"
    groups = companion(memory)
    fights.check_destination(boss,folder,scores,memory,groups,bundle(memory),outputs=outputs)
    if scores.is_file():
        with closing(_query(scores)) as db:
            for target,kind in db.execute("SELECT DISTINCT json_extract(details,'$.target_id'),"
                                          "json_type(details,'$.target_id') FROM attempts"):
                # Original Genichiro scores predate per-row target tagging.
                if kind is None and boss==fights.DEFAULT:
                    continue
                if target not in targets or kind!="integer":
                    raise ValueError(f"{title}评分库含有其他敌人或无来源的评分。")
    if groups.exists()!=memory.exists():
        raise ValueError(f"{title}动作库和分组库不完整。")
    if not groups.is_file():
        if bundle(memory).exists():
            raise ValueError(f"分组学生缺少{title}的训练来源。")
        return 0,False
    with closing(_query(groups)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0]!=ACTION_VERSION:
            raise ValueError(f"{title}的分组库版本与当前视觉模板不一致。")
        for table in ("samples","phases"):
            if any(ch not in targets for ch, in db.execute(f"SELECT DISTINCT target FROM {table}")):
                raise ValueError(f"{title}动作库中存在其他敌人的样本。")
        runs = list(db.execute("SELECT uid,mode FROM sessions"))
        modes = ("recorded","observations") if boss==fights.DEFAULT else ("recorded",)
        if any(mode not in modes for _,mode in runs):
            raise ValueError(f"模拟记录不能用作{title}实战评分的来源。")
        shared = bool(db.execute("SELECT phase FROM samples WHERE phase IS NOT NULL "
                                 "GROUP BY phase HAVING count(DISTINCT uid)>=2 LIMIT 1").fetchone())
    with closing(_query(memory)) as db:
        if {uid for uid, in db.execute("SELECT run_id FROM runs")}!={uid for uid,_ in runs}:
            raise ValueError(f"{title}动作库和分组库的场次不一致。")
        release.check_new_runs(release.source(scores), (uid for uid, _ in runs))
        if any(ch not in targets for ch, in db.execute("SELECT DISTINCT json_extract(info,'$.target_id') FROM motions")):
            raise ValueError(f"{title}动作库中存在其他敌人的样本。")
    return len(runs),shared


def inspect(boss, *, verify_model=False):
    folder = fights.bank(boss)
    runs,_ = check_bank(folder)
    catalog = folder/"motions.sqlite3"
    ready = bundle(catalog).is_dir() or bool(release.summary(boss))
    if verify_model and ready:
        from .exploration_memory import motion_snapshot, load_perils
        scores = folder/"exploration.sqlite3"
        motion_snapshot(scores, catalog, target=fights.PRIMARY[boss], verify=True)
        load_perils(scores)
    return runs, ready


def configure(args):
    """Resolve stores only after two ticks confirm the opponent."""
    boss = args.boss
    folder = fights.bank(boss)
    simulated = args.reflection["binding"] == "simulate"
    args.action_memory = folder / "motions.sqlite3"
    args.explore_memory = folder / "exploration.sqlite3"
    if any(args.output.resolve().is_relative_to(path.resolve()) for path in
           (fights.bank(fights.DEFAULT),fights.ROOT/"teacher-memory")):
        raise ValueError("录制目录不能位于正式经验库内。")
    if simulated:
        args.action_memory = args.output / "isolated/motions.sqlite3"
    fights.check_destination(boss, args.explore_memory, args.action_memory, companion(args.action_memory),
                             bundle(args.action_memory))
    args.previous_runs, ready = inspect(boss)
    args.motion_choices = ready and not simulated
    base = release.summary(boss)
    origin = f"封版 {base['registered']} 场，个人 " if base else ""
    print(f"{fights.title(boss)}已有 {origin}{args.previous_runs} 场实战记录。经验目录为 {folder}。", flush=True)


def bootstrap(memory):
    """Publish only after two distinct runs agree, then refit as the corpus doubles."""
    from .action_validation import build,load_check
    from .teacher_stream import busy_for_maintenance
    from .group_credit import snapshot
    memory = Path(memory)
    directory = memory.parent
    live = fights.ROOT/"teacher-live"
    boss = fights.bank_owner(directory)
    title = fights.title(boss)
    if busy_for_maintenance(live):
        return "已有实战在等待或录制，暂缓训练招式学生。"
    if memory.resolve()!=(fights.bank(boss)/"motions.sqlite3").resolve():
        raise ValueError("只允许在对应的独立实战库训练。")
    size,shared = check_bank(directory)
    if size<2 or not shared:
        return f"等待不同实战重复出现同一动作片段，再训练{title}的招式学生。"
    previous = bundle(memory)
    if previous.is_dir():
        trained = len(json.loads((previous/"manifest.json").read_text("utf8"))["runs"])
        if size<2*trained:
            return f"沿用 {trained} 场训练的{title}招式学生。"
    destination = memory.with_suffix(f".action-check-{size:08d}")
    if destination.exists():
        raise ValueError(f"同批次{title}学生已存在。")
    print(f"正在用 {size} 场{title}实战训练招式学生。已有防御模型不变。",flush=True)
    with TemporaryDirectory(prefix=".student-",dir=directory) as temp:
        staged = Path(temp)/"model"
        build(memory,staged,workers=1)
        _,_,meta = load_check(memory,staged,None)
        if len(meta["runs"])!=size:
            raise ValueError(f"训练期间{title}记录已更新，下场复盘再试。")
        snapshot(directory/"exploration.sqlite3",staged,memory,target=fights.PRIMARY[boss],archive=live)
        if staged.resolve().parent.parent!=directory.resolve() or destination.resolve().parent!=directory.resolve():
            raise ValueError(f"{title}学生发布目录异常。")
        staged.rename(destination)
    return f"{title}招式学生训练完成，使用了 {size} 场实战。从下场开始检验跨场识别。"


def finish(run,outcome,verified):
    from .transfer_report import save
    run = Path(run)
    report = save(run,outcome,verified=verified)
    print(f"已保存本场迁移核对结果。{report}",flush=True)
    if verified and outcome["binding"]=="right-mouse":
        print(bootstrap(Path(outcome["memory"])),flush=True)
