"""Read-only view of a completed decision. No game access and no button output."""
from dataclasses import dataclass

from .recording import KEY

MS = 1_000_000
STALE_NS = 240 * MS

# Only these numeric observations cross the process boundary. No frame pixels,
# outcomes, future samples, plan probabilities, teacher labels or database writes.
def packet(stamp, guard, plan, row, *, pending=None, motor=None):
    i, now = stamp["frame"],stamp["source_ns"]
    if guard["frame"]!=i or guard["source_ns"]!=now:
        raise ValueError("显示框收到的防御决定与画面不匹配。")
    p = plan or {}
    if p and (p["frame"]!=i or p["source_ns"]!=now or p["guard_seq"]!=guard["seq"]):
        raise ValueError("显示框收到的操作与画面不匹配。")
    skipped = guard["kind"]!="decision" or stamp["duplicate_image"]
    if skipped or not row or row["frame"]!=i or row["source_ns"]!=now:
        row = {}
    world,visual = row.get("world"),row.get("visual")
    if world and not stamp["track_start_ns"]<=world["sample_ns"]<=min(now,stamp["capture_start_ns"]):
        world = None
    if world:
        world = {k:world[k] for k in ("distance","height","velocity","horizontal","closing","relative_xyz")}
    if visual:
        blade = visual["blade"]
        visual = dict(lock=visual["lock"],blade={k:blade[k] for k in ("x","y","length","angle")} if blade else None)
    counter,pressure = p.get("counter") or {},p.get("pressure") or {}
    return dict(frame=i,source_ns=now,**{k:stamp[k] for k in KEY},
                binding=guard["binding"],armed=guard.get("armed"),authorization=guard.get("authorization"),
                auto_foreground=guard.get("auto_foreground",False),
                request=guard["request"],guard_result=guard["result"],held=guard["held_after"],
                blocked=guard.get("reason") or p.get("reason"),score=guard.get("student_score"),
                cutoff=guard.get("student_cutoff"),suggest=guard.get("student_suggest"),
                visual=visual,world=world,sweep=row.get("stable"),threat=row.get("combined_threat"),
                duplicate=stamp["duplicate_image"],strategy=plan is not None,
                action=p.get("action"),choice=p.get("choice"),context=p.get("context"),
                move=p.get("move"),result=p.get("result"),state=p.get("state"),warn=p.get("warn"),
                peril=(p.get("peril") or {}).get("match"),pending=pending, motor=motor,
                counter=counter.get("context"),phase=counter.get("phase"),
                pressure=pressure.get("phase"),ready_ns=p.get("ready_ns",pressure.get("ready_ns")),
                advance_ms=p.get("advance_ms"),slope_ready=p.get("slope_ready"))


def snapshot(stamp, control):
    """Called only after defense, exploration and the online teacher have returned."""
    pending = getattr(getattr(control,"explorer",None),"pending",None)
    if pending is not None:
        due,draw,_ = pending
        pending = (due,draw.get("choice"),draw.get("context") or draw.get("peril_start"))
    motor = getattr(control,"motor",None)
    if motor:
        motor = (motor["action"],motor.get("context"),motor.get("move"))
    p = packet(stamp,control.decision,control.last_plan,getattr(control,"observation",None),
               pending=pending,motor=motor)
    cue = getattr(getattr(control,"explorer",None),"motion_cue",None)
    if (cue is not None and p["visual"] and p["visual"]["lock"] is not None
            and p["guard_result"] not in ("blocked","failed") and not p["duplicate"]):
        sample = cue.display_sample(stamp,p["authorization"])
        if sample is not None:
            p["motion_sample"] = sample
    spec = getattr(control, "reflection", None)
    if isinstance(spec, dict):
        from .encounters import TARGETS
        targets = TARGETS[spec["boss"]]
        p["guard_owner"] = spec["mode"] if spec["combat"] else "observe"
        p["guard_abstention"] = control.decision.get("guard_abstention")
        if len(targets) > 1 and spec["combat"]:
            p["form"] = targets.index(stamp["target_id"]) + 1
    strategy = (control.last_plan or {}).get("strategy")
    if strategy:
        p["choice_id"] = (strategy.get("cue") or {}).get("label")
    wall = (control.last_plan or {}).get("wall") or {}
    if p["world"] and p["visual"] and wall.get("basis") in ("roof","history","trail","recovery","local"):
        p["wall_source"] = wall["basis"]
    presses = getattr(getattr(control,"backend",None),"sent_presses",None)
    if p["binding"] != "simulate" and type(presses) is int:
        p["sent_presses"] = presses
    return p


@dataclass(frozen=True)
class Panel:
    episode: int
    mode: str
    enemy: str
    tag: str
    wolf: str
    key: str
    recent: str
    alert: bool = False
    sent_presses: int | None = None

    @property
    def heading(self):
        if self.mode == "模拟":
            return "仅模拟 · 不发送按键"
        if self.sent_presses is not None:
            return f"实战 · {self.mode}    已发键 {self.sent_presses} 次"
        return self.mode


def action_name(action,context=None,move=None):
    if action=="attack":
        return {"after_deflect":"反斩","after_mikiri":"识破后反击","pressure":"追击"}.get(context,"出刀"),"左键"
    if action=="thrust":
        return "尝试突刺","长按左键"
    if action=="step":
        return "垫步","空格"
    if action=="rise":
        return "尝试起身","空格"
    if action=="jump":
        return "向前跳跃","W + Shift"
    if action=="circle":
        return {"A":"向左绕行","D":"向右绕行"}.get(move,"绕行"),move or ""
    if action=="escape":
        return "垫步离墙",f"{move} + 空格" if move else "空格"
    if action=="relock":
        return "尝试重新锁定","U"
    if action=="approach":
        return "接近敌人","W"
    return "等待",""


def enemy_signal(p):
    """Order by evidence, never turn a suggested response into an attack label."""
    warn = p["warn"] or 0.
    if warn<0 and p["state"]=="warning":
        return "红光遮挡","暂缓操作",False
    if p["peril"] or p["pending"] or p["context"] in ("peril_close","peril_far") or warn>=.72:
        return "危招",p["peril"] or ("观察中" if p["pending"] else ""),True
    if p["pressure"] in ("enemy_deflect","yield"):
        return "疑似弹开狼的刀","",True
    if p["counter"] and p["phase"] in ("ready","confirmed"):
        return ("疑似被狼弹开" if p["counter"]=="after_deflect" else "疑似被识破"),"",False
    if p["pressure"]=="possible":
        return "交锋火花","待确认",False
    if p["suggest"] or p["request"]=="press" or p["sweep"]:
        return "攻击逼近","",True
    if high(p):
        return "疑似来袭","",True
    if (p["threat"] or 0.)>=.52:
        return "武器快速移动","",False
    closing = (p["world"] or {}).get("closing") or 0.
    if closing>=3.5:
        return "距离快速缩短","",False
    if closing<=-3.5:
        return "距离拉开","",False
    if not p["visual"] or not p["visual"]["lock"]:
        return "未识别","",False
    if p["visual"]["blade"] and p["threat"] is not None:
        return "未见明显攻势","",False
    return "未识别","",False


def high(p):
    return p["score"] is not None and p["cutoff"] is not None and p["score"]>=p["cutoff"]


def mode_of(p):
    if "failed" in (p["guard_result"],p["result"]):
        return "输入失败"
    if p["binding"]=="simulate":
        return "模拟"
    if p["armed"] is False:
        return "已暂停"
    if "blocked" in (p["guard_result"],p["result"]) and p["blocked"]!="duplicate_image":
        return "已暂停"
    return "自动操作"


def countdown(ns):
    # Time to a choice, never a countdown to a guaranteed input.
    ms = max(0,round(ns/(100*MS))*100)
    return f"约 {ms} ms" if ms else "待选"


def wolf_signal(p):
    """Show pending, committed and transmitted actions separately."""
    key = "K" if p["binding"]=="k" else "右键"
    if p["request"]=="press" and p["guard_result"] in ("sent","simulated"):
        return "防御",key
    if p["held"]:
        return "保持防御",key
    if p["request"]=="release" and p["guard_result"] in ("sent","simulated"):
        return "松开防御",key
    if p["result"]=="proposal":
        return "仅建议"+action_name(p["action"])[0],"不发送"
    if p["result"] in ("sent","simulated") and p["action"]:
        if p["state"]=="rise_retry":
            return "再次尝试起身","空格"
        return action_name(p["action"],p["context"],p["move"])
    if p["motor"]:
        return action_name(*p["motor"])
    if p["choice"]=="wait":
        return "主动等待",""
    state = p["state"]
    if state=="rise_wait":
        return "疑似倒地","准备起身"
    if state=="rise_check":
        return "观察起身反应","暂不评分"
    if p["pending"]:
        due,choice,_ = p["pending"]
        if choice:
            return "拟"+action_name(choice)[0],"待确认"
        return "判断危招",countdown(due-p["source_ns"])
    if p["pressure"] in ("possible","enemy_deflect","yield") or state=="yield_to_enemy":
        return "暂停追击",""
    if high(p):
        if p.get("guard_owner")=="specialist":
            return "防御风险偏高","未发新按键"
        return "防御候选","待确认"
    if state=="attack_recovery" and p["ready_ns"]:
        return "等待追击机会",countdown(p["ready_ns"]-p["source_ns"])
    if state=="counter_pending":
        return "等待反击机会",""
    if state=="warning":
        return "警戒危招",""
    if state=="unsafe_step":
        return "取消垫步",""
    if state=="no_path":
        return "落点受限",""
    if p.get("wall_source") and state in ("view_angle","unknown_motion","cooldown","reorient"):
        source = {"history":"过往轨迹","trail":"本轮来路","roof":"天守阁边界","recovery":"持续停滞",
                  "local":"局部地形"}
        return "疑似受困",source[p["wall_source"]]
    if state in ("escape","stuck","reorient"):
        return "寻找离墙方向",""
    if state=="escape_recovery":
        return "观察离墙落点",""
    if state=="relocking":
        return "检查锁定点",""
    if state=="cooldown":
        ready = p.get("ready_ns")
        remaining = max(0,round((ready-p["source_ns"])/MS)) if ready else 0
        return "动作冷却",f"{remaining} ms" if remaining else ""
    visual = p["visual"] or {}
    lock = visual.get("lock")
    if state in ("view_angle","threat") and p.get("slope_ready") is False:
        return "核对地面高差",""
    if state in ("view_angle","uncertain"):
        if p["duplicate"]:
            return "等待新画面",""
        if not lock:
            return "未找到锁定点",""
        if state=="uncertain" and (not p["world"] or p["world"]["closing"] is None):
            return "等待坐标更新",""
        if abs(lock[0]-480)>100:
            return "锁定点偏侧",""
        if lock[1]<150 or lock[1]>330:
            if state=="view_angle" and p.get("advance_ms") is not None:
                return "确认高位锁定",""
            return ("锁定点偏高" if lock[1]<150 else "锁定点偏低"),""
        return "锁定点不稳",""
    if state=="unknown_motion":
        return ("等待武器轨迹" if visual.get("blade") else "未看清武器"),""
    if state=="threat" and p["world"] and abs(p["world"]["height"])>.85 and not p["sweep"]:
        return "地面高差过大",""
    if state=="threat" and not visual.get("blade") and not p["sweep"] and (p["threat"] or 0.)<.52:
        return "未看清武器",""
    if state in ("threat","defend") or (not p["strategy"] and p["visual"]):
        return "防御观察",""
    if state in ("near","approach"):
        return "观察出手机会" if state=="near" else "判断距离",""
    if state=="unsteady":
        return "距离或攻势不稳",""
    if state=="disabled" or not p["visual"]:
        return "等待新画面",""
    return "观察中",""


class _Hint:
    """Debounce passive text only. Never delay a command, warning, ID or pause."""
    def __init__(self):
        self.current = self.candidate = None
        self.seen = self.since = 0

    def update(self,now,text):
        if text!=self.candidate:
            self.candidate,self.since = text,now
        if (self.current is None or text is None or now-self.since>=80*MS
                or now-self.seen>=180*MS):
            self.current = text
        if text==self.current:
            self.seen = now
        return self.current


PASSIVE = {"观察中","判断距离","观察出手机会","防御观察","等待新画面","寻找离墙方向","落点受限",
           "动作冷却","未找到锁定点","等待坐标更新","锁定点偏侧","锁定点偏高","锁定点偏低",
           "确认高位锁定","锁定点不稳","等待武器轨迹","未看清武器","距离或攻势不稳","核对地面高差","地面高差过大"}


class Presenter:
    """Consume events in source time, so frame rate and wall time cannot extend a cue."""
    def __init__(self,model=None,*,labels=None):
        self.model = model
        self.labels = labels
        self.model_error = None
        self.reset()

    def reset(self):
        self.previous = self.recent = self.cue = self.label = None
        self.warning = self.waiting = None
        self.enemy_hint,self.wolf_hint = _Hint(),_Hint()
        if self.model:
            self.model.reset()
        self.last_id = None

    def identify(self,p):
        if not self.model:
            return None
        import numpy as np
        from .action_group_features import CHANNELS
        # The compact HUD geometry cannot reconstruct the body and colour channels.
        # A missing or skipped frame cuts the display history, just as in MotionCue.
        raw = p.get("motion_sample")
        try:
            if raw is None:
                self.model.reset()
                self.label = None
                return None
            if not isinstance(raw,bytes) or len(raw) != CHANNELS*np.dtype(np.float32).itemsize:
                raise ValueError("显示框动作特征长度与当前学生不符。")
            stable = self.model.observe(p,np.frombuffer(raw,dtype=np.float32),True)["stable"]
            return self.labels.get(stable) if self.labels else stable
        except Exception as exc:
            # Never lose the live defense and receipt display to an optional classifier.
            self.model_error = f"第 {p['frame']} 帧 {type(exc).__name__} {exc}"
            self.model = self.label = None
            return None

    def show(self,p):
        view = self._present(p)
        if "guard_owner" not in p:
            return view
        # Keep the narrow opponent field free for the actual name and round.
        from dataclasses import replace
        if p["guard_owner"] == "observe":
            return replace(view, wolf="仅观察", key="", recent="特殊任务 · 不发送按键，不更新实战库")
        name = "专属防御" if p["guard_owner"]=="specialist" else "共享防御"
        if p.get("form"):
            name += f" · 形态 {p['form']}"
        tip = {"missing_observation":"缺少画面，暂停防御",
               "no_lock_or_geometry":"缺少锁定与坐标，暂停防御"}.get(p.get("guard_abstention"))
        note = tip if tip and view.mode not in ("已暂停","输入失败") else view.recent
        return replace(view, recent=f"{name}　{note}")

    def _present(self,p):
        now = p["source_ns"]
        mode = mode_of(p)
        owner = (tuple(p[k] for k in KEY),p["authorization"],mode)
        if self.previous:
            previous,ts,i = self.previous
            if owner!=previous or not 0<now-ts<=100*MS or not 0<p["frame"]-i<=3:
                self.reset()
        self.previous = (owner,now,p["frame"])
        self.last_id = self.identify(p)
        # The decision itself has priority over independently displayed
        # recognition, including silence after a discontinuity or loss of lock.
        if "choice_id" in p:
            self.last_id = p["choice_id"]
            self.label = None
        if self.last_id:
            self.label = now,self.last_id
        elif self.label and (now-self.label[0]>150*MS or (not p["visual"] and not p["duplicate"])):
            self.label = None
        enemy,tag,alert = enemy_signal(p)
        if alert and enemy in ("攻击逼近","疑似来袭"):
            self.warning = now,enemy
        elif p["pressure"] in ("possible","enemy_deflect","yield") or p["counter"] or tag or alert:
            self.warning = None
        elif self.warning and now-self.warning[0]<=145*MS:
            enemy,alert = self.warning[1],True
        if p["peril"] or (p["counter"] and p["phase"] in ("confirmed","ready")):
            self.cue = now,enemy,tag,alert
        elif self.cue:
            if (now-self.cue[0]>280*MS or p["pressure"] in ("possible","enemy_deflect","yield")
                    or p["pending"] or p["suggest"]):
                self.cue = None
            elif not alert or enemy==self.cue[1]:
                _,enemy,tag,alert = self.cue
        if alert or self.cue or tag:
            self.enemy_hint.update(now,None)
        else:
            enemy = self.enemy_hint.update(now,enemy)
        if self.label and not tag and enemy!="危招":
            tag = "动作 "+self.label[1]
            if enemy in ("未识别","未见明显攻势"):
                enemy,tag = "动作 "+self.label[1],""
        if mode in ("已暂停","输入失败"):
            self.recent = None
            wolf = "暂停操作" if mode=="已暂停" else "操作中断"
            note = {"cursor_outside":"请将鼠标移入游戏窗口","hud_hidden":"等待战斗界面",
                    "already_pressed":"请先松开手动按键","modifier_pressed":"请先松开修饰键",
                    "stale_frame":"等待新画面","busy":"其他按键尚未松开"}.get(p["blocked"])
            if mode=="输入失败":
                note = "请检查按键记录"
            if p.get("auto_foreground"):
                note = note or "确认前台交战后自动恢复"
            return Panel(p["episode"],mode,enemy,tag,wolf,"",note or "等待前台战斗确认",alert,
                         p.get("sent_presses"))
        if mode=="模拟" and "blocked" in (p["guard_result"],p["result"]):
            self.recent = None
            return Panel(p["episode"],mode,enemy,tag,"等待新画面","","仅显示建议，不发送按键",alert)
        wolf,key = wolf_signal(p)
        if wolf in PASSIVE:
            if self.waiting is not None and now-self.waiting<160*MS:
                wolf,key = "主动等待",""
            else:
                shown = self.wolf_hint.update(now,wolf)
                if shown != wolf:
                    key = ""
                wolf = shown
        else:
            self.wolf_hint.update(now,None)
            self.waiting = now if wolf=="主动等待" else None
        if p["guard_result"] in ("sent","simulated") and p["request"]=="press":
            self.recent = now,wolf,key,p["guard_result"]
        elif p["result"] in ("sent","simulated") and p["action"]:
            self.recent = now,wolf,key,p["result"]
        if self.recent and now-self.recent[0]<=1600*MS:
            _,last,button,result = self.recent
            prefix = "最近模拟" if result=="simulated" else "最近已发"
            recent = f"{prefix}   {last}  ·  {button}"
        elif self.recent and mode!="模拟":
            recent = f"距上次按键约 {(now-self.recent[0])/(1000*MS):.1f} 秒"
        else:
            recent = "仅显示建议，不发送按键" if mode=="模拟" else "近期无按键记录"
        return Panel(p["episode"],mode,enemy,tag,wolf,key,recent,alert,p.get("sent_presses"))
