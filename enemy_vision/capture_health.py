"""Low-rate, one-way diagnostics. No input, policy decisions or frame storage."""

from .guard_control import FRAME_LIMIT, MS
from .guard_input import WAITING_FOREGROUND
from .position_pairs import MAX_ARRIVAL_NS
from .game_window import NS


# Safe to display while the game is in front but the last real decision has expired.
# No past move, button, target or authorization is copied into these messages.
HINTS = {
    "waiting": ("等待画面", "已连接游戏，正在等待有效画面"),
    "no_signal": ("未收到画面", "请检查窗口模式和显卡负载"),
    "late": ("画面延迟过高", "请降低显卡负载，等待画面恢复"),
    "paused_tick": ("游戏已暂停", "请退出暂停菜单，恢复交战"),
    "focus_lost": ("游戏不在前台", "请切回《只狼》窗口"),
    "menu_or_hidden_hud": ("未见战斗界面", "请退出菜单，保持双方血条可见"),
    "client_geometry": ("窗口尺寸异常", "请使用 16:9 窗口模式"),
    "no_state": ("等待战斗坐标", "请确认已进入所选敌人的再战"),
    "pairing": ("等待稳定画面", "正在核对画面和坐标的时间"),
    "duplicate_image": ("画面没有更新", "请确认游戏正在运行，画面能正常变化"),
    "slow_writer": ("处理画面过慢", "请检查磁盘空间和系统负载"),
}
HINT_CODES = tuple(HINTS)
NO_SIGNAL_NS = NS


def waiting_hint(reason):
    if reason=="ambiguous_target":
        return "存在多个候选角色，暂不操作或选择经验库"
    if reason=="confirming_boss":
        return "等待下一次世界更新确认对手"
    if reason=="different_boss":
        return "当前敌人与启动时选择的再战不符，已暂停"
    if reason in ("no_foreground_game", "focus_lost"):
        return HINTS["focus_lost"][1]
    if reason in ("no_unique_gauge", "character_absent", "inactive_character"):
        return "请等到敌人的血条出现"
    return HINTS["no_state"][1]


def empty_message(failures, health):
    if failures.get("stale_frame"):
        return (f"没有有效画面。{failures['stale_frame']} 帧到达时已超过 {MAX_ARRIVAL_NS//MS} 毫秒，"
                "已丢弃。请降低显卡负载，保持游戏在前台再试。")
    hint = HINTS.get(health.get("last_status"))
    if hint:
        return f"没有有效画面。{hint[0]}。{hint[1]}。"
    return f"没有有效画面。请检查游戏是否在前台、使用 16:9 窗口并显示战斗界面。{dict(failures)}"


class CaptureHealth:
    """WGC writes arrival data, the writer reports progress, the stop monitor reads it."""

    def __init__(self):
        self.arrivals = self.over_limit = 0
        self.arrival_ns = self.age_ns = self.max_age_ns = None
        self.last_reject = self.last_sample_issue = None
        self.last_frame_ns = self.last_timely_ns = self.last_block = None
        self.timely = 0
        self.state = self.candidate = None
        self.since = self.last_notice = 0

    def arrived(self, now, age):
        # Include stale WGC buffers, before the 100 ms filter. Clock lead is
        # permitted by WGC and does not imply negative processing time.
        self.arrivals += 1
        self.age_ns = max(0, age)
        self.max_age_ns = max(self.max_age_ns or 0, self.age_ns)
        self.over_limit += int(age > FRAME_LIMIT)
        self.arrival_ns = now

    def processed(self, event):
        now = event["decision_ns"]
        self.last_block = event["reason"]
        self.last_frame_ns = now
        if (event["kind"] == "decision" and now - event["source_ns"] <= FRAME_LIMIT
                and self.last_block not in ("stale_frame", "inactive_track")):
            self.last_timely_ns = now
            self.timely += 1

    def reason(self, now, active):
        if not active:
            if self.last_sample_issue is None and self.last_reject in HINTS:
                return self.last_reject
            return self.last_sample_issue if self.last_sample_issue in HINTS else "no_state"
        if self.last_timely_ns is not None and now - self.last_timely_ns < NS // 2:
            return "ready"
        if self.arrival_ns is None or now - self.arrival_ns >= NO_SIGNAL_NS:
            return "no_signal"
        if self.age_ns > FRAME_LIMIT:
            return "late"
        if self.last_frame_ns is not None and now - self.last_frame_ns < NS // 2:
            if self.last_block == "duplicate_image":
                return "duplicate_image"
            return "slow_writer"
        if self.last_reject in ("menu_or_hidden_hud", "client_geometry", "focus_lost"):
            return self.last_reject
        if self.last_reject == "image_backlog":
            return "slow_writer"
        return "pairing"

    def update(self, now, pipe, writer):
        """Runs only on the monitor thread. Never print from WGC or the input watchdog."""
        reason = self.reason(now, pipe.active.is_set())
        if reason != self.candidate:
            self.candidate, self.since = reason, now
        if reason != "ready" and now - self.since < NS // 2:
            return
        if writer.hud is not None:
            writer.hud.waiting(reason, pipe.track.episode)
        if self.state == reason and (reason == "ready" or now - self.last_notice < 12 * NS):
            return
        self.state, self.last_notice = reason, now
        if reason == "ready":
            control = writer.control
            hint = ""
            if control and control.backend.live and not control.backend.armed and self.last_block == WAITING_FOREGROUND:
                hint = " 松开手动操作键后，等待前台战斗确认。"
            message = "已收到有效战斗画面。" + hint
        else:
            title, hint = HINTS[reason]
            message = f"{title}。{hint}。"
            if reason == "late":
                message += (f"最近一帧到达耗时 {self.age_ns/MS:.0f} 毫秒，"
                            f"操作时限为 {FRAME_LIMIT//MS} 毫秒。")
            elif reason == "no_signal" and self.over_limit:
                message += f"之前有 {self.over_limit} 帧到达时已超出操作时限。"
            message += f" 已存 {writer.frames} 帧、{writer.samples} 条坐标。"
        try:
            print(f"[采集] {message}", flush=True)
        except (OSError, UnicodeError):
            pass
        return dict(at_ns=now, frames=writer.frames, samples=writer.samples, **self.summary())

    def summary(self):
        return dict(active_wgc_arrivals=self.arrivals, over_control_limit=self.over_limit,
                    control_limit_ms=FRAME_LIMIT//MS, arrival_limit_ms=MAX_ARRIVAL_NS//MS,
                    last_arrival_ms=None if self.age_ns is None else round(self.age_ns/MS, 2),
                    max_arrival_ms=None if self.max_age_ns is None else round(self.max_age_ns/MS, 2),
                    decisions_within_limit=self.timely, last_status=self.state)
