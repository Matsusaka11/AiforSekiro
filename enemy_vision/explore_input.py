"""Exploration controls scoped to the verified game window and fresh combat frames."""
import errno

from .arena import MOVES
from .guard_control import FRAME_LIMIT
from .guard_input import WindowsGuard, InterlockChanged, _Input, _Keyboard, _Mouse, _MODIFIERS
from .position_pairs import past_sample
from .recording import identity


BUTTONS = {"attack": ("left",), "thrust": ("left",), "step": ("space",), "jump": ("W", "shift"),
           "relock": ("U",), "rise": ("space",)}
VK = {"left": 1, "space": 0x20, "shift": 0xA0, **{k: ord(k) for k in "WASDU"}}


def buttons(action, move):
    if action == "escape" and move in MOVES:
        # Direction first, then a short Space tap. The controller unwinds in reverse.
        return (*move, "space")
    if action in BUTTONS and move is None:
        return BUTTONS[action]
    if ((action == "circle" and move in ("A", "D")) or (action == "approach" and move == "W")):
        return tuple(move)
    raise ValueError("未知的探索操作或方向。")


class WindowsExplorer(WindowsGuard):
    def __init__(self, window, reader):
        self._candidate = None
        super().__init__(window, reader)
        self.owned = set()
        self.events = {}
        for name, vk in VK.items():
            if name == "left":
                self.events[name] = (_Input(type=0, mi=_Mouse(dwFlags=0x0004)),
                                     _Input(type=0, mi=_Mouse(dwFlags=0x0002)))
                continue
            scan = self._user.MapVirtualKeyW(vk, 0)
            if not 0 < scan < 0x80:
                raise OSError(f"无法取得 {name} 键的扫描码。")
            self.events[name] = tuple(_Input(type=1, ki=_Keyboard(wScan=scan, dwFlags=flags))
                                      for flags in (0x000A, 0x0008))

    def disarm(self, reason="interrupted"):
        self._candidate = None
        super().disarm(reason)

    def confirm_frame(self, stamp, recent):
        """Called under the control lock only after the current frame passes all interlocks."""
        previous, self._candidate = self._candidate, None
        if self.armed or self.owned or not recent:
            return False
        # Identical causal cutoff and coordinate checks to the live geometry module.
        _, sample = past_sample(stamp, recent, None)
        if not sample:
            return False
        track, source, tick = identity(stamp), stamp["source_ns"], sample["state_tick"]
        if (previous is None or previous[0] != track or not 0 < source - previous[1] < FRAME_LIMIT
                or tick <= previous[2]):
            self._candidate = track, source, tick
            return False
        self.armed = True
        self.generation += 1
        self.transition = "foreground_ready"
        return True

    def _modified(self):
        if "shift" not in self.owned:
            return super()._modified()
        # Only our own left Shift for the forward jump is exempt.
        return self._pressed(0xA1) or any(self._pressed(vk) for vk in _MODIFIERS[1:])

    def _interlock(self, held):
        if self._pressed(0x1B) or any(name not in self.owned and self._pressed(vk)
                                     for name, vk in VK.items()):
            return "already_pressed"
        return super()._interlock(held)

    def send_extra(self, key, down):
        if type(down) is not bool or key not in self.events or (key in self.owned) == down:
            raise ValueError("探索按键状态不一致。")
        if down:
            reason = self.blocked_reason(False)
            if reason or not self.armed:
                raise InterlockChanged(errno.EACCES, reason or "paused")
        self._issue(self.events[key][int(down)])
        if down:
            self.sent_presses += 1
            self.owned.add(key)
        else:
            self.owned.remove(key)
