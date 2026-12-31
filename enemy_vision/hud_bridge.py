"""One-way, bounded telemetry from the recorder to an optional Windows HUD."""
from array import array
import multiprocessing as mp
from queue import Empty, Full
import signal
from time import perf_counter_ns

from .battle_hud import STALE_NS, Panel, Presenter, snapshot
from .capture_health import HINT_CODES, HINTS

CAPACITY = 12
# One writer per counter. Nothing in this channel is read by the policy.
STOP, READY, CLASSES, PROCESSED, DRAWN, STALE, FAILED, HINT, EPISODE = range(9)


def waiting_panel(status):
    title, hint = HINTS[HINT_CODES[status[HINT]]]
    return Panel(status[EPISODE], "等待采集", title, "", "等待新数据", "", hint)


def display_model(group_model):
    if group_model:
        from .motion_policy import open_model
        path,digest,labels = group_model
        return open_model(path,digest,None,labels=labels).model
    return None


def _note(buffer, message):
    """One writer, read by the parent only after the popup has stopped."""
    if buffer is not None:
        buffer.value = message.encode("utf-8",errors="replace")[:len(buffer)-1]


def worker(hwnd,side,queue,status,group_model=None,opponent=None,error=None,recognition=None):
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    parent = mp.parent_process()
    popup = None
    frame = None
    try:
        from .hud_window import Popup, render
        popup = Popup(opponent=opponent)
        # Load fonts and initialize GDI while the popup is still hidden.
        popup.paint(render(waiting_panel(status)),0,0)
        try:
            model = display_model(group_model)
            status[CLASSES] = len(model.classes)-1 if model is not None else 0
        except Exception as exc:
            _note(recognition,f"{type(exc).__name__} {exc}")
            print(f"动作编号暂不可用，显示框仍会显示交锋信号。{exc}",flush=True)
            model = None
        presenter = Presenter(model, labels=group_model[2] if group_model else None)
        latest = view = None
        painted = 0
        status[READY] = 1
        while not status[STOP] and parent.is_alive() and popup.pump():
            try:
                first = queue.get(timeout=.012)
            except Empty:
                first = None
            if first:
                batch = [first]
                for _ in range(CAPACITY-1):
                    try:
                        batch.append(queue.get_nowait())
                    except Empty:
                        break
                for p in batch:
                    frame = p["frame"]
                    latest = p["source_ns"]
                    if perf_counter_ns()-latest>STALE_NS:
                        status[STALE] += 1
                        presenter.reset()
                        view = None
                        continue
                    view = presenter.show(p)
                    if presenter.model_error and status[CLASSES]:
                        _note(recognition,presenter.model_error)
                        status[CLASSES] = 0
                        print(f"显示框已停止独立识别动作，继续显示操作记录。{presenter.model_error}",flush=True)
                    status[PROCESSED] += 1
            now = perf_counter_ns()
            focused = hwnd and popup.foreground()==hwnd
            if not focused or latest is None or now-latest>STALE_NS:
                if view is not None:
                    presenter.reset()
                    latest = view = None
                if not focused:
                    popup.hide()
                elif not status[STOP]:
                    # Replace expired advice immediately, even if WGC never
                    # supplied the first frame. Never reshow the last move.
                    popup.display(hwnd,side,waiting_panel(status))
            elif now-painted>=15_000_000 and not status[STOP]:
                if popup.display(hwnd,side,view):
                    status[DRAWN] += 1
                painted = now
    except Exception as exc:
        import traceback
        location = f"第 {frame} 帧" if frame is not None else "等待首帧"
        _note(error,f"{location} {type(exc).__name__} {exc}\n{traceback.format_exc()}")
        status[FAILED] = 1
        print(f"战斗显示框已退出，采集和按键控制不受影响。{exc}",flush=True)
    finally:
        if popup:
            popup.close()


class Channel:
    def __init__(self,hwnd,side,*,group_model=None,opponent=None):
        if side not in ("left","right"):
            raise ValueError("显示位置应选 left 或 right。")
        self.side = side
        self.times = array("Q")
        self.dropped = self.invalid = 0
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue(maxsize=CAPACITY)
        self.status = ctx.RawArray("i",9)
        self.error = ctx.RawArray("c",4096)
        self.recognition = ctx.RawArray("c",1024)
        args = (int(hwnd),side,self.queue,self.status,group_model,opponent,self.error,self.recognition)
        self.process = ctx.Process(target=worker,args=args,
                                   name="battle-hud",daemon=True)
        try:
            self.process.start()
            self.queue.put_nowait(None)  # Start the feeder before WGC starts.
        except BaseException:
            self.status[STOP] = 1
            self.queue.close()
            raise

    def waiting(self,reason,episode):
        self.status[EPISODE] = episode
        self.status[HINT] = HINT_CODES.index(reason if reason in HINTS else "waiting")

    def publish(self,stamp,control):
        """Never wait for the display process, even if it has stopped responding."""
        if self.status[FAILED] or self.status[STOP]:
            return
        start = perf_counter_ns()
        try:
            self.queue.put_nowait(snapshot(stamp,control))
        except Full:
            self.dropped += 1
        except Exception:
            # A bad observation is a missing display frame, not a control failure.
            self.invalid += 1
        self.times.append(perf_counter_ns()-start)

    def close(self):
        from .guard_latency import distribution
        self.status[STOP] = 1
        self.queue.cancel_join_thread()
        self.queue.close()
        self.process.join(timeout=1.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=.5)
        result = dict(side=self.side,ready=bool(self.status[READY]),failed=bool(self.status[FAILED]),
                    exitcode=self.process.exitcode,classes=self.status[CLASSES],
                    processed=self.status[PROCESSED],painted=self.status[DRAWN],
                    stale=self.status[STALE],dropped=self.dropped,invalid=self.invalid,
                    publish_cost=distribution(self.times))
        if self.process.exitcode != 0:
            result.update(failed=True,error=f"显示框进程异常退出，退出码 {self.process.exitcode}。")
        for field, buffer in (("error",self.error),("recognition_error",self.recognition)):
            if buffer.value:
                result[field] = buffer.value.decode("utf-8",errors="replace")
        return result
