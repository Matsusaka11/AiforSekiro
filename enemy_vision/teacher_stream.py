"""Independent position sampling, HWND frame delivery, and bounded disk output."""

from collections import Counter, deque
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from queue import Empty, Full, Queue
import shutil
import stat
import sys
from threading import BoundedSemaphore, Event, Thread
import time
from uuid import uuid4
import zlib

import cv2

from .capture_health import CaptureHealth, empty_message
from .combat_filter import combat_visible
from .practice import REFILL, transition
from .sekiro106 import NoState
from .state_features import MAX_SAMPLE_GAP_NS, MotionTracker, StateQuality
from .game_window import FPS, NS
from .wgc import WindowSource


SAMPLE_HZ = 240
POLL_NS = NS // SAMPLE_HZ
MAX_WIDTH = 960
MAX_PENDING_IMAGES = 5
STALL_NS = 3 * NS // FPS
GUARD_ACTIVE = "guard-live.active"
FOREGROUND_ACTIVE = ".explore-foreground.active"
STOP_FILE = "STOP"
MIN_FREE_BYTES = 1024**3


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@contextmanager
def _exclusive_windows_file(path, *, retire_marker=False):
    """Open an existing file with no sharing. Keep the same handle through disposal."""
    import ctypes as ct
    from ctypes import wintypes as wt
    import msvcrt
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    read = kernel.CreateFileW
    read.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE)
    read.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = (wt.HANDLE,)
    # GENERIC_READ, optionally DELETE and FILE_FLAG_OPEN_REPARSE_POINT.
    access = 0x80010000 if retire_marker else 0x80000000
    flags = 0x00200000 if retire_marker else 0x80
    handle = read(str(path), access, 0, None, 3, flags, None)
    if handle is None or handle == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    try:
        yield fd
        if retire_marker:
            # FileDispositionInfo removes this specific file on close. Never unlink
            # the path after releasing it: a different controller may own it by then.
            dispose = kernel.SetFileInformationByHandle
            dispose.argtypes = (wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD)
            dispose.restype = wt.BOOL
            delete = wt.BOOLEAN(True)
            if not dispose(handle, 4, ct.byref(delete), ct.sizeof(delete)):
                raise ct.WinError(ct.get_last_error())
    finally:
        os.close(fd)  # open_osfhandle transferred ownership to the descriptor.


def closed_journal(folder):
    """Only an exclusive read proves the recorder no longer holds its journal."""
    path = folder/"teacher/actions.jsonl"
    if sys.platform != "win32" or not path.is_file():
        return False
    try:
        with _exclusive_windows_file(path):
            return True
    except OSError:
        return False


def _retire_idle_foreground_marker(marker):
    """Return true only if the marker is gone or we proved it has no owner."""
    if sys.platform != "win32":
        return False
    try:
        with _exclusive_windows_file(marker, retire_marker=True) as fd:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError(f"前台标记不是独立的普通文件，已保留：{marker}")
            # A new session creates an empty marker. Each stop appends one ASCII 1.
            while block := os.read(fd, 4096):
                if block.strip(b"1"):
                    raise ValueError(f"前台标记内容异常，已保留：{marker}")
    except FileNotFoundError:
        return True
    except OSError as exc:
        if getattr(exc, "winerror", None) == 32:  # ERROR_SHARING_VIOLATION
            return False
        raise
    return True


def _claim_foreground_marker(marker, flags):
    try:
        return os.open(marker, flags)
    except FileExistsError:
        if not _retire_idle_foreground_marker(marker):
            raise
    # Someone else may have acquired it while we recovered the abandoned file.
    return os.open(marker, flags)


def _live_folders(root):
    return [p.parent for p in root.glob(f"run-*/{GUARD_ACTIVE}")
            if p.is_file() and not (p.parent / "session.json").exists()
            and not closed_journal(p.parent)]


_review_owner = ContextVar("review_owner",default=None)


class _StopSignal:
    """Keep one exclusive, stoppable session across reviews and subsequent fights."""
    def __init__(self,root,handle):
        self.root = root
        self.handle = handle

    def __call__(self):
        return os.fstat(self.handle).st_size!=0

    @contextmanager
    def reviewing(self):
        # Only the owner, after record() has released input and joined its
        # workers, may fit a specialist or run the existing retention policy.
        token = _review_owner.set(self.root.resolve())
        try:
            yield
        finally:
            _review_owner.reset(token)


def busy_for_maintenance(root):
    return ((os.path.lexists(root/FOREGROUND_ACTIVE) and _review_owner.get()!=root.resolve())
            or bool(_live_folders(root)))


@contextmanager
def foreground_session(root):
    """Single owner, including the wait before the first recording exists.

    Normally O_TEMPORARY removes the marker on close. Recover a leftover
    only after Windows grants exclusive access, then compete for a new one.
    """
    root.mkdir(parents=True, exist_ok=True)
    marker = root / FOREGROUND_ACTIVE
    temporary = getattr(os, "O_TEMPORARY", 0)
    for attempt in range(2):
        try:
            handle = _claim_foreground_marker(marker, os.O_CREAT | os.O_EXCL | os.O_RDWR | temporary)
            break
        except FileExistsError as exc:
            raise ValueError("已有前台探索占用标记，可能正在等待、录制或复盘。请先结束原场次。") from exc
        except PermissionError as exc:
            # Windows can briefly deny both creation and inspection while a
            # peer closes a delete-pending file. Retry only at startup.
            if attempt or sys.platform != "win32":
                raise ValueError(f"无法访问前台标记，请检查目录权限。{marker}（{exc}）") from exc
            time.sleep(.01)
    try:
        if _live_folders(root):
            raise ValueError("已有持续录制在运行，请先结束原场次。")
        yield _StopSignal(root,handle)
    finally:
        os.close(handle)
        if not temporary:
            marker.unlink(missing_ok=True)


def request_guard_stop(root):
    """Address just one live collector. A request never carries over to a new run."""
    active = _live_folders(root)
    if not active:
        marker = root / FOREGROUND_ACTIVE
        try:
            if _retire_idle_foreground_marker(marker):
                raise FileNotFoundError(marker)
            flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_TEMPORARY", 0)
            handle = os.open(marker, flags)
        except FileNotFoundError as exc:
            raise ValueError("当前没有正在录制的不限时场次或等待中的前台探索。") from exc
        except PermissionError as exc:
            raise ValueError(f"无法访问前台标记，未发送停止请求。{marker}（{exc}）") from exc
        with os.fdopen(handle, "ab") as signal:
            signal.write(b"1")
        return None
    if len(active) != 1:
        raise ValueError("检测到多份录制标记，请在目标采集窗口按 Ctrl+C，未停止任何场次。")
    (active[0] / STOP_FILE).touch()
    return active[0]


def _watch_recording(output, pipe, continuous, writer=None, stop_requested=None):
    """Keep filesystem polling off the input watchdog and capture threads."""
    marker = output / GUARD_ACTIVE
    if continuous:
        marker.write_text(pipe.track.run_id, encoding="ascii")
    try:
        while not pipe.stop.is_set():
            if (output / STOP_FILE).is_file() or (stop_requested and stop_requested()):
                pipe.finish_reason = "stop_file"
                return
            if shutil.disk_usage(output).free < MIN_FREE_BYTES:
                pipe.finish_reason = "low_disk"
                return
            if writer is not None:
                notice = pipe.health.update(time.perf_counter_ns(), pipe, writer)
                if notice:
                    # Preserve the reason even if the terminal is closed before session.json.
                    try:
                        with (output / "teacher/capture-status.jsonl").open("a", encoding="utf-8") as log:
                            log.write(_json(notice) + "\n")
                    except OSError:
                        pass
            pipe.stop.wait(.25)
    finally:
        if continuous:
            marker.unlink(missing_ok=True)


def read_state(reader, clock):
    """Retry a torn read once, without charging the retry to the new snapshot."""
    for attempt in range(2):
        start = clock()
        try:
            state = reader.sample()
        except NoState as exc:
            if attempt or str(exc) not in ("crossed_tick", "unstable_state"):
                raise
            continue
        end = clock()
        return dict(state, sample_start_ns=start, sample_end_ns=end, sample_ns=end)


def _image(bgr):
    h, w = bgr.shape[:2]
    if w > MAX_WIDTH:
        bgr = cv2.resize(bgr, (MAX_WIDTH, max(1, round(h * MAX_WIDTH / w))),
                         interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OSError("画面编码失败。")
    return encoded.tobytes()


class _Track:
    """Only the sampling thread advances the track, including during frame loss."""

    def __init__(self):
        self.run_id = uuid4().hex
        self.segment = self.episode = 0
        self.previous = self.tick = None
        self.interrupted = True
        self.motion = MotionTracker()
        self.boundary = (0, None)
        self.transitions = Counter()

    def update(self, state):
        now = state["sample_ns"]
        key = state["target_id"], state["state_tick"]
        if key != self.tick:
            self.tick, self.changed = key, now
        elif now - self.changed >= STALL_NS:
            raise NoState("paused_tick")
        last = self.previous
        new_episode = (last is None or state["target_id"] != last["target_id"]
                or state["state_tick"] < last["state_tick"]
                or any(state[f"{side}_max_hp"] == last[f"{side}_max_hp"]
                       and state[f"{side}_hp"] == state[f"{side}_max_hp"] > last[f"{side}_hp"]
                       for side in ("wolf", "enemy")))
        if new_episode:
            self.episode += 1
        if self.interrupted or new_episode or now - last["sample_ns"] > MAX_SAMPLE_GAP_NS:
            reason = transition(last, state, interrupted=self.interrupted)
            self.transitions[reason] += 1
            self.boundary = (self.segment + 1, reason)
            self.segment += 1
            self.start = state["sample_start_ns"]
        self.interrupted = False
        self.previous = state
        return self.motion.update(dict(state, run_id=self.run_id, segment=self.segment,
                                       episode=self.episode, track_start_ns=self.start))


class _Pipe:
    """Producers never wait for JPEG encoding. Bound both image and metadata backlog."""

    def __init__(self):
        self.events = Queue(maxsize=2048)
        self.capacity = BoundedSemaphore(MAX_PENDING_IMAGES)
        self.active, self.reset, self.stop = Event(), Event(), Event()
        self.finish_reason = None
        self.errors = Queue()
        self.track = _Track()
        self.health = CaptureHealth()
        self.camera_counts, self.sampling_counts = Counter(), Counter()
        self.shape = None
        self.last_source = -1
        self.callbacks = 0

    def fail(self, error):
        self.errors.put(error)
        self.stop.set()

    def reject(self, reason):
        self.health.last_reject = reason
        self.camera_counts[reason] += 1
        if reason in ("focus_lost", "client_geometry", "resized", "menu_or_hidden_hud"):
            self.reset.set()

    def submit(self, pixels, source_ns, start_ns, end_ns):
        """Runs on the WGC thread with a detached client-area buffer."""
        if not self.active.is_set() or self.stop.is_set():
            return
        self.callbacks += 1
        if source_ns <= self.last_source:
            self.reject("out_of_order_source")
            return
        self.last_source = source_ns
        if self.shape is not None and pixels.shape != self.shape:
            self.shape = pixels.shape
            self.reject("resized")
            return
        self.shape = pixels.shape
        if not combat_visible(pixels):
            self.reject("menu_or_hidden_hud")
            return
        if not self.capacity.acquire(blocking=False):
            self.reject("image_backlog")
            return
        stamp = dict(backend="wgc", source_ns=source_ns, capture_start_ns=start_ns,
                     capture_end_ns=end_ns, source_width=pixels.shape[1], source_height=pixels.shape[0])
        try:
            self.events.put_nowait(("image", (stamp, pixels)))
            self.health.last_reject = None
        except Full:
            self.capacity.release()
            self.fail(OSError("采集队列已满，磁盘写入速度不足。"))

    def gap(self):
        if not self.track.interrupted:
            self.active.clear()
            self.track.interrupted = True
            self.events.put_nowait(("gap", None))

    def tracking(self, segment):
        return (self.finish_reason is None and self.active.is_set() and not self.stop.is_set()
                and not self.reset.is_set() and segment == self.track.boundary[0])

    def refill_after(self, segment):
        current, reason = self.track.boundary
        if reason == REFILL and current == segment + 1 and self.tracking(current):
            return current
        return None

    def poll(self, reader):
        due = time.perf_counter_ns()
        routed = getattr(reader,"auto_route",False) is True
        leaving = None
        while not self.stop.is_set():
            if self.reset.is_set():
                self.reset.clear()
                self.gap()
            try:
                state = self.track.update(read_state(reader, time.perf_counter_ns))
                leaving = None
                self.events.put_nowait(("state", state))
                self.health.last_sample_issue = None
                self.active.set()
            except NoState as exc:
                reason = str(exc)
                self.sampling_counts[reason] += 1
                if reason not in ("unstable_state", "crossed_tick"):
                    self.health.last_sample_issue = reason
                    self.gap()
                # Stop input on the very first gap. Do not end a recording for
                # missing gauges, phase changes, one torn read or alt-tab.
                if routed and reason in ("outside_reflection","different_boss"):
                    now = time.perf_counter_ns()
                    if leaving is None:
                        leaving = now
                    elif now-leaving >= NS//2:
                        if self.finish_reason is None:
                            self.finish_reason = "boss_change"
                        return
                else:
                    leaving = None
                if reason == "focus_lost":
                    time.sleep(.02)
            now = time.perf_counter_ns()
            due += POLL_NS
            if due <= now:
                # Skip missed deadlines instead of producing a burst of stale reads.
                due += ((now - due) // POLL_NS + 1) * POLL_NS
            time.sleep((due - now) / NS)


class _Writer:
    """Use independent observations around the frame only to verify track continuity."""

    def __init__(self, output, pipe, *, control=None):
        self.output, self.pipe = output, pipe
        self.control = control
        self.hud = None
        self.shadow = None
        self.recent = deque(maxlen=96)
        self.pending = deque()
        self.origin = self.previous_image = None
        self.last_frame = -1
        self.frames = self.samples = self.duplicates = 0
        self.counts = Counter()
        self.quality = StateQuality()

    def _save(self, stamp, pixels, frames):
        source = stamp["source_ns"]
        left = min(source, stamp["capture_start_ns"])
        right = max(source, stamp["capture_end_ns"])
        before = next((r for r in reversed(self.recent) if r["sample_ns"] <= left), None)
        after = next((r for r in self.recent if r["sample_start_ns"] >= right), None)
        if (before is None or after is None or before["segment"] != after["segment"]
                or left - before["sample_ns"] > MAX_SAMPLE_GAP_NS
                or after["sample_start_ns"] - right > MAX_SAMPLE_GAP_NS):
            self.counts["no_stable_track"] += 1
            return
        if self.origin is None:
            self.origin = source
        frame = ((source - self.origin) * FPS + NS // 2) // NS
        if frame <= self.last_frame:
            self.counts["same_time_slot"] += 1
            return
        meta = {key: before[key] for key in ("run_id", "segment", "episode", "target_id", "track_start_ns")}
        if self.control is not None and self.control.backend.live:
            # The sampler has now confirmed both sides of this HUD-visible
            # frame. Only an idle watchdog may use it as a liveness signal.
            self.control.preparing(dict(stamp, **meta, frame=frame))
        if self.control is not None:
            stamp = dict(stamp, track_ready_ns=after["sample_ns"], encode_start_ns=time.perf_counter_ns())
        data = _image(pixels)
        if self.control is not None:
            stamp["encode_end_ns"] = time.perf_counter_ns()
        fingerprint = (before["segment"], zlib.crc32(data))
        repeated = fingerprint == self.previous_image
        filename = f"{frame:08}.jpg"
        with (self.output / "student" / filename).open("xb") as image:
            image.write(data)
        if self.control is not None:
            from .guard_control import decode
            stamp["image_saved_ns"] = time.perf_counter_ns()
            decoded = decode(data)
            stamp["decode_end_ns"] = time.perf_counter_ns()
        saved = dict(stamp, **meta, frame=frame, image=filename, duplicate_image=repeated)
        frames.write(_json(saved) + "\n")
        self.previous_image, self.last_frame = fingerprint, frame
        self.frames += 1
        self.duplicates += int(repeated)
        if self.control is not None:
            frames.flush()
            self.control.observe(saved, decoded, self.recent)
            if self.hud is not None:
                self.hud.publish(saved,self.control)
            if self.pipe is not None:
                self.pipe.health.processed(self.control.decision)
            # Both controllers have finished. The observer gets no backend, policy or teacher.
            if self.shadow is not None:
                self.shadow.observe(saved, self.control.decision, self.control.policy.current)

    def _drain(self, frames, *, closing=False):
        while self.pending:
            stamp, pixels = self.pending[0]
            right = max(stamp["source_ns"], stamp["capture_end_ns"])
            ready = self.recent and self.recent[-1]["sample_start_ns"] >= right
            if not ready and not closing:
                return
            self.pending.popleft()
            try:
                self._save(stamp, pixels, frames)
            finally:
                self.pipe.capacity.release()

    def run(self):
        folder = self.output / "teacher"
        with (folder / "positions.jsonl").open("x", encoding="utf-8") as positions, \
                (folder / "frames.jsonl").open("x", encoding="utf-8") as frames:
            while True:
                kind, data = self.pipe.events.get()
                if kind == "end":
                    self._drain(frames, closing=True)
                    break
                if kind == "gap":
                    self._drain(frames, closing=True)
                    self.recent.clear()
                elif kind == "state":
                    self.recent.append(data)
                    positions.write(_json(data) + "\n")
                    self.quality.observe(data)
                    self.samples += 1
                    if self.samples % SAMPLE_HZ == 0:
                        positions.flush()
                        frames.flush()
                elif kind == "image":
                    self.pending.append(data)
                self._drain(frames)


def record(window, reader, output, *, seconds, reflection, routing, boss, learning, stop_requested,
           speed=None, source_factory=WindowSource, peril_memory=None, hud=None, auto_escape=True,
           motion_learning=None, wall_plan=None):
    """Run the collector. Zero seconds means no deadline, not an immediate stop."""
    from . import encounters
    if boss not in encounters.PRIMARY or reader.boss != boss:
        raise ValueError("采集器和实战选择的敌人不一致。")
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("采集秒数必须为非负有限数，0 表示不限时。")
    from .reflection_guard import validate_profile, validate_selection
    binding = reflection["binding"]
    validate_profile(reflection, boss, binding)
    if reflection["mode"]=="specialist" and reflection["controller"]["scope"]["speed"]!=speed:
        raise ValueError("专属防御与本场游戏倍率不符。")
    if (not routing or routing.get("mode") != "auto" or routing.get("reflection") != reflection
            or any(routing.get(k) != reflection[k] for k in ("boss", "map_id", "first_target"))
            or routing.get("specialist") is not bool(motion_learning) or learning is None
            or not callable(stop_requested)):
        raise ValueError("共享防御需要已确认的再战身份、开场经验和停止信号。")
    validate_selection(routing,reflection)
    if hud not in (None, "left", "right") or wall_plan and wall_plan["boss"] != boss:
        raise ValueError("场地或显示框配置不符。")
    auto_foreground = practice_loop = binding == "right-mouse"
    if output.exists():
        raise FileExistsError(f"采集目录已存在，请使用新目录 {output}")
    camera = source_factory(window, reader.hwnd)
    output.mkdir(parents=True, exist_ok=False)
    (output / "student").mkdir()
    (output / "teacher").mkdir()
    pipe = _Pipe()
    from .explore_guard import ExploreGuard

    def notify(armed, reason):
        if armed:
            print("前台战斗已确认，自动防御与探索已开启。切出游戏会停手。", flush=True)
        elif reason != "shutdown":
            print(f"自动防御与探索已暂停（{reason}）。回到前台并确认交战后自动恢复。", flush=True)

    backend = None
    if auto_foreground:
        from .explore_input import WindowsExplorer
        backend = WindowsExplorer(window, reader)
    control = ExploreGuard(output / "teacher/actions.jsonl", reflection=reflection,
                           guard_uid=pipe.track.run_id,
                           backend=backend, active=pipe.tracking, notify=notify,
                           refill_after=pipe.refill_after if practice_loop else None,
                           learning=learning, target=encounters.PRIMARY[boss],
                           auto_escape=auto_escape, wall_plan=wall_plan,
                           motion_learning=motion_learning, peril_memory=peril_memory)
    writer = _Writer(output, pipe, control=control)
    from .specialist_guard import open_shadow
    if reflection["mode"]=="shared":
        writer.shadow = open_shadow(output, reflection, speed, pipe.track.run_id)
    hud_stats = None

    def guarded(work, *args):
        try:
            work(*args)
        except Full:
            pipe.fail(OSError("位置记录队列已满，已停止采集。"))
        except BaseException as exc:
            pipe.fail(exc)

    disk = Thread(target=guarded, args=(writer.run,), name="teacher-save")
    sampler = Thread(target=guarded, args=(pipe.poll, reader), name="teacher-position")
    monitor = Thread(target=guarded, args=(_watch_recording, output, pipe, seconds == 0,
                                          writer, stop_requested), name="teacher-stop")
    status = "finished"
    stop_reason = None
    first = time.perf_counter_ns()
    try:
        if hud:
            try:
                from .hud_bridge import Channel
                panel = dict(opponent=encounters.title(boss))
                if motion_learning and motion_learning.get("labels"):
                    from .motion_policy import MODEL_FILE
                    model_info = (output/"teacher"/MODEL_FILE, motion_learning["model"],
                                  motion_learning["labels"])
                    panel["group_model"] = model_info
                writer.hud = Channel(reader.hwnd,hud,**panel)
            except Exception as exc:
                hud_stats = dict(side=hud,failed=True,error=str(exc))
                print(f"战斗显示框启动失败，继续录制。{exc}",flush=True)
        disk.start()
        sampler.start()
        monitor.start()
        camera.start(pipe)
        deadline = first + int(seconds * NS) if seconds else None
        while not pipe.stop.is_set():
            if pipe.finish_reason is not None:
                stop_reason = pipe.finish_reason
                break
            interval = .01
            if deadline is not None:
                remaining = deadline - time.perf_counter_ns()
                if remaining <= 0:
                    stop_reason = "duration"
                    break
                interval = min(interval, remaining / NS)
            control.supervise()
            if control.failures:
                raise OSError("防御输入发送失败，停止本次采集。")
            camera.check()
            pipe.stop.wait(interval)
    except KeyboardInterrupt:
        status = "interrupted"
        stop_reason = "ctrl_c"
    except BaseException as exc:
        pipe.fail(exc)
    finally:
        elapsed = (time.perf_counter_ns() - first) / NS
        # Disarm before closing the camera or draining any queued frames.
        control.supervise(stop=True)
        try:
            camera.close()
        except BaseException as exc:
            pipe.fail(exc)
        # Allow the final image to acquire a trailing position observation.
        pipe.stop.wait(2 * POLL_NS / NS)
        pipe.stop.set()
        if monitor.ident is not None:
            monitor.join()
        if sampler.ident is not None:
            sampler.join()
        sample_duration = (time.perf_counter_ns() - first) / NS
        while disk.is_alive():
            try:
                pipe.events.put(("end", None), timeout=.1)
                break
            except Full:
                continue
        if disk.ident is not None:
            disk.join()
        action_stats = None
        try:
            action_stats = control.close()
            if action_stats["held_at_end"]:
                pipe.fail(OSError("防御键释放失败，请手动松开防御。"))
            elif action_stats["failures"]:
                pipe.fail(OSError("防御输入发送失败，请检查操作记录。"))
        except OSError as exc:
            pipe.fail(exc)
        if writer.hud is not None:
            try:
                hud_stats = writer.hud.close()
            except Exception as exc:
                hud_stats = dict(side=hud,failed=True,error=str(exc))
        try:
            failure = pipe.errors.get_nowait()
        except Empty:
            failure = None
        failures = pipe.camera_counts + pipe.sampling_counts + writer.counts
        if failure is None and not writer.frames and status == "finished" and stop_reason!="boss_change":
            failure = ValueError(empty_message(failures, pipe.health.summary()))
        stats = dict(run_id=pipe.track.run_id, status="error" if failure else status, boss=boss,
                     game="PC 1.06", game_speed=speed, backend="wgc", clock="perf_counter_ns",
                     nominal_fps=FPS, sample_target_hz=SAMPLE_HZ, requested_seconds=seconds,
                     unlimited=seconds == 0, stop_reason="error" if failure else stop_reason,
                     seconds=elapsed, frames=writer.frames, samples=writer.samples,
                     observed_fps=writer.frames / elapsed if elapsed else 0,
                     sampling_seconds=sample_duration,
                     observed_sample_hz=writer.samples / sample_duration if sample_duration else 0,
                     duplicate_images=writer.duplicates, segments=pipe.track.segment,
                     track_transitions=dict(pipe.track.transitions), practice_loop=practice_loop,
                     episodes=pipe.track.episode, camera_callbacks=pipe.callbacks,
                     auto_foreground=auto_foreground,
                     capture_health=dict(pipe.health.summary(), start_ns=first),
                     state_quality=writer.quality.counts,
                     missing_frame_slots=writer.last_frame + 1 - writer.frames,
                     failures=failures)
        stats["routing"] = routing
        if hud_stats is not None:
            stats["battle_hud"] = hud_stats
        if action_stats is not None:
            if writer.shadow is not None:
                action_stats["specialist_guard"] = writer.shadow.finish(output)
            stats["guard_test"] = action_stats
            if action_stats["held_at_end"]:
                failure = OSError("防御键释放失败，请手动松开防御。")
        if failure is not None:
            stats["error"] = str(failure)
        with (output / "session.json").open("x", encoding="utf-8") as log:
            json.dump(stats, log, ensure_ascii=False, indent=2, allow_nan=False)
        if failure is not None:
            raise failure
    return stats
