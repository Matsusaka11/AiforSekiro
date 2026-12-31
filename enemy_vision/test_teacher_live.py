import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, enumerate as threads
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from enemy_vision import teacher_live as live
from .control_fixtures import OfflineControlCase
from . import reflection_guard
from .exploration_learning import empty_totals
from .recording import online_pairs
from .position_pairs import past_sample
from enemy_vision import teacher_stream as stream
from enemy_vision.test_combat_filter import combat, menu


MS = 1_000_000


def simulation(binding="simulate",**kwargs):
    spec = reflection_guard.profile("genichiro", {"target_id":1110800}, binding=binding)
    route = dict(mode="auto", reflection=spec, boss="genichiro", first_target=1110800,
                 map_id=spec["map_id"], specialist=False)
    return dict(boss="genichiro", reflection=spec, routing=route, learning=empty_totals(),
                stop_requested=lambda: False, **kwargs)


def rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


class Simulated:
    hwnd = 7
    boss = "genichiro"

    def __init__(self):
        self.ns = 0
        self.target = 1110800
        self.focus = True
        self.images = 0
        self.wolf_hp = 50

    def clock(self):
        return self.ns

    def foreground(self):
        return self.hwnd if self.focus else None

    def sample(self):
        self.ns += MS // 5
        return dict(target_id=self.target, state_tick=self.ns * 60 // live.NS,
                    wolf_xyz=[0, 0, 0], enemy_xyz=[3, 2, 4], wolf_hp=self.wolf_hp,
                    wolf_max_hp=100, enemy_hp=100, enemy_max_hp=100,
                    wolf_posture=0, wolf_max_posture=80, wolf_rotation=0.0,
                    enemy_posture=45, enemy_max_posture=90, enemy_rotation=-1.5)


class RecordingTests(OfflineControlCase):
    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.temp / "run"
        self.sim = Simulated()
        self.pipe = stream._Pipe()

    def sample(self, when, tick=None):
        state = self.sim.sample()
        state.update(sample_start_ns=when*MS-100, sample_end_ns=when*MS, sample_ns=when*MS,
                     state_tick=when // 16 if tick is None else tick)
        saved = self.pipe.track.update(state)
        self.pipe.events.put(("state", saved))
        self.pipe.active.set()
        return saved

    def image(self, when, value, offset=0):
        pixels = combat()
        pixels[150:190, 30:70] = value
        self.pipe.submit(pixels, (when+offset)*MS, when*MS, (when+1)*MS)

    def finish(self):
        (self.output/"student").mkdir(parents=True)
        (self.output/"teacher").mkdir()
        writer = stream._Writer(self.output, self.pipe)
        self.pipe.events.put(("end", None))
        writer.run()
        return writer, rows(self.output / "teacher/frames.jsonl")

    def test_pixels_separate_from_labels_and_offline_join(self):
        for i in range(4):
            now = i * 17 + 10
            self.sample(now-1, i)
            self.image(now, i * 50, offset=2)
            self.sample(now+3, i)
        writer, frames = self.finish()
        positions = rows(self.output / "teacher/positions.jsonl")
        self.assertEqual([f["frame"] for f in frames], list(range(4)))
        self.assertEqual(writer.samples, len(positions))
        self.assertTrue(all(p["sample_ns"] == p["sample_end_ns"] for p in positions))
        self.assertTrue(all("wolf_xyz" not in f and "state_tick" not in f for f in frames))
        self.assertTrue(all("wolf_velocity" not in f and "wolf_posture" not in f
                            and "enemy_rotation" not in f for f in frames))
        self.assertIsNone(positions[0]["wolf_velocity"])
        self.assertEqual(positions[-1]["enemy_velocity"], [0, 0, 0])
        self.assertEqual({p.name for p in (self.output / "student").iterdir()},
                         {f"{i:08}.jpg" for i in range(4)})
        bgr = cv2.imdecode(np.frombuffer((self.output / "student/00000000.jpg").read_bytes(),
                                        np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(bgr.shape, (540, 960, 3))
        paired = [past_sample(frame, recent, None) for frame,recent in online_pairs(frames,positions)]
        self.assertEqual([status for status,_ in paired],["ok"]*4)
        self.assertEqual(writer.quality.counts["wolf_posture"], len(positions))
        self.assertEqual(writer.quality.counts["enemy_rotation_changes"], 0)
        self.assertEqual(sum(row["wolf_velocity"] is not None for _,row in paired),3)
        self.assertTrue(all("enemy_posture" not in row for _,row in paired))
        with self.assertRaises(FileExistsError):
            live.record(self.sim, self.sim, self.output, **simulation(), seconds=.1)

    def test_phase_change_or_refill_mid_capture_discards_frame(self):
        for i in range(5):
            t = 20*i + 10
            self.sample(t-2)
            self.image(t, i*40)
            if i == 1:
                self.sim.target = 1110801
            if i == 3:
                self.sim.wolf_hp = 100
            self.sample(t+3)
        writer, frames = self.finish()
        self.assertEqual(writer.counts["no_stable_track"], 2)
        self.assertEqual([f["episode"] for f in frames], [1, 2, 3])
        self.assertEqual([f["target_id"] for f in frames], [1110800, 1110801, 1110801])

    def test_loss_of_focus_breaks_segment_without_duplicating_episode(self):
        self.sample(8)
        self.image(10, 80)
        self.sample(12)
        self.sample(24)
        self.image(26, 100)
        self.pipe.gap()
        self.image(55, 105)
        self.sample(90)
        self.image(92, 110)
        self.sample(95)
        writer, frames = self.finish()
        self.assertEqual([f["segment"] for f in frames], [1,2])
        self.assertEqual([f["episode"] for f in frames], [1,1])
        self.assertGreater(frames[1]["frame"], 1)
        self.assertEqual(writer.counts["no_stable_track"], 1)

    def test_stalled_tick_and_menu_pause_sampling(self):
        self.sample(8, 33)
        self.pipe.submit(menu(), 9*MS, 9*MS, 10*MS)
        self.assertTrue(self.pipe.reset.is_set())
        self.assertEqual(self.pipe.camera_counts["menu_or_hidden_hud"], 1)
        with self.assertRaisesRegex(live.NoState, "paused_tick"):
            self.sample(60, 33)
        self.pipe.gap()
        with self.assertRaisesRegex(live.NoState, "paused_tick"):
            self.sample(90, 33)
        state = self.sample(100, 34)
        self.assertEqual((state["episode"], state["segment"]), (1, 2))

    def test_bound_queue_and_keep_repeat_flag(self):
        for i in range(stream.MAX_PENDING_IMAGES + 2):
            t = i*17 + 10
            self.sample(t-1)
            self.image(t, 40)
            self.sample(t+2)
        writer, frames = self.finish()
        self.assertEqual(writer.frames, stream.MAX_PENDING_IMAGES)
        self.assertEqual(self.pipe.camera_counts["image_backlog"], 2)
        self.assertEqual(sum(f["duplicate_image"] for f in frames), len(frames)-1)
        self.assertTrue(self.pipe.capacity.acquire(False))

    def test_slow_jpeg_encoding_does_not_block_sampler(self):
        entered, continued, release = Event(), Event(), Event()
        encode = stream._image
        def slow_encode(pixels):
            entered.set()
            if not release.wait(2):
                raise AssertionError("writer blocked")
            return encode(pixels)

        def sample():
            if entered.is_set():
                continued.set()
            return self.sim.sample()

        def start(sink):
            self.assertTrue(sink.active.wait(1))
            frame = combat()
            now = time.perf_counter_ns()
            sink.submit(frame, now, now, now+100)
            self.assertTrue(entered.wait(1))
            self.assertTrue(continued.wait(1))
            release.set()
            raise KeyboardInterrupt

        camera = Mock()
        camera.start.side_effect = start
        reader = Mock(hwnd=7, sample=sample, boss="genichiro")
        with patch.object(stream, "_image", side_effect=slow_encode):
            stats = live.record(self.sim, reader, self.output, **simulation(), seconds=3,
                                source_factory=lambda *_: camera)
        camera.close.assert_called_once()
        self.assertEqual((stats["frames"], stats["status"]), (1,"interrupted"))
        self.assertGreaterEqual(stats["samples"], 3)
        self.assertEqual(stats["samples"],len(rows(self.output/"teacher/positions.jsonl")))
        self.assertEqual(stats["state_quality"]["valid"], stats["state_quality"]["enemy_rotation"])
        self.assertEqual(stats["state_quality"], json.loads(
            (self.output / "session.json").read_text("utf8"))["state_quality"])
        self.assertFalse(any(t.name.startswith("teacher-") for t in threads()))

    def test_secondary_worker_start_failure_does_not_hang_writer(self):
        start = stream.Thread.start
        def fail_second(thread):
            if thread.name == "teacher-position":
                raise RuntimeError("failed to start")
            start(thread)
        with patch.object(stream.Thread, "start", fail_second), self.assertRaisesRegex(RuntimeError, "failed to start"):
            live.record(self.sim, self.sim, self.output, **simulation(), seconds=.1, source_factory=lambda *_: Mock())
        self.assertFalse(any(t.name.startswith("teacher-") for t in threads()))

    def test_no_frames_and_premature_camera_exit_are_errors(self):
        for index, error in enumerate([None, OSError("native failure")]):
            camera = Mock()
            camera.check.side_effect = error
            folder = self.temp / str(index)
            with self.assertRaises(OSError if error else ValueError):
                live.record(self.sim, self.sim, folder, **simulation(), seconds=.05, source_factory=lambda *_: camera)
            self.assertEqual(json.loads((folder/"session.json").read_text("utf8"))["status"], "error")
            camera.close.assert_called_once()
            self.assertFalse(any(t.name.startswith("teacher-") for t in threads()))

    def test_no_open_on_timeout_and_no_stale_state_after_error(self):
        self.sim.focus = False
        with patch.object(live, "Sekiro106") as factory:
            with self.assertRaisesRegex(TimeoutError, "no_foreground_game"):
                live.wait_for_fight(self.sim, 0)
            factory.assert_not_called()
            self.sim.focus = True
            reader = factory.return_value
            reader.hwnd = 7
            reader.sample.side_effect = live.NoState("outside_reflection")
            with self.assertRaisesRegex(TimeoutError, "outside_reflection"):
                live.wait_for_fight(self.sim, 0)
            reader.close.assert_called_once()

    def test_unlimited_by_default_and_duration_can_be_set(self):
        with patch.object(live, "_route") as route,patch("builtins.print"):
            for extra,seconds in (([],0),(["--seconds","300"],300)):
                live.main(["--simulate", *extra])
                self.assertEqual(route.call_args.args[0].seconds, seconds)

    def test_manual_stop_drains_frames_and_clears_live_marker(self):
        output = self.temp / "run-manual"
        camera = Mock()
        pixels = combat()
        def start(sink):
            self.assertTrue(sink.active.wait(1))
            now = time.perf_counter_ns()
            sink.submit(pixels, now, now, now + 100)

        def stop():
            if (output/stream.GUARD_ACTIVE).is_file() and not (output/stream.STOP_FILE).exists():
                self.assertEqual(stream.request_guard_stop(self.temp), output)
            if time.monotonic() > timeout:
                raise AssertionError("manual stop was not observed")

        camera.start.side_effect = start
        camera.check.side_effect = stop
        timeout = time.monotonic() + 5
        with patch.object(stream.shutil, "disk_usage", return_value=Mock(free=2**32)):
            stats = live.record(self.sim, self.sim, output, **simulation(), seconds=0, source_factory=lambda *_: camera)
        self.assertEqual((stats["status"], stats["stop_reason"]), ("finished", "stop_file"))
        self.assertEqual(stats["frames"], 1)
        self.assertTrue(stats["unlimited"])
        self.assertFalse(stats["guard_test"]["held_at_end"])
        self.assertFalse((output/stream.GUARD_ACTIVE).exists())
        self.assertEqual(len(rows(output/"teacher/actions.jsonl")), 1)
        self.assertFalse(any(t.name.startswith("teacher-") for t in threads()))
        with self.assertRaisesRegex(ValueError, "没有正在录制"):
            stream.request_guard_stop(self.temp)

    def test_stop_targets_only_one_unfinished_live_run(self):
        for name in ("run-a", "run-b"):
            (self.temp / name).mkdir()
            (self.temp / name / stream.GUARD_ACTIVE).touch()
        with self.assertRaisesRegex(ValueError, "多份"):
            stream.request_guard_stop(self.temp)
        self.assertFalse(list(self.temp.glob("*/STOP")))
        (self.temp/"run-b/session.json").touch()
        with patch.object(live, "SekiroWindow") as win, patch("builtins.print"):
            stream.request_guard_stop(self.temp)
            win.assert_not_called()
        self.assertTrue((self.temp/"run-a/STOP").exists())
        self.assertFalse((self.temp/"run-b/STOP").exists())

    def test_unlimited_disk_reserve_and_invalid_durations(self):
        self.output.mkdir()
        with patch.object(stream.shutil, "disk_usage", return_value=Mock(free=1)):
            stream._watch_recording(self.output, self.pipe, True)
        self.assertEqual(self.pipe.finish_reason, "low_disk")
        self.assertFalse((self.output/stream.GUARD_ACTIVE).exists())
        for seconds in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                live.record(self.sim,self.sim,self.temp/"bad",**simulation(),seconds=seconds)
        self.assertFalse((self.temp/"bad").exists())

    def test_crossed_tick_retried_and_probe_cannot_save(self):
        reader = Mock()
        reader.sample.side_effect = [live.NoState("crossed_tick"), self.sim.sample()]
        sample = live.read_state(reader, self.sim.clock)
        self.assertEqual(reader.sample.call_count, 2)
        self.assertEqual(sample["target_id"],self.sim.target)
        with patch.object(live, "_route") as route, self.assertRaises(SystemExit):
            live.main(["--probe"])
        route.assert_not_called()

if __name__ == "__main__":
    unittest.main()
