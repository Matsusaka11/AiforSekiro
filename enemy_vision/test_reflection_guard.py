"""No native input. Exercise deployment, controller, archives and per-encounter isolation."""
import json
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from .control_fixtures import OfflineControlCase
from . import encounters as fights
from . import reflection_guard as shared, reflection_review as report
from . import teacher_live as live, teacher_stream as stream, test_auto_training as routes
from .explore_guard import ExploreGuard
from .state_features import motion_samples
from .test_combat_filter import combat
from .test_monk_transfer import synthetic_capture
from .test_recording import shot
from .recording import image_at
from .weapon_guard import WeaponGuard
from .recording import online_pairs

WEIGHTS = shared.EXPORT.is_file()


def spec(boss, binding="simulate", **kwargs):
    return shared.profile(boss, {"target_id": fights.TARGETS[boss][0]}, binding=binding, **kwargs)


def fake_input():
    backend = Mock(binding="right-mouse", live=True, generation=1, armed=True, toggle=True,
                   transition="foreground_ready", auto_foreground=True)
    backend.blocked_reason.return_value = None
    return backend


class ReflectionContracts(unittest.TestCase):
    def test_physical_actor_gauge_and_owner(self):
        self.assertEqual(len(shared.scope()), 19)
        for fight in fights.ALL:
            boss = fight.key
            for actor in fights.TARGETS[boss]:
                with self.subTest(actor=actor):
                    _, reader = routes.scene_for(actor)
                    first = reader.sample()
                    plan = shared.profile(boss, first, binding="simulate")
                    self.assertEqual(plan["first_target"], actor)
                    self.assertIn((plan["gauge_target_id"], plan["gauge_id"]), fight.actors)
                    self.assertEqual(first["gauge_id"],plan["gauge_id"])
                    reader.boss = boss
                    self.assertEqual(reader.sample()["gauge_id"],first["gauge_id"])
                    self.assertEqual(plan["map_id"], fight.map_id)
                    self.assertEqual(plan["marker"], "unknown")
                    for corrupt in (dict(gauge_id=2), dict(gauge_target_id=2), dict(target_id=0)):
                        with self.assertRaises(ValueError):
                            shared.profile(boss, dict(first, **corrupt), binding="simulate")
                    for key in ("map_id","bank","boss","first_target","cutoff","score_sources","combat"):
                        with self.assertRaises(ValueError):
                            shared.validate_profile({**plan,key: None}, boss, "simulate")
        for b in ("monkeys", "dragon"):
            with self.assertRaises(ValueError):
                spec(b, binding="right-mouse")
        for a,b in (("monk", "true_monk"), ("guardian_ape", "headless_ape"), ("genichiro", "tomoe")):
            with self.assertRaises(ValueError):
                shared.profile(a, dict(target_id=fights.PRIMARY[b]), binding="simulate")

    def test_only_selected_guard_can_request_input(self):
        row = dict(world={"sample_ns": 3}, visual={"lock": (2,3)}, pairing="ok")
        on, off = dict(score=.9, suggest=True), dict(score=.1, suggest=False)
        for answer in (on,off):
            choice = shared.decision(answer,spec("emma"),row)
            self.assertIs(choice["student_suggest"], answer["suggest"])
            self.assertEqual(choice["student_score"], answer["score"])
            self.assertEqual(choice["raw_suggest"], answer["suggest"])
            self.assertNotIn("exploration_score", choice)
            self.assertEqual(choice["guard_owner"],"shared")
        for r, reason in ((dict(row, visual=None), "missing_observation"),
                          (dict(row, world=None, visual={}), "no_lock_or_geometry")):
            d = shared.decision(on, spec("emma"), r)
            self.assertEqual(d["guard_abstention"], reason)
            self.assertFalse(d["student_suggest"])
        self.assertFalse(shared.decision(on, spec("dragon"), row)["student_suggest"])
        plan = spec("emma")
        self.assertEqual(set(plan["score_sources"].values()), {"shared"})
        for key in plan["score_sources"]:
            wrong = dict(plan,score_sources={**plan["score_sources"],key:"reference"})
            with self.assertRaises(ValueError):
                shared.validate_profile(wrong,"emma","simulate")

    def test_selection_reason_must_match_the_actual_mode_and_support_old_sessions(self):
        for boss, reason in (("emma","uncalibrated"),("dragon","special_objective")):
            plan = spec(boss)
            shared.validate_selection({},plan)
            shared.validate_selection(dict(guard_selection=dict(requested="specialist",reason=reason)),plan)
            for wrong in (None, {}, dict(requested="specialist",reason="calibrated"),
                          dict(requested="specialist-only",reason=reason),
                          dict(requested="shared",reason="no_package")):
                with self.subTest(boss=boss,choice=wrong),self.assertRaises(ValueError):
                    shared.validate_selection(dict(guard_selection=wrong),plan)

    def test_phase_requires_a_new_track_and_the_right_gauge(self):
        a,b = fights.TARGETS["genichiro"]
        meta = dict(run_id="a",boss="genichiro",samples=2)
        first = dict(run_id="a",segment=1,episode=1,track_start_ns=2,sample_start_ns=2,
                     sample_ns=3,sample_end_ns=3,target_id=a,gauge_id=907100)
        second = dict(first,segment=2,episode=2,track_start_ns=4,sample_start_ns=4,
                      sample_ns=5,sample_end_ns=5,target_id=b,gauge_id=907110)
        shared.check_positions(meta,[first,second])
        for wrong in (dict(segment=1),dict(gauge_id=907100),dict(gauge_target_id=a),
                      dict(target_id=fights.MONK),dict(run_id="b"),dict(sample_end_ns=6)):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):
                shared.check_positions(meta,[first,dict(second,**wrong)])

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_cmd_dispatch_without_a_game_or_python(self):
        origin = Path(__file__).resolve().parents[1]/"training_mod"
        root = Path(self.enterContext(TemporaryDirectory())) / "path with spaces"
        package = root/"training_mod"
        package.mkdir(parents=True)
        for name in ("Shared-Guard.cmd", "实战训练.cmd"):
            (package/name).write_bytes((origin/name).read_bytes())
        (root/"python.cmd").write_text("@echo off\necho INVOKE %*\nexit /b 0\n",encoding="ascii")
        (package/"Play-Loop.cmd").write_text("@echo off\nexit /b 0\n",encoding="ascii")
        for name in ("Shared-Guard.cmd", "实战训练.cmd"):
            for args,flag in (([], "--live"), (["--stop"], "--stop"), (["--simulate"],"--simulate"),
                              (["--front-only","--check"],"--check"), (["--front-only"],"--live"),
                              (["--front-only","--specialist"],"--live"),
                              (["--front-only","--specialist","--check"],"--check"),
                              (["--front-only","--specialist","--simulate"],"--simulate"),
                              (["--front-only","--specialist-only"],"--live"),
                              (["--specialist-only","--check"],"--check"),
                              (["--front-only","--specialist-only","--simulate"],"--simulate"),
                              (["--specialist-only","--specialist"],None),
                              (["--specialist","--specialist-only"],None),
                              (["--specialist","--reference"],None),
                              (["--reference"],None), (["--front-only","--study"],None),
                              (["--probe"],None), (["--simulate","--stop"],None),
                              (["--check","--reference"],None), (["--bad"],None)):
                with self.subTest(args=args,cmd=name):
                    proc = subprocess.run([str(package/name),*args], cwd=root.parent, timeout=10,
                                          env=dict(os.environ, PATH=str(root), PATHEXT=".CMD;.EXE"),
                                          capture_output=True,stdin=subprocess.DEVNULL)
                    self.assertEqual(proc.returncode,0 if flag else 2,proc.stdout+proc.stderr)
                    self.assertEqual(proc.stdout.count(b"INVOKE"), int(bool(flag)))
                    if flag:
                        self.assertIn(f"-m enemy_vision.teacher_live {flag}".encode(),proc.stdout)
                        for option in ("--specialist","--specialist-only"):
                            self.assertEqual(option.encode() in proc.stdout.split(),option in args)
                        if flag!="--stop":
                            marker = "front" if "--front-only" in args else "unknown"
                            self.assertIn(f"--marker {marker}".encode(), proc.stdout)
                        self.assertNotIn(b"--weapon-model",proc.stdout)


@unittest.skipUnless(WEIGHTS, "requires frozen deployment")
class SharedIntegration(OfflineControlCase):
    mock_capture = routes.RoutingTests.mock_capture

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))/"outputs"
        self.enterContext(patch.object(fights, "ROOT", self.root))

    def test_scope_rejects_cross_boss_training_input_and_manifest_edits(self):
        first = shared.SharedStudent("monk")
        with np.load(shared.EXPORT, allow_pickle=False) as weights:
            data = {k:weights[k] for k in weights.files}
        copy = self.root.parent/"copy.npz"
        data["w1"][0, 1, 1] += 1.
        np.savez(copy, **data)
        with self.assertRaises(ValueError):
            shared.SharedStudent("monk", copy)
        for uid, actor in (("fresh", fights.PRIMARY["true_monk"]), (next(iter(first.excluded)), fights.MONK)):
            with self.assertRaises(ValueError):
                first.step({"run_id":uid,"target_id":actor},False,None,None)
        for b in fights.NAMES:
            student = shared.SharedStudent(b)
            for i, actor in enumerate(fights.TARGETS[b]):
                f = dict(run_id="fresh",target_id=actor,source_ns=(i+1)*20_000_000,
                         frame=i, segment=i+1, episode=i+1, track_start_ns=i*20_000_000)
                student.step(f,True,np.zeros(96),None)
                self.assertEqual(len(student.window.window.buffer), 1)
            with self.assertRaises(ValueError):
                student.step(dict(f,run_id="other"),False,None,None)

    def test_route_19_bosses_special_cases_and_return(self):
        actors = [fights.TARGETS[b][0] for b in fights.NAMES] + [fights.MONK]
        self.mock_capture(actors)
        live.main(["--live","--marker","front"])
        self.assertEqual(self.records.call_count,len(actors))
        for c, actor in zip(self.records.call_args_list, actors, strict=True):
            options = c.kwargs
            boss = fights.key(actor)
            active = shared.supports_combat(boss)
            self.assertEqual(options["reflection"],options["routing"]["reflection"])
            self.assertEqual(options["reflection"]["boss"],boss)
            self.assertEqual(options["reflection"]["marker"],"front")
            self.assertEqual(options["reflection"]["binding"],"right-mouse" if active else "simulate")
            self.assertEqual(options["reflection"]["combat"],active)
            self.assertNotIn("weapon_model",options)
            self.assertEqual(Path(options["routing"]["score_store"]).parent, fights.bank(boss))
            self.assertEqual(options["routing"]["prior_runs"],0)
        self.assertFalse(fights.bank(fights.DEFAULT).exists())

    def test_focus_and_refill_end_any_hold(self):
        for boss in fights.NAMES:
            if not shared.supports_combat(boss):
                continue
            backend = fake_input()
            actor = fights.PRIMARY[boss]
            path = self.root.parent / f"{boss}.jsonl"
            now = [104_000_000]
            ctrl = WeaponGuard(path,backend=backend,
                               reflection=spec(boss,"right-mouse"),clock=lambda:now[0],
                               refill_after=lambda seg: seg+1)
            on,off = dict(score=.9,suggest=True),dict(score=.01,suggest=False)
            row = dict(visual=dict(lock=(480,200)),world=None,pairing="missing")
            try:
                with patch.object(ctrl.policy,"observe",side_effect=[on,on,off]), \
                        patch("enemy_vision.weapon_guard.Geometry.observe",return_value=row):
                    def step(i,seg):
                        t = 100+i*17
                        now[0] = (t+4)*1_000_000
                        ctrl.observe(dict(shot(i,t),target_id=actor,segment=seg,episode=seg,
                                          image=f"{i:08d}.jpg"),combat(),[])
                    step(0,1)
                    self.assertTrue(ctrl.held)
                    backend.blocked_reason.return_value = "focus_lost"
                    ctrl.supervise()
                    self.assertFalse(ctrl.held)
                    backend.blocked_reason.return_value = None
                    step(1,2)
                    step(2,3)
                    self.assertFalse(ctrl.held)
            finally:
                stats = ctrl.close()
            self.assertFalse(stats["held_at_end"])
            self.assertEqual(backend.send.call_args_list,[call(True),call(False)]*2)
            self.assertEqual(len([r for r in report.lines(path) if r["kind"]=="safety"]),2)

    def test_no_observation_releases_and_does_not_queue_guard(self):
        path = self.root.parent/"sensor.jsonl"
        now = [104_000_000]
        ctrl = WeaponGuard(path,
                           reflection=spec("emma"),clock=lambda:now[0])
        on = dict(score=.9,suggest=True)
        off = dict(score=.01,suggest=False)
        good = dict(visual=dict(lock=(480,200)),world=None,pairing="missing")
        missing = dict(good,visual={})
        try:
            with patch.object(ctrl.policy,"observe",side_effect=[on,on,off]), \
                    patch("enemy_vision.weapon_guard.Geometry.observe",side_effect=[good,missing,good]):
                for i in range(3):
                    t = 100+i*17
                    now[0] = (t+4)*1_000_000
                    ctrl.observe(dict(shot(i,t),target_id=fights.PRIMARY["emma"],image=f"{i:08d}.jpg"),
                                 combat(),[])
        finally:
            ctrl.close()
        rows = report.lines(path)
        self.assertEqual([g["request"] for g in rows],["press","release","wait"])
        self.assertEqual(rows[1]["guard_abstention"],"no_lock_or_geometry")
        self.assertFalse(rows[1]["held_after"])
        self.assertNotIn("reference_suggest",rows[2])
        self.assertFalse(rows[2]["student_suggest"])

    def test_only_shared_weights_are_needed_and_no_fallback(self):
        archive = shared.EXPORT.read_bytes()
        seen = []
        def read_only(p):
            seen.append(p)
            if p != shared.EXPORT:
                raise AssertionError(p)
            return archive
        with patch.object(Path,"read_bytes",read_only):
            guard = WeaponGuard(self.root.parent/"check.jsonl",reflection=spec("emma"))
            self.assertIsInstance(guard.policy,shared.SharedStudent)
            stats = guard.close()
        self.assertEqual(seen,[shared.EXPORT])
        self.assertEqual(stats["model_sha256"],shared.WEIGHT_SHA256)
        self.assertNotIn("exploration_model_sha256",stats)
        with patch.object(shared,"EXPORT",self.root/"absent.npz"),patch.object(live,"_route") as route:
            with self.assertRaises(SystemExit):
                live.main(["--live"])
            route.assert_not_called()
        self.assertFalse(self.root.exists())

    def mock_fights(self,count,*,boss="emma"):
        from .specialist_guard import open_shadow
        actor = fights.PRIMARY[boss]
        runs = []
        self.mock_capture([actor]*count,postflight=True)
        def capture(window,reader,output,**opts):
            run,meta,frames,rows = synthetic_capture(self.root,output.name,actor,stable_lock=True)
            states = list(motion_samples(rows))
            for row in states:
                # The fixture repeats the same blade sweep after 30 frames (510 ms).
                for event in (550_000_000,1_060_000_000):
                    if row["sample_ns"] >= event:
                        row["wolf_hp"] -= 10
            (run/"teacher/positions.jsonl").write_text("".join(json.dumps(q)+"\n" for q in states),encoding="utf8")
            now = [0]
            guard = ExploreGuard(run/"teacher/actions.jsonl",seed=4,reflection=opts["reflection"],
                clock=lambda:now[0],learning=opts["learning"],target=actor,
                peril_memory=opts["peril_memory"],auto_escape=opts.get("auto_escape",True),
                wall_plan=opts.get("wall_plan"),backend=fake_input(),guard_uid=meta["run_id"],
                motion_learning=opts.get("motion_learning"))
            shadow = open_shadow(run,opts["reflection"],None,meta["run_id"])
            if shadow:
                shadow.clock = lambda:now[0]+1000
            try:
                for frame in frames:
                    samples = [s for s in states if s["sample_ns"] <= frame["source_ns"]][-96:]
                    now[0] = frame["source_ns"]+4_000_000
                    guard.observe(frame,image_at(run,frame),samples)
                    if shadow:
                        shadow.observe(frame,guard.decision,guard.policy.current)
            finally:
                cfg = guard.close()
            if shadow:
                cfg["specialist_guard"] = shadow.finish(run)
            runs.append(run)
            meta.update(status="finished",clock="perf_counter_ns",guard_test=cfg,seconds=300,
                requested_seconds=opts["seconds"],
                routing=opts["routing"],observed_fps=59.,observed_sample_hz=240,
                state_quality=stream.StateQuality().counts,practice_loop=True,auto_foreground=True,
                stop_reason="boss_change" if len(runs)<count and not opts["seconds"] else "duration")
            (run/"session.json").write_text(json.dumps(meta),encoding="utf8")
            return meta
        self.records.side_effect = capture
        return runs

    def test_learning_and_tamper_checks_with_fake_receipts(self):
        """Two verified sessions use isolated stores and a mock input backend."""
        from .exploration_memory import learn
        from .specialist_guard import Network, location
        runs = self.mock_fights(2)
        bank = fights.bank("emma")
        def play():
            live.main(["--live","--marker","front","--seconds","300"])
            self.assertEqual(report.recent(),runs[-1])
            return report.verify(runs[-1])
        first = play()
        self.assertGreater(first["active"]["counts"]["attacks"],0)
        self.assertEqual(first["active"]["counts"]["wolf_loss"],20)
        self.assertEqual(first["prior_runs"],0)
        self.assertGreater(first["added"],0)
        self.assertTrue((bank/"motions.sqlite3").is_file())
        self.assertFalse(list(runs[-1].rglob("*.html")))
        self.assertTrue((runs[-1]/"combat/sequences.json").is_file())
        self.assertNotIn("specialist_guard",first)
        again = play()
        self.assertEqual(again["prior_runs"],1)
        self.assertEqual(set(again["scores"]),{"shared"})
        if find_spec("torch") is not None:
            self.assertTrue((runs[-1]/"teacher/guard-opening.npz").is_file())
            self.assertGreater(again["specialist_guard"]["scored"],0)
            self.assertIsNone(again["specialist_guard"]["cutoff"])
            updated = Network.load(location("emma","front",None).read_bytes(),"emma","front",None)
            self.assertEqual(updated.info["train"],[first["uid"]])
            self.assertEqual(updated.info["calibration"],again["uid"])
            self.assertEqual(updated.info["lr_policy"],"fallback")
            self.assertEqual(updated.info["metrics"]["unmatched"],0)
        self.assertNotIn("reference",json.dumps(again["spec"]))
        meta = report.read(runs[-1]/"session.json")
        for attr,value in (("score_store",str(fights.bank("monk")/"exploration.sqlite3")),
                           ("motion_store",str(fights.bank("monk")/"motions.sqlite3")),
                           ("prior_runs",-1),("specialist",True)):
            with self.subTest(attr=attr),self.assertRaises(ValueError):
                shared.check_recording(dict(meta,routing={**meta["routing"],attr:value}))
        actions = runs[-1]/"teacher/actions.jsonl"
        logs = report.lines(actions)
        row = next(x for x in logs if x["kind"]=="decision")
        self.assertNotIn("exploration_score",row)
        self.assertNotIn("reference_score",row)
        row["reference_score"] = .5
        actions.write_text("".join(json.dumps(x)+"\n" for x in logs), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "双模型"):
            report.verify(runs[-1])
        with self.assertRaises(ValueError):
            learn(runs[-1], bank/"exploration.sqlite3")
        del row["reference_score"]
        row["raw_suggest"] = not row["raw_suggest"]
        actions.write_text("".join(json.dumps(x)+"\n" for x in logs),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"raw_suggest"):
            report.verify(runs[-1])
        with self.assertRaisesRegex(ValueError,"raw_suggest"):
            learn(runs[-1],bank/"exploration.sqlite3")

    @unittest.skipUnless(find_spec("torch"), "requires training runtime")
    def test_source_emma_keeps_frozen_guard_until_personal_calibration(self):
        from . import release_memory as release, specialist_guard as weights
        origin = shared.EXPORT.parents[2] / release.SOURCE_EMMA
        if not origin.is_file():
            self.skipTest("requires the source R3 weights installed by examples.install_weights")
        sealed = release.checked(origin, release.EMMA_SHA)
        base = self.root / release.SOURCE_EMMA
        base.parent.mkdir(parents=True)
        base.write_bytes(sealed)
        runs = self.mock_fights(3, boss="emma")
        live.main(["--live", "--marker", "front", "--specialist"])
        first, second, third = (report.verify(run) for run in runs)
        for result in first, second:
            self.assertEqual(result["spec"]["controller"]["model"], release.EMMA_SHA)
        for folder in runs:
            opening = next(row for row in report.lines(folder / "teacher/exploration.jsonl")
                           if row["kind"] == "plan")
            settings = report.read(folder / "session.json")["guard_test"]["exploration"]
            self.assertEqual(len(opening["warning_model"]), 64)
            self.assertEqual(opening["warning_model"], settings["warning_model"])
        personal = third["spec"]["controller"]
        self.assertNotEqual(personal["model"], release.EMMA_SHA)
        self.assertEqual(personal["training"], [first["uid"]])
        self.assertEqual(personal["calibration"], second["uid"])
        self.assertEqual(base.read_bytes(), sealed)
        self.assertNotEqual(weights.location(*release.EMMA_SCOPE).read_bytes(), sealed)

    @unittest.skipUnless(find_spec("torch"), "requires training runtime")
    def test_new_opponent_learns_calibrates_then_drives_next_battle_in_one_launch(self):
        boss = "sword_saint"
        runs = self.mock_fights(3,boss=boss)
        live.main(["--live","--marker","front","--specialist"])
        first, second, third = (report.verify(run) for run in runs)
        self.assertEqual([q["guard_selection"]["reason"] for q in (first,second,third)],
                         ["no_package","uncalibrated","calibrated"])
        self.assertEqual([q["spec"]["mode"] for q in (first,second,third)],["shared","shared","specialist"])
        self.assertEqual([q["prior_runs"] for q in (first,second,third)],[0,1,2])
        self.assertNotIn("specialist_guard",first)
        shadow = report.read(runs[1]/"session.json")["guard_test"]["specialist_guard"]
        self.assertTrue(shadow["shadow_only"])
        self.assertEqual(shadow["model"],second["specialist_guard"]["model"])
        self.assertIsNone(second["specialist_guard"]["cutoff"])
        self.assertEqual(third["spec"]["controller"]["training"],[first["uid"]])
        self.assertEqual(third["spec"]["controller"]["calibration"],second["uid"])
        self.assertFalse(third["specialist_guard"]["shadow_only"])
        self.assertEqual(third["spec"]["controller"]["scope"]["boss"],boss)
        self.assertTrue(all(q["spec"]["binding"]=="right-mouse" for q in (first,second,third)))
        self.assertFalse(fights.bank("emma").exists())
        self.assertIn("专属模型负责防御",(runs[2]/"combat/transfer.md").read_text("utf8"))
        self.assertIn("尚未独立校准",report.render(second))
        self.assertIn("尚无匹配",report.render(first))

    def test_calibrated_trial_uses_actual_guard_for_replay_and_cached_training(self):
        from . import specialist_guard, specialist_samples
        from .exploration_memory import learn
        from .test_specialist_guard import package
        path = specialist_guard.location("emma","front",None)
        path.parent.mkdir(parents=True)
        initial = package(metrics=dict(references=10,matched=9,unmatched_per_min=2.))
        path.write_bytes(initial)
        runs = self.mock_fights(1)
        live.main(["--live","--marker","front","--specialist"])
        run, = runs
        self.assertEqual((run/"teacher/guard-opening.npz").read_bytes(),initial)
        self.assertFalse((run/"teacher/guard-shadow.npz").exists())
        self.assertFalse(list(run.rglob("*.html")))
        path.write_bytes(b"changed since capture")
        result = report.verify(run)
        self.assertEqual(result["spec"]["mode"],"specialist")
        with patch("builtins.print") as show:
            self.assertEqual(report.status()["emma"],{result["uid"]})
        show.assert_any_call("永真 · 实发记录 1 场（专属防御 1 场，共享防御 0 场）")
        meta = report.read(run/"session.json")
        meta["routing"]["guard_selection"]["reason"] = "no_package"
        with self.assertRaisesRegex(ValueError,"控制权"):
            shared.check_recording(meta)
        self.assertEqual(result["spec"]["score_sources"],dict(guard="specialist",approach="shared",exploration="shared"))
        self.assertEqual(set(result["scores"]),{"shared","specialist"})
        self.assertEqual(result["shared_sha256"],shared.WEIGHT_SHA256)
        self.assertEqual(result["sent"],result["specialist_guard"]["at_receipt"]["suggestions"])
        self.assertGreater(result["sent"],0)
        self.assertFalse(result["specialist_guard"]["shadow_only"])
        source, = specialist_samples.records("emma","front",None)
        examples = specialist_samples.load(source,"emma","front",None)
        self.assertEqual(examples.uid,result["uid"])
        log = run/"teacher/actions.jsonl"
        lines = report.lines(log)
        decisions = [g for g in lines if g["kind"]=="decision"]
        first = decisions[0]
        self.assertEqual(first["request"],"press")
        self.assertEqual(first["result"],"sent")
        self.assertFalse(first["base_suggest"])
        self.assertEqual(first["guard_owner"],"specialist")
        self.assertEqual(examples.scores[0],first["base_score"])
        self.assertAlmostEqual(sum(first["forecast"]["prob"]),1.,places=6)
        plans = [g for g in report.lines(run/"teacher/exploration.jsonl") if g["kind"]=="plan"]
        self.assertEqual(plans[0]["score"],first["base_score"])
        self.assertNotEqual(first["base_score"],first["student_score"])
        self.assertFalse(plans[0]["action"])
        first["forecast"]["prob"][0] = 0.
        log.write_text("".join(json.dumps(g)+"\n" for g in lines),encoding="utf8")
        for check in (lambda:report.verify(run),lambda:learn(run,path.parent/"exploration.sqlite3"),
                      lambda:specialist_samples.load(source,"emma","front",None)):
            with self.assertRaisesRegex(ValueError,"forecast"):
                check()

    def simulate_targets(self,actors,*options):
        from .specialist_guard import open_shadow
        self.mock_capture(actors,postflight=True)
        captures = []
        def simulate(window,reader,output,**options):
            boss = reader.boss
            actor = actors[len(captures)]
            self.assertEqual(options["reflection"]["binding"],"simulate")
            run,meta,frames,states = synthetic_capture(self.root,output.name,actor)
            clock = [0]
            ctrl = ExploreGuard(run/"teacher/actions.jsonl",seed=7,reflection=options["reflection"],
                clock=lambda:clock[0],learning=options["learning"],target=fights.PRIMARY[boss],guard_uid=meta["run_id"],
                peril_memory=options["peril_memory"],auto_escape=options.get("auto_escape",True),
                wall_plan=options.get("wall_plan"))
            shadow = open_shadow(run,options["reflection"],None,meta["run_id"])
            if shadow:
                shadow.clock = lambda:clock[0]+1000
            try:
                self.assertFalse(ctrl.backend.live)
                for frame,samples in online_pairs(frames,states):
                    clock[0] = frame["source_ns"]+4_000_000
                    ctrl.observe(frame,image_at(run,frame),samples)
                    if shadow:
                        shadow.observe(frame,ctrl.decision,ctrl.policy.current)
            finally:
                cfg = ctrl.close()
            if shadow:
                cfg["specialist_guard"] = shadow.finish(run)
            captures.append((boss,run))
            meta.update(status="finished",clock="perf_counter_ns",guard_test=cfg,seconds=1.1,
                routing=options["routing"], observed_fps=59.,observed_sample_hz=240,
                state_quality=stream.StateQuality().counts,
                stop_reason="stop_file" if len(captures)==len(actors) else "boss_change")
            (run/"session.json").write_text(json.dumps(meta),encoding="utf8")
            return meta

        self.records.side_effect = simulate
        with patch("enemy_vision.explore_input.WindowsExplorer",side_effect=AssertionError("native input")):
            live.main(["--simulate",*options])
        return captures

    def test_explicit_simulation_stops_after_one_opponent_and_never_sends(self):
        from . import specialist_guard
        from .test_specialist_guard import package
        path = specialist_guard.location("emma","unknown",None)
        path.parent.mkdir(parents=True)
        raw = package(marker="unknown",metrics=dict(references=20,matched=5,unmatched_per_min=5.))
        path.write_bytes(raw)
        with patch("enemy_vision.specialist_training.after_battle",side_effect=AssertionError("training")):
            (_,run), = self.simulate_targets([fights.PRIMARY["emma"],fights.MONK],"--specialist-only")
        result = report.verify(run)
        self.assertEqual(self.records.call_count,1)
        self.assertEqual(result["sent"],0)
        self.assertGreater(result["specialist_guard"]["at_receipt"]["suggestions"],0)
        self.assertFalse(result["specialist_guard"]["live"])
        self.assertEqual(path.read_bytes(),raw)

    def test_auto_simulation_switches_guard_and_observes_special_tasks_without_learning(self):
        from . import specialist_guard
        from .test_specialist_guard import package
        path = specialist_guard.location("emma","unknown",None)
        path.parent.mkdir(parents=True)
        raw = package(marker="unknown",metrics=dict(references=20,matched=5,unmatched_per_min=5.))
        path.write_bytes(raw)
        actors = [fights.PRIMARY["emma"],fights.PRIMARY["dragon"],fights.MONK,fights.PRIMARY["emma"]]
        with patch("enemy_vision.specialist_training.after_battle",side_effect=AssertionError("training")):
            captures = self.simulate_targets(actors,"--specialist")
        results = [report.verify(run) for _,run in captures]
        self.assertEqual([q["guard_selection"]["reason"] for q in results],
                         ["calibrated","special_objective","no_package","calibrated"])
        self.assertTrue(all(q["sent"]==q["added"]==0 and q["active"] is None for q in results))
        self.assertEqual([p for p in fights.bank(fights.DEFAULT).rglob("*") if p.is_file()],[path])
        self.assertEqual(path.read_bytes(),raw)

    def test_simulation_rechecks_the_opening_guard_and_never_updates_it(self):
        from . import specialist_guard
        from .test_specialist_guard import package
        path = specialist_guard.location("emma","unknown",None)
        path.parent.mkdir(parents=True)
        raw = package(marker="unknown")
        path.write_bytes(raw)
        with patch("enemy_vision.specialist_training.after_battle",side_effect=AssertionError("training")):
            (_,run), = self.simulate_targets([fights.PRIMARY["emma"]])
        self.assertEqual(path.read_bytes(),raw)
        self.assertFalse(list(run.rglob("*.html")))
        path.write_bytes(b"changed after fight")
        result = report.verify(run)
        self.assertEqual(result["sent"],0)
        self.assertEqual(result["specialist_guard"]["count"],result["decisions"])
        self.assertIn("at_completion",result["specialist_guard"])
        self.assertTrue(all("specialist_guard" not in g for g in report.lines(run/"teacher/actions.jsonl")))
        (run/"teacher"/specialist_guard.OPENING).write_bytes(package(marker="unknown",calibrated=False))
        with self.assertRaisesRegex(ValueError,"专属"):
            report.verify(run)

    def test_simulated_end_to_end(self):
        captures = self.simulate_targets([fights.TARGETS[b][-1] for b in fights.NAMES])
        self.assertEqual(len(captures),19)
        self.assertFalse(fights.bank(fights.DEFAULT).exists())
        for boss,run in captures:
            rec = report.read(run/"combat"/(report.REPORT+".json"))
            self.assertEqual(rec["spec"]["boss"],boss)
            self.assertEqual(rec["sent"],0)
            self.assertEqual(rec["added"],0)
            self.assertGreater(rec["decisions"],0)
            self.assertTrue((run/"isolated/motions.sqlite3").is_file())
            if boss == "emma":
                self.assertEqual(report.verify(run),rec)
        self.assertFalse(report.status())
