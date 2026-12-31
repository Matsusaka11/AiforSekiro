"""Byte-level fixtures and offline route changes. No process access or OS input."""
from contextlib import redirect_stdout,redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

from .control_fixtures import OfflineControlCase
from . import encounters as fights, encounter_training as training
from . import sekiro106 as game, teacher_live as live, teacher_stream as stream
from .test_sekiro106 import Scene


def scene_for(actor):
    scene = Scene()
    f = fights.BY_ENTITY[actor]
    gauge_target = f.primary if f.kind=="puzzle" else actor
    scene.gauge(0,dict(f.actors)[gauge_target])
    scene.put(scene.normal+0x1A24,"I",actor)
    scene.put(scene.tomoe+0x1A24,"I",f.primary if f.kind=="puzzle" else 91000)
    return scene,game._Reflection(scene.read,scene.base,boss=fights.AUTO)


def hint(scene,actor):
    scene.put(scene.base+game.GAME_DATA,"Q",0x200000)
    scene.put(0x200000+0xC0,"I",actor)


class RoutingTests(OfflineControlCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))/"outputs"
        self.enterContext(patch.object(fights,"ROOT",self.root))

    def test_real_identity_table_all_gauges_and_libraries(self):
        self.assertEqual(len(fights.ALL),19)
        self.assertEqual(len(set(fights.bank(b) for b in fights.NAMES)),19)
        self.assertEqual(len(fights.GAUGE_OWNERS),22)
        for actor,f in fights.BY_ENTITY.items():
            if actor not in fights.TARGETS[f.key]:
                continue
            with self.subTest(enemy=f.key,actor=actor):
                scene,reader = scene_for(actor)
                state = reader.sample()
                self.assertEqual(state["target_id"],actor)
                self.assertEqual(state["enemy_xyz"],(4,-5,6))
                self.assertEqual(fights.identify([state]),f.key)
                self.assertEqual(fights.identify([dict(target_id=a) for a in fights.TARGETS[f.key]]),f.key)
                bank = fights.bank(f.key)
                self.assertEqual(fights.bank_owner(bank),f.key)
                self.assertEqual(training.inspect(f.key),(0,False))
                reader.boss = f.key
                scene.put(scene.normal+0x5080,"3f",3.,8.,1.)
                scene.calls.clear()
                self.assertEqual(reader.sample()["enemy_xyz"],(3,8,1))
                self.assertNotIn((scene.world+0x1C8,4),scene.calls)
        self.assertFalse(self.root.exists())

    def test_all_foreign_combinations_and_unknown_ids_are_rejected(self):
        for boss in fights.NAMES:
            for other in fights.NAMES:
                path = fights.bank(other)/"exploration.sqlite3"
                if boss==other:
                    fights.check_destination(boss,path)
                else:
                    with self.subTest(boss=boss,other=other),self.assertRaisesRegex(ValueError,"不同"):
                        fights.check_destination(boss,path)
        with self.assertRaisesRegex(ValueError,"未确认"):
            fights.identify([dict(target_id=1)])
        with self.assertRaises(ValueError):
            fights.bank("auto")

    def test_stale_last_boss_does_not_choose_a_missing_or_foreign_enemy(self):
        for a,b in ((1500800,2500850),(1700800,1700850),(1110801,1120830)):
            scene,reader = scene_for(a)
            hint(scene,b)
            self.assertEqual(reader.sample()["target_id"],a)
            reader.boss = fights.key(a)
            scene.put(scene.normal+0x1A24,"I",b)
            with self.assertRaisesRegex(game.NoState,"changed_character"):
                reader.sample()
            with self.assertRaisesRegex(game.NoState,"different_boss"):
                reader.sample()
            scene.put(scene.tomoe+0x1A24,"I",a)
            reader.boss = fights.AUTO
            with self.assertRaisesRegex(game.NoState,"ambiguous_target"):
                reader.sample()
            self.assertIsNone(reader.cached)

    def test_loaded_forms_same_gauge_distinct_phases_never_change_bank(self):
        for boss in ("inner_genichiro","butterfly"):
            first,second = fights.TARGETS[boss]
            scene,reader = scene_for(first)
            scene.put(scene.tomoe+0x1A24,"I",second)
            with self.assertRaisesRegex(game.NoState,"ambiguous_target"):
                reader.sample()
            hint(scene,first)
            a = reader.sample()
            reader.boss = boss
            hint(scene,second)
            b = reader.sample()
            self.assertEqual((a["target_id"],b["target_id"]),(first,second))
            self.assertEqual(b["enemy_xyz"],(7,8,-9))
            self.assertEqual(fights.identify([a,b]),boss)
            # A dead outgoing actor cannot be restored by a stale hint.
            reader.cached = None
            hint(scene,first)
            scene.put(scene.normal+0x4130,"i",0)
            self.assertEqual(reader.sample()["target_id"],second)

    def test_wait_requires_two_different_ticks_and_restarts_after_gap(self):
        window = Mock()
        window.foreground.return_value = 13
        reader = Mock(hwnd=13)
        def seen(actor,tick):
            return dict(target_id=actor,state_tick=tick)
        reader.sample.side_effect = [seen(1110800,1),seen(1110800,1),game.NoState("focus_lost"),
                                     seen(1110800,2),seen(2500850,3),seen(2500850,4)]
        with patch.object(live,"Sekiro106",return_value=reader):
            selected,state = live.wait_for_fight(window, None, sleep=Mock())
        self.assertIs(reader,selected)
        self.assertEqual(reader.sample.call_count,6)
        self.assertEqual((state["target_id"],state["state_tick"]),(2500850,4))

    def test_puzzle_counter_never_supplies_a_physical_position_and_pair_stays_pinned(self):
        scene,reader = scene_for(2000801)
        scene.character(0xA0000,2000804,(2,2,3),40,(5,20),.2)
        scene.put(scene.entries,"Q",0xA0000)
        a = reader.sample()
        self.assertEqual((a["target_id"],a["gauge_target_id"],a["enemy_xyz"]),(2000804,2000800,(2,2,3)))
        self.assertEqual(a["loaded_others"][0]["entity_id"],2000801)
        scene.put(0xA0000+0x4130,"I",0)
        b = reader.sample()
        self.assertEqual((b["target_id"],b["enemy_hp"]),(2000801,80))
        self.assertEqual(fights.identify([a,b]),"monkeys")
        scene.put(scene.normal+0x4130,"I",0)
        with self.assertRaisesRegex(game.NoState,"character_absent"):
            reader.sample()
        with self.assertRaisesRegex(ValueError,"共享血条"):
            fights.identify([dict(target_id=2000800)])
        scene,reader = scene_for(1700850)
        scene.put(scene.tomoe+0x1A24,"I",1700852)
        sample = reader.sample()
        self.assertEqual(sample["target_id"],1700850)
        self.assertEqual(sample["loaded_others"][0]["entity_id"],1700852)
        scene.put(scene.tomoe+0x4130,"I",0)
        self.assertFalse(reader.sample()["loaded_others"])

    def test_single_owner_can_review_and_accept_a_stop_between_fights(self):
        root = self.root/"teacher-live"
        with stream.foreground_session(root) as stop:
            self.assertTrue(stream.busy_for_maintenance(root))
            with stop.reviewing():
                self.assertFalse(stream.busy_for_maintenance(root))
                with self.assertRaisesRegex(ValueError,"已有"):
                    with stream.foreground_session(root):
                        self.fail("second owner")
                stream.request_guard_stop(root)
                self.assertTrue(stop())
            self.assertTrue(stream.busy_for_maintenance(root))
        self.assertFalse(stream.busy_for_maintenance(root))

    def test_poll_drops_authorization_before_confirming_an_exit(self):
        reader = Mock(auto_route=True)
        pipe = stream._Pipe()
        pipe.active.set()
        pipe.track.interrupted = False
        times = [0]
        reasons = iter(["no_unique_gauge"]*15+["focus_lost"]*10+["different_boss"]*20)
        def sample():
            raise game.NoState(next(reasons))
        reader.sample.side_effect = sample
        def advance(_):
            self.assertFalse(pipe.active.is_set())
            if times[0] < 2900_000_000:
                self.assertIsNone(pipe.finish_reason)
            times[0] += 100_000_000
        with patch.object(stream.time,"perf_counter_ns",side_effect=lambda:times[0]), \
             patch.object(stream.time,"sleep",side_effect=advance):
            pipe.poll(reader)
        self.assertEqual(pipe.finish_reason,"boss_change")
        self.assertFalse(pipe.active.is_set())
        self.assertEqual(pipe.sampling_counts["different_boss"],6)

    def mock_capture(self,targets,*,postflight=False):
        from .exploration_memory import load
        self.enterContext(redirect_stdout(StringIO()))
        for name in ("SekiroWindow","capture_class"):
            self.enterContext(patch.object(live,name))
        if not postflight:
            self.enterContext(patch.object(live,"_finish"))
        self.loads = self.enterContext(patch("enemy_vision.exploration_memory.load",wraps=load))
        self.wait = self.enterContext(patch.object(live,"wait_for_fight"))
        self.records = self.enterContext(patch.object(live,"record"))
        self.readers = [FakeReader() for _ in targets]
        self.wait.side_effect = [(r,dict(target_id=target)) for r,target in zip(self.readers,targets)]
        self.records.side_effect = [dict(frames=2,samples=5,observed_fps=60,observed_sample_hz=240,
                state_quality=stream.StateQuality().counts,
                stop_reason="stop_file" if i==len(targets)-1 else "boss_change") for i in range(len(targets))]

    def test_recovery_trial_is_selected_per_arena_without_changing_the_bank(self):
        from . import arena_memory
        from .test_arena_escape import plan
        saved = plan()
        self.mock_capture([fights.MONK,fights.GENICHIRO,fights.PRIMARY["true_monk"]])
        with patch.object(arena_memory,"prepare",side_effect=lambda boss:
                          saved if boss=="monk" else arena_memory.combine(boss,[])):
            live.main(["--live"])
        first,roof,empty=[c.kwargs for c in self.records.call_args_list]
        self.assertTrue(all(c["reflection"]["combat"] for c in (first,roof,empty)))
        self.assertNotIn("recovery",saved)
        self.assertEqual(first["wall_plan"],arena_memory.with_recovery(saved,local=True))
        self.assertIn("local",first["wall_plan"])
        self.assertIsNone(roof["wall_plan"])
        self.assertNotIn("recovery",empty["wall_plan"])
        self.assertTrue(empty["wall_plan"]["collect_local"])
        self.assertEqual(self.loads.call_args_list[0].args[0],fights.bank("monk")/"exploration.sqlite3")

    def test_independent_student_and_scores_return_only_for_the_same_fight(self):
        from .action_store import companion
        from .action_validation import bundle
        from .exploration_memory import _commit
        from .motion_memory import remember
        from .test_action_groups import item,raw
        from .test_monk_transfer import synthetic_capture
        actor = 2500850
        self.mock_capture([actor,1500800,1110800,actor])
        folder = fights.bank("true_monk")
        catalog = folder/"motions.sqlite3"
        for uid in ("one","two"):
            source,*_ = synthetic_capture(self.root,uid,actor,stable_lock=True)
            parts = [item(uid,i,target=actor) for i in range(2)]
            remember(catalog,uid,raw(parts),source=source,context={"mode":"recorded"},
                     controls=True,grouping=(companion(catalog),parts))
        self.assertIn("完成",training.bootstrap(catalog))
        self.assertTrue(bundle(catalog).is_dir())
        self.assertEqual(training.inspect("true_monk",verify_model=True)[:2],(2,True))
        score = dict(target_id=actor,run_id="one",episode=1,frame=1,action="attack",
                     exclusion=None,context="near",reward=.625)
        _commit(folder/"exploration.sqlite3",[score],"verified_live")
        live.main(["--live"])
        opts = [record.kwargs for record in self.records.call_args_list]
        self.assertEqual([q["learning"]["near"]["attack"] for q in opts],
                         [[1,.625],[0,0],[0,0],[1,.625]])
        self.assertEqual([q.get("motion_learning") is not None for q in opts],[True,False,False,True])
        self.assertEqual(opts[0]["motion_learning"]["model"],opts[3]["motion_learning"]["model"])
        # Copying an otherwise valid SQLite file to another opponent must fail closed.
        foreign = fights.bank("owl")
        foreign.mkdir()
        (foreign/"exploration.sqlite3").write_bytes((folder/"exploration.sqlite3").read_bytes())
        with self.assertRaisesRegex(ValueError,"其他敌人"):
            training.inspect("owl")

    def test_review_stop_never_restarts_and_a_new_session_has_no_stale_stop(self):
        self.mock_capture([1100800,1500800])
        original = stream._StopSignal.reviewing
        def stop_now(signal):
            stream.request_guard_stop(signal.root)
            return original(signal)
        with patch.object(stream._StopSignal,"reviewing",stop_now):
            live.main(["--live"])
        self.assertEqual(self.records.call_count,1)
        self.assertFalse(self.readers[1].closed)
        live.main(["--live"])
        self.assertEqual(self.records.call_count,2)
        self.assertEqual(self.records.call_args.kwargs["boss"],"monk")

    def test_real_scoring_logic_for_all_physical_actors(self):
        from . import test_exploration_learning as fixtures
        from .exploration_learning import RoundTeacher
        from .exploration_memory import _commit,load
        from .test_recording import shot
        for boss,actors in fights.TARGETS.items():
            scores = fights.bank(boss)/"exploration.sqlite3"
            for target in actors:
                uid = "trial-"+str(target)
                def frame(*a):
                    return dict(shot(*a),target_id=target,run_id=uid)
                def change(t):
                    return dict(target_id=target,run_id=uid,enemy_hp=9800 if t>400 else 10000)
                teacher = RoundTeacher(keep_rows=True,target=fights.PRIMARY[boss])
                with self.subTest(actor=target),patch.object(fixtures,"shot",side_effect=frame):
                    fixtures.trace(teacher=teacher,change=change)
                    self.assertEqual(teacher.finish()["counts"]["scored"],1)
                    receipt = teacher.rows[0]
                    self.assertEqual(receipt.get("target_id",fights.GENICHIRO),target)
                    self.assertEqual(receipt["reward"],.8)
                    self.assertFalse(receipt["exclusion"])
                    if target!=fights.GENICHIRO:
                        self.assertEqual(receipt["terms"]["wall"],0)
                    self.assertEqual(_commit(scores,[receipt],"verified_live")["added"],1)
            training.inspect(boss)
            self.assertEqual(load(scores)["near"]["attack"][0],len(actors))

    def test_simulation_no_live_input_and_stop_during_wait_never_opens_a_bank(self):
        self.mock_capture([1000900])
        live.main(["--simulate"])
        self.assertEqual(self.records.call_args.kwargs["reflection"]["binding"],"simulate")
        self.assertNotIn("auto_foreground",self.records.call_args.kwargs)
        self.assertNotIn("practice_loop",self.records.call_args.kwargs)
        self.wait.side_effect = [(None,None)]
        live.main(["--live"])
        self.assertEqual(self.loads.call_count,1)
        self.assertEqual(self.records.call_count,1)

    def test_reject_manual_model_or_bank_before_capture(self):
        with patch.object(live, "SekiroWindow") as camera, redirect_stderr(StringIO()):
            for flag in ("--weapon-model","--motion-model","--explore-memory","--boss",
                         "--sequence-trial","--guard-study","--guard-timing","--battle-guard"):
                with self.subTest(flag=flag),self.assertRaises(SystemExit):
                    live.main(["--live",flag,"manual"])
            camera.assert_not_called()


class FakeReader:
    def __init__(self):
        self.boss = fights.AUTO
        self.closed = False

    def pin(self,boss):
        if self.boss!=fights.AUTO:
            raise AssertionError("reused an earlier encounter")
        self.boss = boss

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.closed = True
