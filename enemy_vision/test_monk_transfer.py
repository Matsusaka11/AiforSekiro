"""Isolated transfer fixtures. Never read a process or send a real game input."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2

from . import arena,encounters as fights,encounter_training as training,teacher_live,transfer_report
from .action_store import companion
from .action_validation import bundle,load_check
from .exploration import Explorer
from .exploration_learning import reward
from .exploration_memory import motion_snapshot
from .exploration_policy import OPENING
from .motion_memory import remember
from .sekiro106 import _Reflection,NoState
from .test_action_groups import item,raw
from .test_combat_filter import combat
from .test_exploration import scene
from .test_exploration_learning import sample
from .test_sekiro106 import Scene
from .test_recording import shot,state


MONK = fights.MONK


def synthetic_capture(root,uid,target,*,stable_lock=False):
    run = root/"teacher-live"/uid
    (run/"teacher").mkdir(parents=True)
    (run/"student").mkdir()
    frames = [dict(shot(i,40+17*i),target_id=target,run_id=uid,image=f"{i:08d}.jpg") for i in range(65)]
    states = [dict(state(i//4,i*4,1.5),target_id=target,run_id=uid) for i in range(1,290)]
    for f in frames:
        pixels = combat()
        # The stable variant stays clear of the blade and inside the detector's size range.
        cv2.circle(pixels,(508,215) if stable_lock else (480,220),2 if stable_lock else 3,(250,250,250),-1)
        cv2.line(pixels,(460,280),(395+f["frame"]%30*4,158),(180,10,240),6)
        (run/"student"/f["image"]).write_bytes(cv2.imencode(".jpg",pixels)[1].tobytes())
    for name,rows in (("frames",frames),("positions",states)):
        (run/"teacher"/(name+".jsonl")).write_text("".join(json.dumps(q)+"\n" for q in rows),encoding="utf8")
    meta = dict(run_id=uid,frames=len(frames),samples=len(states),backend="wgc",nominal_fps=60,boss=fights.key(target))
    (run/"session.json").write_text(json.dumps(meta),encoding="utf8")
    return run,meta,frames,states

class MibuTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))/"outputs"
        self.enterContext(patch.object(fights,"ROOT",self.root))
        self.folder = fights.bank("monk")
        self.memory = self.folder/"motions.sqlite3"
        self.scores = self.folder/"exploration.sqlite3"

    def test_unique_gauge_and_selected_identity_stay_pinned(self):
        game = Scene()
        reader = _Reflection(game.read,game.base,boss="monk")
        with self.assertRaisesRegex(NoState,"different_boss"):
            reader.sample()
        game.gauge(0,905000)
        with self.assertRaisesRegex(NoState,"different_boss"):
            game.reader.sample()
        with self.assertRaisesRegex(NoState,"character_absent"):
            reader.sample()
        game.character(game.normal,MONK,(-185.,-392.,1394.),70,(20,500),.5)
        self.assertEqual(reader.sample()["target_id"],MONK)
        game.gauge(1,907100)
        with self.assertRaisesRegex(NoState,"different_boss"):
            reader.sample()
        self.assertIsNone(reader.cached)
        game.gauge(1,907100,-1)
        game.gauge(0,905000,-1)
        with self.assertRaisesRegex(NoState,"no_unique_gauge"):
            reader.sample()

    def test_unknown_walls_do_not_disable_attack_or_turn_into_a_penalty(self):
        wolf = (-186.,-392.,1394.)
        near = arena.locate(MONK,wolf,(-184.5,-392.,1394.))
        far = arena.locate(MONK,wolf,(-181.,-392.,1394.))
        self.assertIsNone(arena.locate(fights.GENICHIRO,wolf,(-181.,-392.,1394.)))
        self.assertIsNone(arena.locate(MONK,wolf,(-501.,-392.,1394.)))
        self.assertIsNone(arena.locate(9999999,wolf,(-181.,-392.,1394.)))
        self.assertEqual(near.project("W"),(None,None))
        self.assertFalse(near.risk())
        self.assertIsNone(far.steer())
        for view,expect in ((near,"attack"),(far,"approach")):
            explorer = Explorer(20,weights=OPENING)
            decisions = [explorer.step(**scene(t,view=view)) for t in range(0,3000,20)]
            self.assertIn(expect,[d.get("action") for d in decisions])
            self.assertFalse(any(d.get("action")=="escape" or d.get("clearance") is not None
                                 or d.get("risk") is not None for d in decisions))
        a = sample(0,target_id=MONK,wolf_xyz=wolf,enemy_xyz=(-181.,-392.,1394.))
        b = dict(a,wolf_xyz=(-185.,-392.,1394.))
        with patch("enemy_vision.exploration_learning.margins",side_effect=AssertionError("rooftop")):
            terms = reward("approach",a,b,0.)["terms"]
        self.assertEqual(terms["wall"],0)
        self.assertEqual(terms["reach"],0)

    def test_known_banks_cannot_be_mixed_in_either_direction(self):
        old = fights.bank("genichiro")/"motions.sqlite3"
        with self.assertRaisesRegex(ValueError,"不同"):
            fights.check_recording({},[dict(target_id=MONK)],old)
        with self.assertRaisesRegex(ValueError,"不同"):
            fights.check_recording({},[dict(target_id=fights.GENICHIRO)],self.memory)
        with self.assertRaisesRegex(ValueError,"其他敌人"):
            fights.identify([dict(target_id=MONK),dict(target_id=fights.GENICHIRO)])
        with self.assertRaisesRegex(ValueError,"配置"):
            fights.check_recording(dict(boss="monk"),[dict(target_id=fights.GENICHIRO)])
        with redirect_stderr(StringIO()),patch.object(teacher_live,"SekiroWindow") as native:
            for opts in (["--boss","monk","--action-memory",str(old)],
                         ["--explore-memory",str(self.scores)]):
                with self.assertRaises(SystemExit):
                    teacher_live.main(["--live",*opts])
            native.assert_not_called()

    def capture(self,uid,target):
        return synthetic_capture(self.root,uid,target,stable_lock=True)

    def save_synthetic(self,uid,target=MONK):
        run,_,_,_ = self.capture(uid,target)
        parts = [item(uid,i,target=target) for i in range(2)]
        return remember(self.memory,uid,raw(parts),source=run,context={"mode":"recorded"},
                        controls=True,grouping=(companion(self.memory),parts))

    def test_cross_run_student_is_trained_verified_and_reopened_in_isolation(self):
        old = fights.bank("genichiro")/"motions.sqlite3"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"untouched")
        self.save_synthetic("one")
        self.assertIn("等待",training.bootstrap(self.memory))
        self.assertFalse(bundle(self.memory).exists())
        self.save_synthetic("two")
        with redirect_stdout(StringIO()):
            self.assertIn("完成",training.bootstrap(self.memory))
        published = bundle(self.memory)
        self.assertTrue(published.is_dir())
        self.assertEqual(load_check(self.memory,published,"third")[1]["groups"],{"001":"001"})
        with self.assertRaisesRegex(ValueError,"参与"):
            load_check(self.memory,published,"one")
        initial = motion_snapshot(self.scores,self.memory,target=MONK)
        self.assertEqual(initial["labels"],{"001":"A001"})
        self.assertFalse(initial["references"])
        self.assertFalse(self.scores.exists())
        self.assertEqual(old.read_bytes(),b"untouched")
        self.assertIn("沿用",training.bootstrap(self.memory))
        self.assertEqual(published,bundle(self.memory))

    def test_a_copied_foreign_group_bank_is_rejected(self):
        self.save_synthetic("one",fights.GENICHIRO)
        with self.assertRaisesRegex(ValueError,"其他敌人"):
            training.check_bank(self.folder)

    def test_cold_hud_does_not_show_rooftop_labels(self):
        from . import hud_bridge
        self.assertIsNone(hud_bridge.display_model(None))

    def test_tracking_excludes_blocked_and_unknown_observations(self):
        file = self.root/"plans.jsonl"
        self.root.mkdir()
        p = dict(kind="plan",result="idle",axis=True,distance=2.,lock=[470,150],threat=0.)
        rows = [p,dict(p,axis=False),dict(p,result="blocked"),dict(p,distance=None),
                dict(p,kind="key"),dict(kind="plan",result="idle")]
        file.write_text("".join(json.dumps(q)+"\n" for q in rows),encoding="utf8")
        result = transfer_report.tracking(file)
        self.assertEqual(result["counts"]["frames"],5)
        self.assertEqual(result["observed"],.6)
        self.assertEqual(result["axis_locked"],.5)
        self.assertEqual(result["pair"],.66667)
        self.assertEqual(result["by_range"]["near"],dict(frames=2,seen=1,rate=.5))
        self.assertIsNone(result["by_range"]["far"]["rate"])
        rows = [dict(p,distance=d,axis=d<=3.35) for d in (2.05,2.051,3.35,3.351)]
        file.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
        bands = transfer_report.tracking(file)["by_range"]
        self.assertEqual([b["frames"] for b in bands.values()],[1,2,1])
        self.assertEqual([b["rate"] for b in bands.values()],[1.,1.,0.])

    def test_phase_boundary_waits_for_published_grades_and_excludes_crossing(self):
        from .exploration_review import active_summary
        frames,states,actions,plans = [],[],[],[]
        for i,(episode,hp) in enumerate(((1,900),(1,850),(2,1000),(2,950),(3,1000),(3,800))):
            t = (10+i*20)*1_000_000
            frames.append(dict(frame=i,episode=episode))
            states.append(sample(10+i*20,episode,segment=episode,wolf_hp=hp,target_id=MONK))
            actions.append(dict(kind="decision",frame=i,armed=True,authorization=1,
                                source_ns=t,result="wait",request="wait"))
            plans.append(dict(kind="plan",frame=i,authorization=1,source_ns=t,result="idle"))
        def measure():
            active = active_summary(states,actions,plans)
            return transfer_report.phases(frames,states,actions,plans,rounds,active)
        rounds = [dict(episode=i,prior_trials=0) for i in range(1,4)]
        self.assertEqual(measure()["intervals"],{})
        rounds[-1]["prior_trials"] = 1
        p = measure()
        self.assertEqual(p["first_update"],3)
        a,b = p["intervals"]["before"],p["intervals"]["after"]
        self.assertEqual((a["seconds"],b["seconds"]),(.06,.02))
        self.assertEqual((a["counts"]["wolf_loss"],b["counts"]["wolf_loss"]),(100,200))
        self.assertEqual(p["bars_per_minute"]["wolf"],180.)
        states[0]["wolf_max_hp"] += 1
        self.assertIsNone(measure()["bars_per_minute"]["wolf"])
