"""Causal pressure behavior. No native key injection or live recordings."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .exploration import Explorer, UNCERTAIN_RED
from .exploration_insights import pressure_counts
from .exploration_learning import (RIPOSTE_VERSION, RoundTeacher, empty_totals, probabilities)
from .exploration_memory import _commit, load, load_perils
from .exploration_policy import OPENING
from .guard_control import MS
from .pressure import NEXT_MS, PressureWatch
from .test_exploration import scene, view
from .test_peril_memory import trial


BRIGHT = (160,1300,68,208)
QUIET = (38,6,3,204)


class PressureTests(unittest.TestCase):
    def setUp(self):
        self.w = PressureWatch()
        self.g = dict(request="wait",held_after=False,student_suggest=False)
        self.p = dict(frame=0,source_ns=0,segment=1,action="attack",result="sent",context="near")
        self.k = dict(frame=0,down=True,key="left",result="sent",end_ns=5*MS)
        self.w.accept(self.p,self.g,[self.k])

    def advance(self,stop,**opts):
        for t in range(int(self.w.previous/MS)+20,stop+1,20):
            sig = self.w.observe(scene(t,**opts),t,None,cached=QUIET)
        return sig

    def test_receipt_required_and_real_guard_owns_next_contact(self):
        for key in (dict(self.k,down=False),dict(self.k,frame=2),dict(self.k,result="simulated")):
            with self.assertRaises(ValueError):
                self.w.accept(self.p,self.g,[key])
        self.advance(400)
        self.w.accept(dict(self.p,result="idle",action=None),dict(self.g,request="press"),[])
        self.assertIsNone(self.w.observe(scene(420),420,None,cached=BRIGHT))
        self.w.accept(dict(self.p,result="blocked"),self.g,[])
        self.assertIsNone(self.w.anchor)

    def test_posture_cross_check_does_not_use_future_or_another_track(self):
        p = dict(kind="plan",segment=2,pressure=dict(phase="enemy_deflect",anchor=8,frame=32,
                                                    receipt_ns=0,confirmed_ns=500*MS))
        states = [dict(segment=2,sample_ns=t*MS,enemy_posture=post,coordinate_status="valid")
                  for t,post in ((460,400),(480,339),(500,340),(501,200))]
        def peak():
            return pressure_counts([p],states)["deflections"][0]["posture_event"]
        self.assertEqual(peak(),dict(drop=61,before_ms=20.))
        states[0]["segment"]=1
        self.assertIsNone(peak())
        states[0].update(segment=2,sample_ns=454*MS)
        self.assertIsNone(peak())
        states[0].update(coordinate_status="invalid",sample_ns=460*MS)
        self.assertIsNone(peak())
        states[:] = [dict(segment=2,sample_ns=t*MS,coordinate_status="valid",enemy_posture=300)
                     for t in range(380,501,10)]
        self.assertEqual(peak(),dict(drop=0,before_ms=None))
        states[1].update(coordinate_status="pending",enemy_posture=999)
        states[0]["enemy_posture"]=360
        self.assertEqual(peak(),dict(drop=60,before_ms=100.))
        states[2]["coordinate_status"]="pending"
        self.assertIsNone(peak())

    def test_orange_at_reticle_pauses_one_exchange_and_prevents_a_second_press(self):
        self.advance(400)
        self.assertEqual(self.w.observe(scene(420),420,None,cached=BRIGHT)["phase"],"possible")
        second = self.w.observe(scene(440),440,None,cached=BRIGHT)
        self.assertEqual((second["phase"],second["anchor"]),("enemy_deflect",0))
        self.assertEqual(self.advance(1020)["phase"],"yield")
        self.assertIsNone(self.advance(1040))
        self.assertIsNone(self.w.anchor)
        self.assertEqual(pressure_counts([dict(kind="plan",pressure=second)])["deflections"][0]["attack"],0)

    def test_guard_sparks_cannot_be_reused_and_no_duplicate_or_missing_pair_can_confirm(self):
        for t in range(20,241,20):
            sig = self.w.observe(scene(t),t,lambda:self.fail("read a residual spark"))
            self.assertEqual(sig["phase"],"recover")
        for t,change in ((260,dict()),(280,dict(sample_ns=None)),(300,dict()),
                         (320,dict(lock=(480,285))),(340,dict()),(360,dict(sample_ns=400*MS)),
                         (380,dict()),(400,dict()),(420,dict()),(440,dict(view=view(distance=2.6)))):
            sig = self.w.observe(scene(t,**change),t,None,cached=BRIGHT,duplicate=t==400)
            self.assertNotEqual(sig["phase"],"enemy_deflect")
        self.assertEqual(self.advance(600)["phase"],"recover")
        self.assertEqual(self.advance((NEXT_MS["near"]+24)//20*20)["phase"],"ready")

    def test_only_same_armed_continuous_close_combat_carries_pressure(self):
        for f in (scene(20,segment=2),scene(20,warn=UNCERTAIN_RED),scene(20,warn=.83),
                  scene(20,view=view(distance=3.)),scene(100)):
            self.w.accept(self.p,self.g,[self.k])
            self.assertIsNone(self.w.observe(f,1,None,cached=BRIGHT))
            self.assertIsNone(self.w.anchor)
        self.w.accept(self.p,self.g,[self.k])
        self.assertIsNone(self.advance(1520))

    def test_new_receipt_cannot_hide_a_late_flare_from_the_previous_strike(self):
        self.advance(620)
        self.w.arm(620,1,620*MS,625*MS,"pressure")
        self.assertEqual(self.w.observe(scene(640),640,None,cached=BRIGHT)["phase"],"possible")
        sig = self.w.observe(scene(660),660,None,cached=BRIGHT)
        self.assertEqual((sig["phase"],sig["anchor"],sig["receipt_ns"]),("enemy_deflect",0,5*MS))
        self.assertEqual(self.advance(1100)["phase"],"yield")

    def test_high_attack_intent_is_not_a_repeated_click_on_the_same_receipt(self):
        for context,delay in NEXT_MS.items():
            self.w.accept(dict(self.p,context=context),self.g,[self.k])
            due = (delay+5+19)//20*20
            self.assertEqual(self.advance(due-20)["phase"],"recover")
            sig = self.advance(due)
            self.assertEqual(sig["phase"],"ready")
            self.w.accept(dict(self.p,action=None,result="idle",choice="wait"),self.g,[])
            self.assertIsNone(self.w.anchor)
        q = dict(kind="plan",frame=620,context="pressure",pressure=dict(sig,frame=620),
                 source_ns=1000*MS,choice="attack",result="sent")
        with self.assertRaises(ValueError):
            pressure_counts([q,q])

    def choose(self,phase="ready",**options):
        x = Explorer(7,weights=OPENING)
        x.step(**scene(0))
        return x.step(**scene(20,**options),pressure=dict(phase=phase))

    def test_follow_up_has_separate_probability_and_defense_still_wins(self):
        p = self.choose(threat=.8,sweep=True,score=.19)
        self.assertEqual((p["context"],p["action"],p["probabilities"]["attack"]),("pressure","attack",.97))
        for change in (dict(guard=True),dict(warn=.9),dict(warn=UNCERTAIN_RED),dict(busy=True),
                       dict(view=None),dict(view=view(77.8)),dict(lock=None),dict(sample_ns=None),
                       dict(view=view(distance=2.7)),dict(height=1.3),dict(sample_ns=25*MS)):
            self.assertIsNone(self.choose(**change)["action"])
        for phase in ("recover","possible","enemy_deflect","yield"):
            self.assertIsNone(self.choose(phase)["action"])
        self.assertEqual(self.choose("yield",guard=True)["state"],"defend")

    def test_old_book_preserves_existing_peril_ids_and_weights(self):
        teach = trial()
        with TemporaryDirectory() as d:
            path = Path(d)/"old.db"
            _commit(path,teach.rows,"fixture",version=RIPOSTE_VERSION)
            self.assertEqual(load_perils(path),teach.perils)
            self.assertEqual(load(path)["pressure"],dict(attack=[0,0.],wait=[0,0.]))
        levels = empty_totals()
        levels["pressure"]["attack"]=[16,-16.]
        updated = probabilities(levels)
        self.assertLess(updated["pressure"]["attack"],.97)
        self.assertEqual(updated["near"],probabilities(empty_totals())["near"])
        old = deepcopy(levels)
        old.pop("pressure")
        with self.assertRaisesRegex(ValueError,"场景不完整"):
            RoundTeacher(old)


if __name__=="__main__":
    unittest.main()
