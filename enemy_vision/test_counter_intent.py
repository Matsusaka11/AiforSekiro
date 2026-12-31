"""Synthetic footage, synthetic feedback and temporary stores only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .counter_intent import CounterWatch, flash
from .explore_input import buttons
from .exploration import Explorer, UNCERTAIN_RED
from .exploration_insights import counter_counts, draw_changes, reward_changes
from .exploration_learning import LEGACY_VERSION, RoundTeacher, empty_totals, probabilities
from .exploration_memory import _commit, load
from .exploration_policy import KEYMAP, OPENING
from .guard_control import MS
from .test_exploration import scene, view
from .test_exploration_learning import trace


def flare_image():
    im = np.zeros((540,960,3),np.uint8)
    im[222:228,120:840] = [30,172,251]
    return im


def command(**kwargs):
    plan = dict(kind="plan",frame=1,source_ns=0,segment=1,action=None,choice=None,result="idle")
    plan.update(kwargs)
    return plan


class WatchTests(unittest.TestCase):
    def setUp(self):
        self.w = CounterWatch()
        self.guard = dict(request="press",result="sent",send_end_ns=10*MS)
        self.hold = dict(request="wait",result="wait")
        self.key = dict(frame=1,key="space",down=True,result="sent",end_ns=10*MS)
        self.step = command(action="step",result="sent")

    def test_confirmed_buttons_and_key_receipts(self):
        self.assertEqual(buttons("step",None),("space",))
        self.assertEqual(buttons("jump",None),("W","shift"))
        with self.assertRaises(TypeError):
            buttons("jump", None, legacy=True)
        self.assertEqual(buttons("thrust",None),("left",))
        for p in (command(choice="step"),command(action="step",result="proposal"),
                  command(action="jump",result="sent"),command(action="step",result="blocked")):
            self.w.accept(p,self.hold,[self.key])
            self.assertIsNone(self.w.context)
        for key in (dict(self.key,down=False),dict(self.key,frame=0),dict(self.key,key="shift")):
            with self.assertRaises(ValueError):
                self.w.accept(self.step,self.hold,[key])
        self.w.accept(self.step,self.hold,[self.key])
        self.assertEqual(self.w.context,"after_mikiri")
        self.w.accept(command(result="blocked"), self.guard,[])
        self.assertIsNone(self.w.context)

    def test_two_distinct_flare_frames_after_the_button(self):
        image = flare_image()
        sunset = image.copy()
        sunset[226:] = [30,172,251]
        self.assertEqual(flash(sunset)[0],0)
        self.assertGreaterEqual(flash(image)[0],95)
        self.w.accept(command(),self.guard,[])
        for t in (20,40,60,80,100,120,140):
            p = self.w.observe(scene(t),t,image if t!=100 else sunset)
            self.assertEqual(p["phase"],"ready" if t==140 else "watch")
        self.assertEqual(p["contact_ns"],120*MS)
        self.assertEqual(p["confirmed_ns"],140*MS)
        self.assertEqual(self.w.observe(scene(170),170,None)["phase"],"ready")
        self.w.accept(command(choice="wait"),self.hold,[])
        self.assertIsNone(self.w.observe(scene(180),180,None))

    def test_one_sided_and_delayed_flashes_are_ignored(self):
        image = flare_image()
        image[:,:480] = 0
        self.w.accept(command(),self.guard,[])
        for t in range(20,381,20):
            p = self.w.observe(scene(t),t,image if t<360 else flare_image())
            self.assertNotIn("confirmed_ns",p)
        self.assertEqual(p["phase"],"no_flash")
        self.assertIsNone(self.w.context)

    def test_rapid_riposte_waits_for_the_second_image_but_not_an_extra_cooldown(self):
        w = CounterWatch()
        w.accept(command(),self.guard,[])
        w.observe(scene(40),2,None)
        self.assertEqual(w.observe(scene(80),3,flare_image())["phase"],"watch")
        self.assertEqual(w.observe(scene(97),4,flare_image())["phase"],"ready")
        w.accept(command(choice="attack"),self.hold,[])
        self.assertIsNone(w.observe(scene(113),5,flare_image()))

    def test_one_duplicate_does_not_turn_a_single_flare_into_a_match(self):
        self.w.accept(command(),self.guard,[])
        self.w.observe(scene(40),2,None)
        self.w.observe(scene(80),3,flare_image())
        p = self.w.observe(scene(100),4,None,duplicate=True)
        self.assertNotIn("confirmed_ns",p)
        self.assertNotIn("confirmed_ns",self.w.observe(scene(120),5,flare_image()))

    def test_gap_warning_and_new_segment_clear_the_previous_receipt(self):
        for tick in (scene(130),scene(90,segment=2),scene(90,warn=UNCERTAIN_RED),scene(90,warn=.8),scene(80)):
            self.w.accept(command(),self.guard,[])
            self.w.observe(scene(40),2,None)
            self.w.observe(scene(80),3,flare_image())
            self.w.observe(tick,4,flare_image())
            self.assertIsNone(self.w.context)

    def test_step_requires_close_rebound_and_recovery_before_a_decision(self):
        self.w.accept(self.step,self.hold,[self.key])
        for t in range(20,2161,20):
            d = 3.2 if t<200 or t>=1400 else (.95 if t<320 else 1.6)
            p = self.w.observe(scene(t,view=view(distance=d)),t,None)
            self.assertEqual(p["phase"],"watch" if t<420 else "confirmed" if t<1610
                             else "ready" if t<=2140 else "expired")
        self.assertIsNone(self.w.context)

    def test_no_contact_no_rebound_or_airborne_does_not_qualify(self):
        for data in (dict(view=view(distance=1.6)),dict(view=view(distance=.90)),
                     dict(view=view(distance=1.),height=.8),dict(view=None,sample_ns=None)):
            self.w.accept(self.step,self.hold,[self.key])
            for t in range(20,900,20):
                p = self.w.observe(scene(t,**data),t,None)
                self.assertFalse(p and "confirmed_ns" in p)
            self.assertIsNone(self.w.context)


class DecisionTests(unittest.TestCase):
    def decision(self,group="after_deflect",seed=1,phase="ready",**options):
        e = Explorer(seed,weights=OPENING)
        e.step(**scene(0))
        return e.step(**scene(20,**options),counter=dict(context=group,phase=phase))

    def test_short_and_long_action_and_exploratory_wait_are_distinct(self):
        self.assertEqual(self.decision()["action"],"attack")
        self.assertAlmostEqual(self.decision()["intent"],.98)
        p = self.decision("after_mikiri",view=view(distance=3.2))
        self.assertEqual(p["action"],"thrust")
        self.assertAlmostEqual(p["intent"],.93)
        self.assertEqual(self.decision("after_mikiri",seed=2)["choice"],"wait")
        self.assertEqual(self.decision("after_mikiri",seed=0)["action"],"attack")
        self.assertEqual(self.decision("after_mikiri",phase="confirmed")["state"],"counter_pending")

    def test_no_counter_overrides_guard_warning_geometry_or_walls(self):
        for opts in (dict(guard=True),dict(busy=True),dict(view=None),dict(lock=None),
                     dict(view=view(77.8)),dict(warn=.9),dict(view=view(distance=3.5))):
            for group in ("after_deflect","after_mikiri"):
                self.assertIsNone(self.decision(group,**opts).get("choice"))

    def test_only_a_confirmed_riposte_can_ignore_predicted_aggression(self):
        self.assertIsNone(self.decision(sample_ns=None)["action"])
        for opts in (dict(score=.3),dict(axis=False),dict(sweep=True),
                     dict(threat=None),dict(threat=.9),dict(closing=4.)):
            self.assertEqual(self.decision(**opts)["action"],"attack")
            self.assertIsNone(self.decision("after_mikiri",**opts).get("choice"))
        e = Explorer(1,weights=OPENING)
        e.step(**scene(0))
        e.next_try = 600*MS
        cue = dict(context="after_deflect",phase="ready")
        plan = e.step(**scene(20,score=.3,threat=.8),counter=cue)
        self.assertEqual(plan["action"],"attack")
        self.assertFalse(e.step(**scene(40,sweep=True,score=.2),busy=True,ongoing=plan)["cancel"])
        self.assertTrue(e.step(**scene(50,guard=True),busy=True,ongoing=plan)["cancel"])

    def test_charge_tolerates_only_a_single_short_gap_and_never_starts_in_one(self):
        motor = dict(action="thrust",move=None)
        missing = dict(pairing="repeated_tick",view=None,sample_ns=None)
        for condition in (dict(),dict(guard=True),dict(warn=.9),dict(lock=None),dict(sweep=True)):
            e = Explorer(1,weights=OPENING)
            e.step(**scene(0))
            p = e.step(**scene(12,**missing,**condition),ongoing=motor,busy=True)
            self.assertEqual(p["cancel"],bool(condition))
            self.assertTrue(e.step(**scene(24,**missing),ongoing=motor,busy=True)["cancel"])
            self.assertIsNone(self.decision("after_mikiri",**missing)["action"])

    def test_same_draw_control_replays_effects_without_changing_other_choices(self):
        cfg = dict(seed=1,keymap=KEYMAP,opening=OPENING)
        p = command(context="after_deflect",choice="wait",roll=.89,
                    probabilities={"attack":.87,"wait":.13})
        d = draw_changes([p],cfg)
        self.assertEqual(d["changed_by_context"],{"after_deflect":1})
        self.assertEqual(d["changes"][0]["fixed"],"attack")
        self.assertEqual(draw_changes([dict(p,roll=.99)],cfg)["changed"],0)
        with self.assertRaises(ValueError):
            draw_changes([dict(p,roll=.25)],cfg)
        prior = command(context="peril_close",choice="step",probabilities={"jump":.1,"step":.9})
        with self.assertRaisesRegex(ValueError,"抽签值"):
            draw_changes([prior], cfg)

    def test_one_chance_per_anchor_and_counter_completion(self):
        sig = dict(phase="ready",anchor=12,frame=20,context="after_mikiri")
        p = command(frame=20,counter=sig,context="after_mikiri",action="thrust",choice="thrust",result="sent")
        up = dict(kind="key",key="left",frame=20,down=False,reason="guard",result="sent")
        c = counter_counts([p,up])["after_mikiri"]
        self.assertEqual((c["confirmed"],c["attacks"],c["thrusts"],c["completed"]),(1,1,1,0))
        self.assertEqual(counter_counts([p,dict(up,reason="duration")])["after_mikiri"]["thrusts_completed"],1)
        for history in ([p,p],[dict(p,counter=None)],[dict(p,frame=21)]):
            with self.assertRaises(ValueError):
                counter_counts(history)


class LearningTests(unittest.TestCase):
    def test_count_decay_is_not_reported_as_an_effect_of_earned_rewards(self):
        teacher = RoundTeacher()
        first = teacher.begin(1)
        rows = []
        for action in ("approach","wait"):
            teacher.totals["approach"][action][0] += 14
            rows.extend(dict(episode=1,exclusion=None,context="approach",action=action) for _ in range(14))
        teacher.counts["scored"] = len(rows)
        second = teacher.begin(2)
        cfg = dict(opening=first,teacher=teacher.finish(),seed=1,keymap=KEYMAP)
        p = command(context="approach",choice="wait",probabilities=second["approach"],roll=.87)
        frames = [dict(episode=2,frame=1)]
        self.assertEqual(draw_changes([p],cfg)["changed"],1)
        self.assertEqual(reward_changes([p],cfg,frames,rows)["changed"],0)
        with self.assertRaises(ValueError):
            reward_changes([p],cfg,frames,rows[1:])

    def test_new_scores_are_visible_only_after_the_round_has_finished(self):
        teach = trace("thrust",group="after_mikiri",length=50,
                      change=lambda t: dict(wolf_hp=700) if t>510 else {})
        a = teach.begin(1)
        b = teach.begin(2)
        config = dict(opening=a,teacher=teach.finish(),seed=9,keymap=KEYMAP)
        p = command(context="after_mikiri",choice="thrust",probabilities=a["after_mikiri"],roll=.6)
        q = dict(p,frame=2,choice="attack",probabilities=b["after_mikiri"])
        frames = [dict(episode=1,frame=1),dict(episode=2,frame=2)]
        report = reward_changes([p,q],config,frames,teach.rows)
        self.assertEqual([x["frame"] for x in report["changes"]],[2])
        self.assertEqual(teach.initial,empty_totals())

    def test_different_outcomes_change_only_the_matching_context_at_next_round(self):
        for group,a in (("after_mikiri","thrust"),("after_deflect","attack")):
            for positive in (True,False):
                changed = dict(enemy_hp=9500) if positive else dict(wolf_hp=700)
                teach = trace(a,group=group,length=50,change=lambda t: changed if t>510 else {})
                self.assertEqual(teach.begin(1),probabilities(empty_totals()))
                weights = teach.begin(2)
                self.assertEqual(teach.counts["scored"],1)
                self.assertEqual(weights[group][a]>OPENING[group][a],positive)
                self.assertNotEqual(weights[group][a],OPENING[group][a])
                for other in set(weights)-{group}:
                    self.assertEqual(weights[other],probabilities(empty_totals())[other])

    def test_only_completed_charges_contribute_to_next_round(self):
        t = trace("thrust",group="after_mikiri",length=50,release="interrupted")
        self.assertEqual(t.counts["cut_short"],1)
        self.assertEqual(t.totals,empty_totals())
        teacher = RoundTeacher()
        trace("thrust",group="after_mikiri",length=50,teacher=teacher,
              change=lambda t: dict(wolf_hp=700) if t>510 else {})
        self.assertNotEqual(teacher.begin(2),probabilities(empty_totals()))
        self.assertEqual(teacher.weights, teacher.finish()["next_weights"])

    def test_old_space_receipts_keep_their_weight_once_without_rewriting_the_store(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"policy.sqlite3"
            old = dict(run_id="old",episode=1,frame=2,action="jump",context="peril_far",
                       reward=.6,exclusion=None)
            self.assertEqual(_commit(path,[old],"trial",version=LEGACY_VERSION)["added"],1)
            before = path.read_bytes()
            self.assertEqual(load(path)["peril_far"]["step"],[1,.6])
            self.assertEqual(before,path.read_bytes())
            self.assertEqual(_commit(path,[old],"trial",version=LEGACY_VERSION)["added"],0)
            with self.assertRaises(ValueError):
                _commit(path,[dict(old,action="step")],"trial")
            _commit(path,[dict(old,run_id="new",action="jump")],"trial")
            self.assertEqual(load(path)["peril_far"]["jump"],[1,.6])
            self.assertEqual(load(path)["peril_far"]["step"],[1,.6])
