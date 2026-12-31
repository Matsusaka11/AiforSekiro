"""Learning invariants on synthetic feedback. No native keyboard, mouse, or game."""
from collections import deque
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from .control_fixtures import OfflineControlCase
from . import teacher_stream
from .arena import locate, TARGET, MONK
from .exploration import Explorer
from .exploration_feedback import render
from .exploration_insights import draw_changes
from .exploration_learning import (SCORING_VERSION, RoundTeacher, combat_return, empty_totals,
                                   probabilities, reward)
from .exploration_memory import load, learn, _commit, _check_draw
from . import motion_student
from .exploration_review import active_summary, follow_up
from .exploration_policy import FLOOR, KEYMAP, OPENING, RIPOSTE_FLOOR
from .explore_guard import ExploreGuard
from .guard_control import MS
from .test_combat_filter import combat
from .test_exploration import point, scene, view
from .test_recording import shot, state


def sample(t,episode=1,**options):
    s = dict(state(t//16,t,1.5), coordinate_status="valid", episode=episode, segment=episode,
             wolf_xyz=point(90.,247.), enemy_xyz=point(91.5,247.),
             wolf_max_hp=1000, wolf_hp=1000, enemy_max_hp=10000, enemy_hp=10000,
             enemy_max_posture=5000, enemy_posture=5000)
    s.update(options)
    return s


def trace(action="attack", *, group="near", peril=None, change=None, release="duration", live=True, blocked=None,
          gap_at=None, guard_at=None, episode=1, start=100, teacher=None, length=35):
    teach = teacher or RoundTeacher(keep_rows=True)
    current = deque(maxlen=96)
    weights = teach.begin(episode)
    for i in range(length):
        t = start+i*20
        f = dict(shot(i,t),episode=episode,segment=episode)
        for j in range(t-16,t+1,4):
            if gap_at and gap_at <= j < gap_at+40:
                continue
            current.append(sample(j,episode,**(change(j) if change else {})))
        guard = dict(result="wait", timeline="live" if live else "replay", binding="right-mouse",
                     authorization=1, armed=True, held_after=False, student_suggest=False, seq=i+1,
                     position_sample_ns=t*MS, request="wait")
        p = dict(frame=i,decision_ns=(t+3)*MS,authorization=1,sample_ns=t*MS,choice=None,action=None,
                 guard_seq=i+1,result="idle",lock=(470,240))
        keys = []
        if not i:
            p.update(choice=action,probabilities=weights[group],context=group)
            if teach.motions is not None:
                p.update(strategy=dict(cue=dict(label="052"),model="test",mode="pooled"))
            if group == "pressure":
                p.update(pressure=dict(anchor=-1,receipt_ns=(start-720)*MS))
            if peril is not None:
                from .peril_memory import decide
                p["peril"],p["probabilities"] = decide(peril,teach.peril_rules,weights[group])
            if action!="wait":
                p.update(action=action,result="sent" if live else "simulated")
                keys.append(dict(frame=0,down=True,start_ns=(t+4)*MS,end_ns=(t+5)*MS,result="sent"))
        if i==(20 if action=="thrust" else 3) and action!="wait":
            keys.append(dict(frame=0,down=False,reason=release))
        if i==blocked:
            p["result"]="blocked"
        if i==guard_at:
            guard.update(result="sent",request="press",send_start_ns=(t+2)*MS)
        teach.observe(f,current,guard,p,keys)
    return teach


class ProbabilityTests(unittest.TestCase):
    def test_calm_attack_is_checked_but_not_counted_as_a_learned_change(self):
        p = Explorer(20,weights=OPENING)
        choices = [p.step(**scene(t)) for t in range(0,100,20)]
        plan = dict(choices[-1],kind="plan",frame=4,result="sent")
        self.assertEqual(plan["action"],"attack")
        self.assertIsNone(_check_draw(plan, OPENING, True, None))
        baseline = dict(seed=20,keymap=KEYMAP,opening=OPENING)
        self.assertEqual(draw_changes([plan],baseline)["changed"],0)
        for change in (dict(calm_ms=40),dict(quiet_ms=20),dict(distance=4.),
                       dict(threat=.45),dict(lock=None),dict(probabilities=OPENING["near"])):
            with self.assertRaises(ValueError):
                _check_draw(dict(plan,**change), OPENING, True, None)

    def test_start_bold_and_keep_other_options(self):
        p = probabilities(empty_totals())
        for name,choices in OPENING.items():
            for action,w in choices.items():
                self.assertAlmostEqual(p[name][action],w)
        fast, fixed = Explorer(1,weights=p), Explorer(1)
        a,b = ([e.step(**scene(t)) for t in range(0,150,20)] for e in (fast,fixed))
        self.assertEqual(a[4]["choice"],"attack")
        self.assertEqual(a[4]["calm_ms"],60.)
        self.assertGreater(a[4]["probabilities"]["attack"],.92)
        self.assertEqual([q["choice"] for q in a if q["choice"]],["attack"])
        self.assertEqual([d["choice"] for d in b], [q["choice"] for q in a])
        self.assertEqual(b[4]["calm_ms"], 60.)
        far = Explorer(1,weights=p)
        data = [far.step(**scene(t,view=view(distance=4.))) for t in range(0,120,20)]
        self.assertEqual(data[-1]["action"],"approach")

    def test_feedback_can_reverse_the_initial_preference(self):
        stats = empty_totals()
        stats["near"]["attack"]=[40,-40.]
        stats["near"]["wait"]=[20,0.]
        stats["peril_close"]["step"]=[20,-12.]
        adjusted = probabilities(stats)
        self.assertLess(adjusted["near"]["attack"],adjusted["near"]["wait"])
        self.assertLess(adjusted["peril_close"]["step"],.5)
        self.assertEqual(adjusted["peril_far"],OPENING["peril_far"])
        for group,choices in adjusted.items():
            self.assertGreaterEqual(min(choices.values()),RIPOSTE_FLOOR if group in ("after_deflect","pressure") else FLOOR)
            self.assertAlmostEqual(sum(choices.values()),1.)
        seq = Explorer(5,weights=adjusted)
        data = [seq.step(**scene(t,warn=.95)) for t in range(0,820,20)]
        fired, = [x for x in data if x["action"]]
        self.assertEqual(fired["context"],"peril_close")
        self.assertAlmostEqual(fired["probabilities"]["jump"],adjusted["peril_close"]["jump"])

    def test_bad_weights_rejected(self):
        for n,total in ((-1,0),(1,2),(0,float("nan")),(1,float("inf"))):
            stats = empty_totals()
            stats["near"]["attack"]=[n,total]
            with self.assertRaises(ValueError):
                probabilities(stats)
        with self.assertRaises(ValueError):
            Explorer(1,weights={"near":{"attack":1.}})

    def test_opening_preference_fades_with_coverage_not_time(self):
        data = empty_totals()
        data["near"]["attack"] = [1000,0.]
        self.assertAlmostEqual(probabilities(data)["near"]["attack"],.84)
        data["near"]["circle"] = [80,0.]
        data["near"]["wait"] = [80,8.]
        p = probabilities(data)
        self.assertGreater(p["near"]["wait"], p["near"]["attack"])
        self.assertAlmostEqual(p["approach"]["approach"],.90)

    def test_hard_defense_and_bad_camera_still_veto(self):
        for condition in (dict(guard=True),dict(threat=.9),dict(sweep=True),
                          dict(view=None),dict(score=.11),dict(lock=(478,112)),dict(threat=None)):
            p = Explorer(1,weights=OPENING)
            self.assertFalse(any(p.step(**scene(t,**condition))["action"] for t in range(0,900,20)))


class CreditTests(unittest.TestCase):
    def _counter(self, change, **options):
        teach = RoundTeacher(keep_rows=True, motions={},grouped=options.pop("grouped",True))
        trace(group=options.pop("group","after_deflect"), length=82, change=change,
              teacher=teach, **options)
        return teach, teach.rows[0]

    def test_late_pressure_counts_once_even_if_the_posture_recovers(self):
        def values(t):
            return dict(enemy_posture=4850 if 800<=t<920 else 5000)
        teacher, row = self._counter(values)
        self.assertEqual(row["short_reward"], 0.)
        self.assertEqual(row["late_posture"]["sample_ns"],800*MS)
        self.assertGreater(row["late_posture"]["confirmed_tick"],row["late_posture"]["tick"])
        self.assertEqual(row["reward"], .09)
        self.assertEqual(teacher.motions["after_deflect"]["052"]["attack"],[1,.09])
        self.assertEqual(teacher.finish()["counts"]["late_posture"],1)
        self.assertEqual(teacher.totals, empty_totals())
        # The evidence rule is common to both choices and stops at the next input.
        self.assertEqual(self._counter(values,action="wait")[1]["reward"],.09)
        self.assertEqual(self._counter(values,guard_at=40)[1]["reward"],.09)
        for args in (dict(grouped=False),dict(group="near"),dict(guard_at=34),dict(guard_at=35)):
            self.assertEqual(self._counter(values,**args)[1]["reward"],0.)

    def test_no_late_pressure_on_transient_previously_paid_or_unconfirmed_changes(self):
        for onset, end, amount, extra in [
              (800,808,150,{}), (800,1000,25,{}), (1008,1200,200,{}),
              (800,1000,150,{"state_tick":1}), (800,1000,150,{"wolf_posture":45}),
              (800,1000,150,{"enemy_max_posture":5500}), (800,1000,150,{"state_tick":None})]:
            with self.subTest(onset=onset,end=end,amount=amount,extra=extra):
                _, row = self._counter(lambda t:dict(enemy_posture=5000-amount,**extra)
                                        if onset<=t<end else {})
                self.assertEqual(row["reward"],0.)
                self.assertNotIn("late_posture",row)
        _, row = self._counter(lambda t:dict(enemy_posture=4700 if t>=800 else 4850) if t>=550 else {})
        self.assertEqual(row["reward"],.3)
        self.assertNotIn("late_posture",row)
        _, row = self._counter(lambda t:dict(enemy_posture=4850,wolf_hp=750 if t>=950 else 1000)
                               if t>=800 else {})
        self.assertEqual(row["reward"],-.3)
        self.assertNotIn("late_posture",row)

    def test_confirmed_damage_before_guard_is_counted_once_and_stops_there(self):
        target = RoundTeacher(keep_rows=True, motions={}, grouped=True)
        tc = trace(teacher=target, guard_at=28, length=58,
                   change=lambda t: dict(enemy_hp=9660 if t>=600 else 10000,
                                         wolf_hp=750 if t>=684 else 1000))
        q, = tc.rows
        self.assertLess(q["observed_until_ns"],q["guard_cut_ns"])
        self.assertEqual(q["first_damage_ns"],600*MS)
        self.assertEqual((q["reward"],q["wolf_hp_loss"],q["enemy_hp_loss"]),(.8,0,340))
        self.assertEqual(tc.motions["near"]["052"]["attack"],[1,.8])
        self.assertEqual(tc.finish()["counts"],{"scored":1,"before_guard":1})
        hurt = trace(teacher=RoundTeacher(keep_rows=True,motions={},grouped=True),guard_at=28,
                     change=lambda t:dict(wolf_hp=750 if t>=600 else 1000))
        self.assertEqual(hurt.rows[0]["reward"],-1.)

    def test_no_credit_for_early_unconfirmed_or_cut_short_guard_windows(self):
        for t,at,release,grouped in ((600,28,"duration",False),(600,28,"uncertain",True),
                                     (180,28,"duration",True),(480,24,"duration",True),
                                     (660,28,"duration",True),(680,28,"duration",True)):
            with self.subTest(damage=t, guard=at, reason=release, grouped=grouped):
                tc=trace(teacher=RoundTeacher(keep_rows=True,motions={},grouped=grouped),
                         guard_at=at,release=release,
                         change=lambda j:dict(enemy_hp=9660 if j>=t else 10000))
                self.assertEqual(tc.rows[0]["exclusion"],"another_input")
                self.assertFalse(tc.motions)
    def test_prior_swing_does_not_reward_attacking_again_or_waiting(self):
        for action in ("attack","wait"):
            t = RoundTeacher(motions={},keep_rows=True)
            trace(action,group="pressure",teacher=t,start=1000,
                  change=lambda j:{"enemy_posture":4873 if j>=1012 else 5000})
            t.finish()
            self.assertEqual(t.rows[0]["exclusion"],"overlapping_strikes")
            self.assertEqual(t.rows[0]["overlap_posture"],127)
            self.assertFalse(t.motions)
            self.assertEqual(t.totals,empty_totals())

    def test_pressure_before_first_student_does_not_get_the_preceding_attack(self):
        from .motion_policy import GROUP_VERSION
        for action in ("attack","wait"):
            t = RoundTeacher(keep_rows=True,coaching=True)
            trace(action,group="pressure",teacher=t,start=1000,
                  change=lambda j:{"enemy_posture":4873 if j>=1012 else 5000})
            t.finish()
            self.assertNotIn("strategy",t.rows[0])
            self.assertEqual(t.rows[0]["ordinary_policy"],GROUP_VERSION)
            self.assertEqual(t.rows[0]["exclusion"],"overlapping_strikes")
            self.assertFalse(t.coach.history)
            self.assertEqual(t.totals,empty_totals())

    def test_later_followup_is_scored_once_for_its_own_label(self):
        t = RoundTeacher(motions={},keep_rows=True)
        trace(group="pressure",teacher=t,start=1000,length=50,
              change=lambda j:dict(enemy_posture=4900 if j>=1340 else 5000,
                                   wolf_hp=900 if j>=1720 else 1000))
        t.finish()
        self.assertLess(t.rows[0]["late_adjustment"],0.)
        self.assertEqual(t.motions["pressure"]["052"]["attack"],[1,t.rows[0]["reward"]])
        self.assertEqual(t.totals,empty_totals())

    def test_late_pressure_and_episode_freeze(self):
        tc = trace(change=lambda t:dict(enemy_posture=4880 if t>=592 else 5000))
        self.assertEqual(tc.rows[0]["enemy_posture_drop"],120)
        self.assertAlmostEqual(tc.rows[0]["reward"],.24)
        self.assertAlmostEqual(tc.begin(1)["near"]["attack"],.84)
        after = tc.begin(2)
        self.assertGreater(after["near"]["attack"],.84)
        with self.assertRaises(ValueError):
            tc.begin(1)

    def test_first_late_hp_change_gets_discounted_once(self):
        tc = trace(change=lambda t:dict(enemy_hp=9800 if t>=720 else 10000))
        self.assertEqual(tc.rows[0]["short_reward"],0.)
        self.assertEqual(tc.rows[0]["reward"],.24)
        self.assertEqual(tc.totals["near"]["attack"],[1,.24])
        self.assertEqual(tc.finish()["counts"],{"scored":1,"late_adjusted":1})

    def test_very_late_interrupted_or_overlapping_loss_not_credited(self):
        for options in (dict(length=84,change=lambda t:dict(wolf_hp=1 if t>1605 else 1000)),
                        dict(guard_at=31,change=lambda t:dict(wolf_hp=1 if t>740 else 1000)),
                        dict(blocked=32,change=lambda t:dict(wolf_hp=1 if t>740 else 1000))):
            tc = trace(**options)
            self.assertEqual(tc.rows[0]["reward"],0.)
            self.assertEqual(tc.totals["near"]["attack"],[1,0.])
        # A blocked frame cannot certify the very end of the short window.
        self.assertEqual(trace(blocked=31).rows[0]["exclusion"],"interrupted")

    def test_terminal_read_between_pictures_before_refill(self):
        tc=trace(change=lambda t:dict(enemy_posture=4880 if t>=592 else 5000))
        recent=[sample(784,wolf_hp=1),sample(788,2)]
        f=dict(shot(35,800),episode=2,segment=2)
        g=dict(authorization=1,armed=True,result="wait")
        updated=tc.prepare(f,recent,g)
        self.assertAlmostEqual(tc.rows[0]["short_reward"],.24)
        self.assertAlmostEqual(tc.rows[0]["reward"],-.06)
        self.assertTrue(tc.rows[0]["late_terminal"])
        self.assertLess(updated["near"]["attack"],.84)
        self.assertEqual(tc.counts["scored"],1)
        for foreign in ([sample(784,2,wolf_hp=1)], [sample(801,wolf_hp=1)]):
            tc=trace()
            tc.prepare(f,foreign,g)
            self.assertEqual(tc.rows[0]["reward"],0.)

    def test_early_terminal_during_reset_is_retained_once(self):
        tc=trace(length=10)
        f=dict(shot(10,300),episode=2,segment=2)
        tc.prepare(f,[sample(284,wolf_hp=1),sample(288,2)],dict(authorization=1,armed=True,result="wait"))
        self.assertEqual(tc.rows[0]["reward"],-1.)
        self.assertEqual(tc.totals["near"]["attack"],[1,-1.])

    def test_wait_is_a_real_control_and_simulation_is_not(self):
        tc = trace("wait",change=lambda t:dict(wolf_hp=750 if t>=300 else 1000))
        self.assertEqual(tc.rows[0]["reward"],-1.)
        self.assertLess(tc.begin(2)["near"]["wait"],.08)
        self.assertEqual(trace(live=False).totals,empty_totals())
        self.assertEqual(trace("wait",live=False).totals,empty_totals())

    def test_last_hp_before_refill_is_still_a_loss(self):
        tc = trace(change=lambda t:dict(wolf_hp=1 if 245<t<300 else 100))
        self.assertEqual(tc.rows[0]["reward"],-1.)
        self.assertTrue(tc.rows[0]["terminal"])

    def test_no_refill_interruption_shortened_or_overlapping_credit(self):
        for options,reason in [(dict(guard_at=9),"another_input"), (dict(blocked=12),"interrupted"),
                               (dict(release="uncertain"),"cut_short"),
                               (dict(gap_at=340),"state_gap"),
                               (dict(change=lambda t:dict(wolf_hp=500 if t<400 else 1000)),"refill")]:
            tc = trace(**options)
            self.assertEqual(tc.rows[0]["exclusion"],reason)
            self.assertEqual(tc.totals,empty_totals())

    def test_incomplete_episode_no_spill_into_next_fight(self):
        tc = trace(change=lambda t:dict(segment=2) if t>310 else {})
        self.assertEqual(tc.totals,empty_totals())
        self.assertEqual(tc.rows[0]["exclusion"],"state_gap")

    def test_separation_is_recorded_but_not_scored(self):
        a,b = sample(0,enemy_xyz=point(94,247)),sample(1)
        row = reward("approach",a,b,0)
        self.assertEqual((row["distance_before"],row["distance_after"]),(4.,1.5))
        self.assertEqual(row["scoring"],SCORING_VERSION)
        self.assertEqual(row["reward"],0)
        self.assertEqual(reward("approach",b,a,0)["reward"],0)
        self.assertEqual(reward("near",a,b,0)["reward"],0)
        self.assertLess(reward("near",a,b,.7)["reward"],0)
        for loss in (0,120,999):
            end = dict(b,wolf_hp=1000-loss,enemy_hp=9920)
            self.assertEqual(reward("approach",a,end,0)["reward"],
                             reward("approach",b,end,0)["reward"])

    def test_ledger_keeps_old_scores_but_new_opening_uses_combat_outcome(self):
        a,b = sample(0,enemy_xyz=point(94,247)),sample(1)
        # Fixture from an old distance-reward receipt. The current teacher never generates it.
        old = dict(terms=dict(reach=.35, damage=0., posture=0., injury=0., view=0., wall=0.))
        row = dict(old,context="approach",action="wait",run_id="recorded",episode=1,
                   frame=2,short_reward=.35,late_adjustment=-.30,reward=.05,exclusion=None)
        self.assertEqual(combat_return(row),-.30)
        for hp in (700,1):
            clipped = dict(terms=dict(reach=-.35, injury=-1.), terminal=hp==1, reward=-1.)
            self.assertEqual(combat_return(dict(clipped,context="approach")),-1.)
        new = dict(row,**reward("approach",a,b,0),frame=3,short_reward=0.,late_adjustment=0.)
        with TemporaryDirectory() as folder:
            db = Path(folder)/"trials.sqlite3"
            self.assertEqual(_commit(db,[row,new],"test")["added"],2)
            before = db.read_bytes()
            self.assertEqual(load(db)["approach"]["wait"],[2,-.3])
            self.assertEqual(db.read_bytes(),before)
            self.assertEqual(_commit(db,[row],"test")["added"],0)
        self.assertEqual(RoundTeacher().finish()["scoring"],SCORING_VERSION)

    def test_one_bad_attack_does_not_lock_out_exploration(self):
        tc = trace(change=lambda t:dict(wolf_hp=500 if t>250 else 1000))
        p = tc.begin(2)["near"]["attack"]
        self.assertTrue(.70<p<.84)

    def test_follow_up_keeps_later_buttons_but_excludes_another_episode(self):
        frames=[shot(0,100)]
        rows=[dict(frame=0,context="near",action="attack",start_ns=105*MS,exclusion="cut_short")]
        states=[sample(i,wolf_hp=1 if i>=900 else 1000) for i in range(100,1800,5)]
        actions=[dict(request="press",result="sent",send_start_ns=800*MS)]
        before = json.dumps(rows)
        outcomes,summary=follow_up(frames,states,actions,[],rows)
        self.assertEqual(summary["groups"]["near/attack"]["injured"],1)
        self.assertTrue(outcomes[0]["later_input"])
        self.assertTrue(outcomes[0]["wolf_at_one"])
        self.assertEqual(before,json.dumps(rows))
        outcomes,_=follow_up(frames,states,actions,[dict(kind="plan",source_ns=600*MS,result="blocked")],rows)
        self.assertEqual(outcomes[0]["status"],"control_interrupted")
        states[100]["episode"]=2
        outcomes,_=follow_up(frames,states,actions,[],rows)
        self.assertEqual(outcomes[0]["status"],"incomplete")

    def test_active_rates_ignore_pauses_gaps_and_repeated_one_hp(self):
        actions, journal = [], []
        for i,t in enumerate((100,120,140,160,180,200,320,340)):
            live = i != 3
            g = dict(frame=i,kind="decision",source_ns=t*MS,authorization=1,armed=live,
                     request="wait",result="wait" if live else "blocked")
            if i == 4:
                g.update(request="press",result="sent",send_end_ns=(t+12)*MS)
            actions.append(g)
            journal.append(dict(frame=i,kind="plan",source_ns=t*MS,authorization=1,
                                result="idle" if live else "blocked"))
        journal.append(dict(frame=0,kind="key",action="attack",result="sent",down=True,end_ns=109*MS))
        states=[sample(t,wolf_hp=h) for t,h in ((100,400),(110,1),(120,1),(130,1000),
                                                (140,1000),(150,800),(180,400),(190,400),
                                                (200,390),(320,100),(340,100))]
        rates=active_summary(states,actions,journal)
        self.assertEqual(rates["seconds"],.08)
        self.assertEqual(rates["counts"],dict(attacks=1,guards=1,wolf_loss=409,enemy_loss=0,wolf_at_one=1))
        self.assertEqual(rates["source_to_guard_receipt"]["median_ms"],12)
        self.assertEqual(rates["attacks_with_300ms"],0)
        self.assertIsNone(active_summary([],[],[])["per_minute"]["attacks"])

    def test_danger_decision_and_later_press_must_agree(self):
        draw = dict(context="peril_close",choice="step",source_ns=30*MS,
                    probabilities=OPENING["peril_close"],segment=1,authorization=3)
        pending = _check_draw(draw, OPENING, True, None)
        sent = dict(draw,source_ns=730*MS,chosen_ns=30*MS,action="step",choice=None)
        self.assertIsNone(_check_draw(sent,OPENING,True,pending))
        for change in (dict(action="jump"),dict(authorization=4),dict(chosen_ns=4*MS)):
            with self.assertRaises(ValueError):
                _check_draw(dict(sent,**change),OPENING,True,pending)
        with self.assertRaises(ValueError):
            _check_draw(dict(draw,probabilities={"jump":.4,"step":.6}),OPENING,True,None)


class StorageTests(OfflineControlCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.root/"trial.sqlite3"

    def test_idempotent_and_conflicting_import_rolls_back(self):
        rows = trace().rows
        self.assertEqual(load(self.store),empty_totals())
        self.assertFalse(self.store.exists())
        self.assertEqual(_commit(self.store,rows,"test")["added"],1)
        self.assertEqual(_commit(self.store,rows,"test")["added"],0)
        extra = dict(rows[0],frame=999)
        diff = dict(rows[0],reward=1.)
        with self.assertRaises(ValueError):
            _commit(self.store,[extra,diff],"test")
        self.assertEqual(load(self.store)["near"]["attack"],[1,0.])

    def test_live_and_postmortem_match_without_real_input(self):
        self._exercise_session()

    def test_active_approach_log_roundtrip_and_tamper_detection(self):
        with patch("enemy_vision.weapon_geometry.unsafe_dash",return_value=False):
            check = self._exercise_session(target=MONK,active_approach=True)
        self.assertGreater(check["approach"]["high_walks"],0)
        path = self.root/"run/teacher/exploration.jsonl"
        data = [json.loads(q) for q in path.read_text("utf8").splitlines()]
        pick = next(q for q in data if q.get("context")=="approach")
        pick["advance_ms"] += 100
        path.write_text("".join(json.dumps(q)+"\n" for q in data),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"连续低威胁"):
            learn(self.root/"run",self.store)

    def test_peril_receipts_change_next_round_and_survive_an_independent_review(self):
        # With seed 4 the first two rolls would both pick jump at 50/50.
        # Only image sensing and Win32 are mocked. Keep the real teacher,
        # delay, key release, audit, experience store and report generation.
        with patch("enemy_vision.exploration_memory.Warning",return_value=lambda *_:.95), \
             patch("enemy_vision.exploration_memory.image_at",return_value=combat()), \
             patch("enemy_vision.peril_memory.observe_patch",return_value=[1.5,0.,None,[45]*32]):
            self._exercise_session(peril=True)
            report = self.root/"run"/"exploration-learning"
            entries = [json.loads(s) for s in (report/"credits.jsonl").read_text().splitlines()]
            p,q = [v for v in entries if v.get("move_id")]
            self.assertEqual((p["move_id"],p["action"],p["wolf_hp_loss"]),("P001","jump",250))
            self.assertEqual((q["peril"]["match"],q["action"],q["probability"]),("P001","step",1.))
            self.assertIn("必试另一种",(report/"index.html").read_text(encoding="utf-8"))
            self.assertEqual(load(self.store)["peril_close"],empty_totals()["peril_close"])

    def test_grouped_credit_and_opening_snapshot_survive_reconstruction(self):
        result = self._ordinary_session()
        before = result["teacher"]["initial_motions"]
        self.assertEqual(before,{})
        self.assertEqual(result["teacher"]["motions"]["near"]["A007"]["attack"], [1,-1.])
        self.assertEqual(result["feedback"]["confirmed"],1)
        effects = result["feedback"]["group_effects"]
        self.assertEqual(effects["without_session"]["confirmed"],1)
        self.assertEqual(effects["without_history"]["affected"],0)
        self.assertEqual(effects["without_scores"]["changed"],1)
        support = result["feedback"]["group_support"]
        self.assertEqual(support["opening"]["pairs"],0)
        self.assertEqual(support["closing"]["comparable"],1)
        self.assertEqual(result["feedback"]["counts"]["group_compared"],0)
        self.assertIn("同一招试过几种打法",
                      (self.root/"run"/"exploration-learning"/"index.html").read_text(encoding="utf-8"))
        self.assertEqual(load(self.store),empty_totals())
        self.assertTrue(result["memory"]["opening_groups"])
        folder = self.root/"run"
        path = folder/"teacher"/"choice-groups.json"
        path.write_bytes(path.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"快照校验"):
            learn(folder,self.store)

    def test_opening_feedback_affects_first_decision_without_using_its_own_result(self):
        out = self._ordinary_session( history=True)
        effects = out["feedback"]["group_effects"]
        first = effects["without_history"]["examples"][0]
        self.assertEqual((first["move"], first["alternative"], first["choice"]),
                         ("A007", "attack", "circle"))
        self.assertTrue(first["confirmed"])
        self.assertNotIn(first["frame"], [q["frame"] for q in effects["without_session"]["examples"]])
        self.assertEqual(out["feedback"]["group_support"]["opening"]["single_outcome"], 1)
        self.assertEqual(out["feedback"]["group_support"]["closing"]["comparable"], 1)
        self.assertEqual(out["feedback"]["counts"]["group_compared"], 1)
        self.assertEqual(load(self.store), empty_totals())

    def test_mibu_learning_does_not_import_or_score_rooftop_walls(self):
        result = self._exercise_session(target=MONK)
        self.assertEqual(result["source"],"verified_live")
        rows = [json.loads(line) for line in (self.root/"run/exploration-learning/credits.jsonl").read_text().splitlines()]
        self.assertTrue(rows)
        self.assertTrue(all(r.get("target_id")==MONK for r in rows))
        self.assertTrue(all(r["terms"]["wall"]==0 for r in rows if not r["exclusion"]))

    def test_mibu_peril_replay_matches_the_runtime_policy(self):
        with patch("enemy_vision.exploration_memory.Warning",return_value=lambda *_:.95), \
             patch("enemy_vision.exploration_memory.image_at",return_value=combat()), \
             patch("enemy_vision.peril_memory.observe_patch",return_value=[1.5,0.,None,[45]*32]):
            result = self._exercise_session(peril=True,target=MONK)
        self.assertTrue(result["teacher"]["perils"])
        log = self.root/"run/exploration-learning/credits.jsonl"
        a,b = [r for r in map(json.loads,log.read_text().splitlines()) if r.get("move_id")]
        self.assertEqual((a["target_id"],a["move_id"],a["action"],a["wolf_hp_loss"]),(MONK,"P001","jump",250))
        self.assertEqual((b["target_id"],b["peril"]["match"],b["action"]),(MONK,"P001","step"))

    def test_mibu_empty_peril_has_no_teaching_credit(self):
        with patch("enemy_vision.peril_memory.observe_patch",return_value=None):
            self._exercise_session(peril=True,target=MONK,no_peril_evidence=True)

    def test_mibu_grouped_choices_keep_separate_scoring_on_replay(self):
        result = self._ordinary_session(target=MONK)
        self.assertEqual(result["teacher"]["motions"]["near"]["A007"]["attack"],[1,-1.])
        self.assertEqual(result["feedback"]["group_effects"]["without_session"]["confirmed"],1)
        self.assertEqual(result["transfer_phases"]["first_update"],2)

    def _ordinary_session(self, *, history=False, target=TARGET):
        # A deterministic two-class forest. Exercise the same snapshot, feature
        # buffer, action draw, score publication, receipt audit and SQLite merge.
        blob = BytesIO()
        meta = dict(version=motion_student.VERSION,feature_version=motion_student.FEATURE_VERSION,
                    delays_ms=motion_student.DELAYS_MS,channels=motion_student.CHANNELS,runs=[])
        meta["catalog"] = "actions/groups/test"
        np.savez(blob,meta=json.dumps(meta),roots=[0],classes=[0,1],features=[-1],thresholds=[0.],
                 left=[0],right=[0],leaves=[[.05,.95]])
        self.digest = sha256(blob.getvalue()).hexdigest()
        snapshot = dict(model=self.digest, data=blob.getvalue(), totals={})
        from .motion_policy import GROUP_VERSION
        labels = {"001":"A007"}
        phase = BytesIO()
        meta["catalog"] = "actions/phases/test"
        np.savez(phase,meta=json.dumps(meta),roots=[0],classes=[0,1],features=[-1],thresholds=[0.],
                 left=[0],right=[0],leaves=[[.05,.95]])
        stages = dict(model=sha256(phase.getvalue()).hexdigest(),labels=labels,
                      catalog=meta["catalog"],transitions={})
        snapshot.update(stages=stages,phase_data=phase.getvalue(),phase_scores={})
        payload = dict(model=self.digest,version=GROUP_VERSION,labels=labels,runs=[],stages=stages,
                       pooled=empty_totals(),references=[])
        if history:
            from .group_credit import _book
            payload.update(runs=["prior"],references=[
                dict(run_id="prior",frame=4,label="A007",phase=1,context="near",action="attack",
                     reward=-1.,from_pool=True)])
            snapshot["totals"] = _book(payload["references"], {"A007"}, {"prior"})
            from .group_credit import stage_book
            snapshot["phase_scores"] = stage_book(payload["references"], labels)
        snapshot.update(pooled=empty_totals(),labels=labels,snapshot=json.dumps(payload).encode())
        def sense(frame, *_):
            return dict(frame=frame["frame"],source_ns=frame["source_ns"],pairing="ok",
                        visual=dict(lock=(480.,200.),blade=None),
                        world=dict(sample_ns=frame["source_ns"],distance=1.5,height=0.,velocity=None))
        with patch("enemy_vision.weapon_guard.Geometry.observe",side_effect=sense):
            return self._exercise_session(motion=snapshot,target=target)

    def _exercise_session(self, *, peril=False, motion=None, target=TARGET,
                          no_peril_evidence=False, active_approach=False):
        from . import encounters, reflection_guard
        self.enterContext(patch.object(encounters,"ROOT",self.root))
        boss = encounters.key(target)
        spec = reflection_guard.profile(boss,dict(target_id=target),binding="right-mouse")
        self.store = encounters.bank(boss)/"exploration.sqlite3"
        route = dict(mode="auto",boss=boss,first_target=target,map_id=spec["map_id"],
                     motion_store=str(self.store.parent/"motions.sqlite3"),specialist=bool(motion),
                     score_store=str(self.store),prior_runs=0,reflection=spec)
        folder = self.root/"run"
        (folder/"teacher").mkdir(parents=True)
        (folder/"student").mkdir()
        self.enterContext(patch.object(reflection_guard.SharedStudent,"observe",
                                       return_value=dict(score=.01,suggest=False)))
        if not motion:
            def geometry(f,*_):
                return dict(world=dict(sample_ns=f["source_ns"]),visual={},pairing="ok")
            self.enterContext(patch("enemy_vision.weapon_guard.Geometry.observe",side_effect=geometry))
        backend = Mock(binding="right-mouse",live=True,generation=1,armed=True,
                       auto_foreground=True,transition="foreground_ready")
        backend.blocked_reason.return_value=None
        clock=[0]
        c=ExploreGuard(folder/"teacher/actions.jsonl",reflection=spec,backend=backend,learning=empty_totals(),
                       target=target,clock=lambda:clock[0],seed=33 if motion else 4 if peril else 1,
                       motion_learning=motion, warning=lambda *_:0.)
        frames,states,recent=[],[],deque(maxlen=96)
        length = 67 if peril else 39
        injury = 1000 if peril else 360
        _,encoded = cv2.imencode(".jpg",combat())
        pixels = cv2.imdecode(encoded,cv2.IMREAD_COLOR)
        try:
            for i in range(2*length):
                t=100+i*20
                ep=1+i//length
                if i==length:
                    backend.generation+=2
                for j in range(t-16,t+1,4):
                    row=sample(j,ep,wolf_velocity=[0,0,0],wolf_hp=750 if ep==1 and j>=injury else 1000)
                    if target==MONK:
                        row.update(target_id=MONK,wolf_xyz=(-186.,-392.,1394.),enemy_xyz=(-184.5,-392.,1394.))
                    if active_approach:
                        row.update(enemy_xyz=(-181.,-392.,1394.),relative_velocity=(0.,0.,0.),
                                   velocity_window_ns=16*MS,velocity_read_start_ns=(j-16)*MS)
                    states.append(row)
                    recent.append(row)
                f=dict(shot(i,t),episode=ep,segment=ep,image=f"{i:08}.jpg",target_id=target)
                frames.append(f)
                (folder/"student"/f["image"]).write_bytes(encoded.tobytes())
                clock[0]=(t+5)*MS
                # Only the sensing stage is stubbed. Exercise the real controller, ledger,
                # episode boundary, guard audit and independent teacher reconstruction.
                warn = .95 if peril and i%length<=2 else 0.
                observed = scene(t,segment=ep,warn=warn,view=locate(target,row["wolf_xyz"],row["enemy_xyz"]))
                if active_approach:
                    observed["lock"] = (480,125)
                with patch("enemy_vision.explore_guard.observe_scene",return_value=observed):
                    c.observe(f,pixels,recent)
        finally:
            cfg=c.close()
        backend.send_extra.assert_called()
        if no_peril_evidence:
            counts = cfg["exploration"]["teacher"]["counts"]
            self.assertGreater(counts["unreliable_move"],0)
            self.assertFalse(counts.get("scored"))
            self.assertFalse(cfg["exploration"]["teacher"]["perils"])
            return
        self.assertGreater(cfg["exploration"]["teacher"]["counts"]["scored"],0)
        rounds=cfg["exploration"]["teacher"]["rounds"]
        if active_approach:
            self.assertLess(rounds[1]["probabilities"]["approach"]["approach"],.90)
        elif not peril and not motion:
            self.assertLess(rounds[1]["probabilities"]["near"]["attack"],.84)
        for name,values in (("frames",frames),("positions",states)):
            (folder/"teacher"/(name+".jsonl")).write_text("".join(json.dumps(q)+"\n" for q in values))
        meta=dict(run_id="demo",status="finished",backend="wgc",clock="perf_counter_ns",frames=len(frames),
                  samples=len(states),nominal_fps=60,guard_test=cfg,boss=boss,routing=route,
                  practice_loop=True,auto_foreground=True)
        (folder/"session.json").write_text(json.dumps(meta))
        check=learn(folder,self.store)
        self.assertGreater(check["memory"]["added"],0)
        self.assertEqual(check["teacher_live_cost"]["count"],len(frames))
        self.assertEqual(check["teacher_replay_cost"]["count"],len(frames))
        # An actual Space receipt also opens a Mikiri observation period.
        self.assertEqual(check["counter_live_cost"]["count"]>0,peril)
        self.assertEqual(cfg["exploration"]["version"],"exploration-9")
        self.assertIs(cfg["exploration"]["auto_escape"],target!=MONK)
        self.assertEqual(cfg["exploration"]["keymap"],"space-step-shift-jump-escape-space-lock-u")
        self.assertEqual(check["teacher"],cfg["exploration"]["teacher"])
        self.assertEqual(check["teacher"]["scoring"],SCORING_VERSION)
        if peril:
            self.assertEqual(check["reward_changes"]["changed_by_context"].get("peril_close"),1)
            self.assertGreater(check["peril_live_cost"]["count"],0)
        self.assertEqual(check["memory"]["after"],check["teacher"]["next_weights"])
        page=render(folder).read_text(encoding="utf-8")
        self.assertNotIn("冻结对照",page)
        self.assertNotIn("@@TIMING@@",page)
        if active_approach:
            self.assertIn("主动接近与停顿",page)
            self.assertIn("锁定点偏高",page)
        elif not peril:
            self.assertIn("这次选择提高了出刀概率",page)
        self.assertIn("实机教师耗时",page)
        self.assertIn("识破后长按",page)
        self.assertIn("把本场新得分设为零",page)
        self.assertIn("../student/",page)
        self.assertNotIn("@@",page)
        self.assertEqual(learn(folder,self.store)["memory"]["added"],0)
        if motion:
            self.assertIn("连续对战与按招学习",page)
            label = "A007"
            self.assertIn(f"稳定认出动作 {label}",page)
            self.assertIn("普通编号与应对概率",page)
            self.assertIn(f"{label} · 近身低威胁",page)
            self.assertIn("本场 A 组得分",page)
            path = folder/"teacher/exploration.jsonl"
            original = path.read_text("utf8")
            changed = [json.loads(v) for v in original.splitlines()]
            first = next(v for v in changed if v.get("strategy"))
            first["strategy"]["cue"]["label"] = "099"
            path.write_text("".join(json.dumps(v)+"\n" for v in changed),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"无法从当时"):
                learn(folder,self.store)
            path.write_text(original,encoding="utf8")
        self.assertFalse(c.keys)
        marker = meta["guard_test"]["exploration"]["teacher"].pop("scoring")
        (folder/"session.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError,"计分方式"):
            learn(folder,self.store)
        meta["guard_test"]["exploration"]["teacher"]["scoring"] = marker
        meta["guard_test"]["exploration"]["teacher"]["counts"]["scored"]+=1
        (folder/"session.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError,"复核不一致"):
            learn(folder,self.store)
        meta["guard_test"]["exploration"]["teacher"]["counts"]["scored"]-=1
        (folder/"session.json").write_text(json.dumps(meta))
        return check

    def test_ignore_only_proven_orphan(self):
        for name in ("run-old","run-writer"):
            folder=self.root/name
            folder.mkdir()
            (folder/teacher_stream.GUARD_ACTIVE).touch()
        with patch.object(teacher_stream,"closed_journal",side_effect=lambda d:d.name=="run-old"):
            self.assertEqual(teacher_stream.request_guard_stop(self.root),self.root/"run-writer")
        self.assertFalse((self.root/"run-old"/teacher_stream.STOP_FILE).exists())


if __name__=="__main__":
    unittest.main()
