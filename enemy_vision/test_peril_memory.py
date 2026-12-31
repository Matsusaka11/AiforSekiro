"""A move is chosen from a causal prefix. Only its later, isolated result is credited."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .arena import TARGET
from .exploration import Explorer
from .exploration_feedback import peril_text
from .exploration_insights import draw_changes, reward_changes
from .exploration_learning import RoundTeacher, empty_totals, probabilities
from .exploration_memory import _commit, load, load_perils
from .exploration_policy import KEYMAP, OPENING, choice_at
from .exploration_review import peril_response
from .guard_control import MS
from .peril_memory import Catalog, PerilClip, decide, identify, publish, record, template
from .test_exploration import scene
from .test_exploration_learning import sample, trace
from .test_recording import shot


def sequence(direction=-1,offset=0.,target=TARGET):
    data = dict(anchor=dict(frame=1,source_ns=0,context="peril_close",target=target,
                            segment=1,authorization=1),samples=[])
    for i in range(9):
        f = [1.4+offset,.03,[direction*.35,0.,.1,direction*.9,.55],[45]*32]
        data["samples"].append(dict(feature=f,source_ns=(10+80*i)*MS,
                                    sample_ns=(9+80*i)*MS,frame=2+4*i))
    return data


def trial(action="step",*,teacher=None,pattern=None,injury=True,**options):
    hit = options.get("start",100)+250
    return trace(action,group="peril_close",teacher=teacher,
                 peril=sequence() if pattern is None else pattern,
                 change=lambda t: (dict(wolf_hp=720) if injury else dict(enemy_posture=4522)) if t>=hit else {},
                 **options)


class PerilTests(unittest.TestCase):
    def test_batch_matches_pairwise_with_missing_blades_close_ties_and_new_targets(self):
        raw = {}
        for j in range(42):
            t = template(sequence(direction=1 if j%2 else -1,offset=.18*j))
            if j%3:
                t["points"][j%9][2]=None
            if j%4:
                t["points"][(j+1)%9]=None
            raw[str(j)] = dict(template=t)
        packed = Catalog(raw)
        examples = [template(sequence(offset=x)) for x in (0.,.17,.18,.32,1.52,4.,30.)]
        examples.extend([template(sequence(target=999)),None])
        examples.extend(item["template"] for item in raw.values())
        for pattern in examples:
            self.assertEqual(identify(pattern,packed),identify(pattern,raw))
        missing = template(sequence())
        missing["points"][:5]=[None]*5
        self.assertEqual(identify(missing,packed),("new",None,None))

    def test_published_index_cannot_see_new_templates_until_next_round(self):
        t = trial()
        for j in range(2,18):
            item = deepcopy(t.perils["P001"])
            item["template"]=template(sequence(offset=j))
            t.perils[f"P{j:03d}"] = item
        t.begin(2)
        self.assertEqual(identify(template(sequence(direction=1)),t.peril_rules)[0],"new")
        trial("step",teacher=t,start=1100,episode=2,pattern=sequence(direction=1))
        self.assertEqual(identify(template(sequence(direction=1)),t.peril_rules)[0],"new")
        t.begin(3)
        self.assertEqual(identify(template(sequence(direction=1)),t.peril_rules)[:2],("matched","P018"))

    def test_feedback_shows_what_was_tried_and_what_will_change(self):
        t = trial()
        page = peril_text(t.finish(),{0:t.rows[0]})
        for label in ("P001","100.0%","未尝试","必试另一种",'href="#f0"'):
            self.assertIn(label,page)
        self.assertNotIn("samples",page)

    def test_descriptive_motion_stops_before_knockback(self):
        states = [sample(i*10,wolf_xyz=[0,height,0],wolf_hp=1000 if i<2 else 800)
                  for i,height in enumerate((0.,.5,2.,4.))]
        times = [s["sample_ns"] for s in states]
        row = dict(context="peril_close",exclusion=None,start_ns=1*MS,observed_until_ns=30*MS,
                   segment=1,episode=1)
        result = peril_response(row,states,times,0)
        self.assertEqual(result,dict(injury_ms=19.,max_rise=.5,max_horizontal=0.))
        self.assertIsNone(peril_response(dict(row,exclusion="cut_short"),states,times,0))
        states[1]["segment"]=2
        self.assertIsNone(peril_response(row,states,times,0))

    def test_first_isolated_loss_forces_only_the_untried_arm_in_the_next_round(self):
        for a,b in (("step","jump"),("jump","step")):
            teacher = trial(a)
            self.assertEqual(teacher.totals,empty_totals())
            self.assertFalse(teacher.peril_rules)
            self.assertEqual(teacher.rows[0]["move_id"],"P001")
            teacher.begin(2)
            match,p = decide(sequence(offset=.08),teacher.peril_rules,OPENING["peril_close"])
            self.assertEqual((match["match"],match["mode"]),("P001","try_other"))
            self.assertTrue(all(choice_at(p,roll)==b for roll in (0.,.25,.5,.99999)))
            for other in (sequence(direction=1),sequence(target=0)):
                info,weights = decide(other,teacher.peril_rules,OPENING["peril_close"])
                self.assertIsNone(info["match"])
                self.assertEqual(weights,OPENING["peril_close"])

    def test_success_and_two_failures_are_not_the_same_feedback(self):
        for bad in (True,False):
            t = trial()
            trial("jump",teacher=t,start=1100,episode=2,injury=bad)
            t.begin(3)
            x = t.peril_rules["P001"]
            if bad:
                self.assertEqual(x["mode"],"both_hurt")
                self.assertGreaterEqual(min(x["probabilities"].values()),.35)
            else:
                self.assertEqual(x["mode"],"learned")
                self.assertGreater(x["probabilities"]["jump"],.8)
            self.assertEqual(t.totals,empty_totals())

    def test_uncertain_incomplete_or_overlapping_evidence_never_forces_a_switch(self):
        p = sequence()
        p["samples"][:5] = [None]*5
        for kwargs in (dict(pattern=p),dict(release="threat"),dict(blocked=6),dict(guard_at=7),
                       dict(gap_at=190),dict(length=10)):
            t = trial(**kwargs)
            t.finish()
            self.assertFalse(t.perils)
            self.assertEqual(t.totals,empty_totals())
        book = trial().perils
        book["P002"] = deepcopy(book["P001"])
        self.assertEqual(identify(template(sequence()),book)[0],"ambiguous")
        self.assertIsNone(identify(template(sequence()),book)[1])

    def test_fake_receipts_cannot_relabel_a_known_move(self):
        t = trial()
        entry = deepcopy(t.rows[0])
        entry["move_id"]="P099"
        with self.assertRaises(ValueError):
            record(deepcopy(t.perils),entry)

    def test_freeze_and_cross_session_replay(self):
        t = trial()
        t.finish()
        with tempfile.TemporaryDirectory() as d:
            db = Path(d)/"sample.db"
            self.assertEqual(_commit(db,t.rows,"fixture")["added"],1)
            self.assertEqual(_commit(db,t.rows,"fixture")["added"],0)
            self.assertEqual(load_perils(db),t.perils)
            self.assertEqual(load(db),empty_totals())
            after = RoundTeacher(perils=load_perils(db))
            after.begin(1)
            self.assertEqual(after.peril_rules["P001"]["probabilities"]["jump"],1.)
            trial("jump",teacher=after,injury=False)
            after.begin(2)
            self.assertEqual(publish(after.perils), after.peril_rules)
            self.assertEqual(load_perils(db), t.perils)

    def test_same_draw_controls_use_the_published_per_move_policy(self):
        t = trial()
        t.begin(2)
        clip = sequence()
        info,odds = decide(clip,t.peril_rules,OPENING["peril_close"])
        p = dict(frame=2,kind="plan",context="peril_close",action="jump",choice="jump",
                 probabilities=odds,peril=info,roll=.9,result="sent")
        cfg = dict(seed=2,keymap=KEYMAP,opening=probabilities(empty_totals()),teacher=t.finish())
        self.assertEqual(draw_changes([p],cfg)["changed"],1)
        self.assertEqual(reward_changes([p],cfg,[dict(frame=2,episode=2)],t.rows)["changed"],1)
        cfg["teacher"]["initial_perils"]=t.perils
        self.assertEqual(draw_changes([p],cfg)["changed"],0)

    def test_wait_for_visible_divergence_and_never_use_a_future_sample(self):
        clip = PerilClip()
        ex = Explorer(3,weights=OPENING)
        # A textured body can still be observed when the blade is occluded.
        im = np.random.default_rng(123).integers(0,255,(540,960,3),dtype=np.uint8)
        info = []
        for i,t in enumerate(range(0,760,20)):
            f = shot(i,t)
            frame = scene(t,warn=.92 if t<=40 else 0.)
            if clip.anchor:
                if t==40:
                    clip.push(f,1,frame["lock"],1.5,0.,(t+1)*MS,lambda:self.fail("future sample"))
                else:
                    clip.push(f,1,frame["lock"],1.5,0.,t*MS,lambda:im)
            plan = ex.step(**frame,peril_clip=clip)
            if plan.get("peril_start"):
                self.assertIsNone(plan["choice"])
                clip.begin(f,plan["peril_start"],1)
            if plan["choice"]:
                info.append((f,plan))
        (f,plan), = info
        self.assertEqual(f["source_ns"],720*MS)
        self.assertEqual(plan["choice"],plan["action"])
        self.assertTrue(all(s["sample_ns"]<=s["source_ns"]<f["source_ns"]
                            for s in plan["peril"]["clip"]["samples"]))

    def test_no_carry_across_interruption_or_reauthorization(self):
        for stamp,auth in ((shot(3,90),1),(shot(2,20),2),(dict(shot(2,20),segment=999),1)):
            clip = PerilClip()
            clip.begin(shot(1,0),"peril_close",1)
            clip.push(stamp,auth,(480,240),1.5,0,0,lambda:self.fail("invalid evidence"))
            self.assertIsNone(clip.anchor)


if __name__=="__main__":
    unittest.main()
