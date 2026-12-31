"""In-fight teacher checks. No operating system input or game process."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock

from .battle_coach import Advice, Coach, advise, choose, LIFETIME, HISTORY
from .exploration import Explorer
from .exploration_learning import RoundTeacher
from .exploration_memory import _check_draw
from .exploration_policy import OPENING
from .guard_control import MS
from .recording import identity
from .test_recording import shot


class PracticeTests(TestCase):
    def setUp(self):
        self.coach = Coach()
        self.guard = dict(authorization=1,binding="right-mouse",timeline="live",armed=True,result="wait")
        self.frame = shot(100,2000)
        self.coach.prepare(self.frame,self.guard)

    def tick(self, *, delta=20, **fields):
        s = self.frame
        self.frame = dict(s,frame=s["frame"]+1,source_ns=s["source_ns"]+delta*MS,
                          capture_start_ns=s["capture_start_ns"]+delta*MS)
        self.frame.update(fields)
        return self.coach.prepare(self.frame,self.guard)

    def trial(self, number, score, *, strategy=None, action="attack", **fields):
        end = self.coach.now-10*MS
        entry = dict(frame=number,context="near",start_ns=end-650*MS,observed_until_ns=end,
                     reward=score,action=action,strategy=strategy)
        entry.update(fields)
        return dict(entry=entry,authorization=self.guard["authorization"],track=identity(self.frame))

    def advise(self, *, strategy=None):
        self.coach.settle(self.trial(1,-.5,strategy=strategy),None)
        self.assertFalse(self.tick())
        self.coach.settle(self.trial(2,0.,strategy=strategy),"horizon")
        return self.tick()

    def test_actor_changes_same_roll_and_verifier_rejects_tampering(self):
        practice = self.advise()
        actor = Explorer(9)
        actor.practice = practice
        actor.rng = Mock()
        actor.rng.random.return_value = .7
        plan = actor._choice("near",OPENING["near"].items())
        actor.rng.random.assert_called_once()
        self.assertEqual(plan["practice"]["original"],"attack")
        self.assertEqual(plan["choice"],"circle")
        self.assertAlmostEqual(sum(plan["probabilities"].values()),1.)
        self.assertEqual(min(plan["probabilities"].values()),.08)
        self.assertEqual(plan["practice"]["transfer"],.25)
        plan.update(action="circle",result="sent",frame=self.frame["frame"])
        _check_draw(plan,OPENING,{},None,practice=practice)
        for changed in ("number","changed","transfer"):
            forged = deepcopy(plan)
            forged["practice"][changed] = -1
            with self.assertRaises(ValueError):
                _check_draw(forged,OPENING,{},None,practice=practice)
        self.coach.used(plan,[dict(frame=plan["frame"],down=True,result="sent")])
        self.assertFalse(self.tick())
        self.coach.settle(self.trial(plan["frame"],.4,action="circle",practice=plan["practice"]),None)
        log = self.coach.finish()
        self.assertEqual(log["counts"]["changed"],1)
        self.assertEqual([r["event"] for r in log["events"]],["issue","draw","stop","feedback"])
        self.assertTrue(all(q["until_ns"]<=log["events"][0]["cutoff_ns"] for q in log["events"][0]["evidence"]))

    def test_direct_transfer_preserves_all_draws_for_the_middle_option(self):
        from collections import Counter
        practice = {("near",None,None):Advice(4,"attack","wait",.25)}
        selected = Counter()
        for i in range(1000):
            roll = (i+.5)/1000
            adjusted, hint = advise(OPENING["near"],roll,"near",None,practice)
            pick = choose(adjusted,roll,hint)
            selected[pick] += 1
            if hint["changed"]:
                self.assertEqual((hint["original"],pick),("attack","wait"))
            self.assertEqual(pick=="circle",840<=i<920)
        self.assertEqual(selected,dict(attack=590,circle=80,wait=330))
        adjusted, hint = advise(OPENING["near"],.65,"near",None,practice)
        plan = dict(context="near",practice=hint,roll=.65,probabilities=adjusted,
                    choice="wait",action=None)
        _check_draw(plan,OPENING,{},None,practice=practice)
        with self.assertRaises(ValueError):
            _check_draw(dict(plan,probabilities=OPENING["near"]),OPENING,{},None,practice=practice)

    def test_absent_receipts_and_unrelated_situations(self):
        exact = {"cue":{"label":"A011","phase":3}}
        practice = self.advise(strategy=exact)
        for context, strategy in (("peril_close",None),("approach",None),("pressure",exact),
                                  ("near",None),("near",{"cue":{"label":"A011","phase":4}})):
            self.assertEqual(advise(OPENING[context],.7,context,strategy,practice),(OPENING[context],None))
        _, instruction = advise(OPENING["near"],.7,"near",exact,practice)
        self.coach.used(dict(context="near",strategy=exact,practice=instruction,frame=5,
                             choice="circle",result="sent"),[])
        self.assertTrue(self.tick())
        self.assertEqual(self.coach.finish()["counts"]["changed"],0)

    def test_credit_close_never_changes_the_current_publication(self):
        t = RoundTeacher(keep_rows=True,coaching=True)
        t.coach = self.coach
        self.coach.settle(self.trial(1,-.4),None)
        self.frame = shot(101,2020)
        t.prepare(self.frame,[],self.guard)
        self.assertFalse(t.practice)
        self.coach.settle(self.trial(2,-.7),"hp_change")
        self.assertFalse(t.practice)
        self.assertTrue(self.tick())

    def test_future_excluded_terminal_or_interrupted_evidence_cannot_instruct(self):
        for field in ("terminal","late_terminal","exclusion","injury_timing","peril"):
            self.coach.settle(self.trial(1,-.6,**{field:True}),None)
        for reason in ("incomplete","refill","overlapping_strikes","cut_short","state_gap","knockdown"):
            self.coach.settle(self.trial(1,-.6),reason)
        self.assertFalse(self.coach.history)
        for field in ("observed_until_ns","follow_until_ns"):
            with self.assertRaises(ValueError):
                self.coach.settle(self.trial(2,-1.,**{field:self.coach.now+1}),None)

    def test_learn_from_closed_earlier_round_but_never_reuse_an_active_instruction(self):
        self.coach.settle(self.trial(1,-.4),None)
        self.assertFalse(self.tick(episode=2,segment=2))
        self.coach.settle(self.trial(2,-.6),None)
        self.assertTrue(self.tick())
        self.guard["authorization"]=2
        self.assertFalse(self.tick())
        self.coach.settle(self.trial(3,-.6),None)
        self.assertFalse(self.tick(run_id="different"))
        self.coach.settle(self.trial(4,-.6),None)
        self.assertFalse(self.tick())
        self.tick(delta=HISTORY//MS+1)
        self.assertFalse(self.coach.history)

    def test_lifetime_opportunities_and_success_are_bounded(self):
        p = self.advise()
        _, instruction = advise(OPENING["near"],.1,"near",None,p)
        for i in range(2):
            self.coach.used(dict(context="near",choice="attack",practice=instruction,frame=i,result="sent"),
                            [dict(frame=i,down=True,result="sent")])
            self.assertEqual(bool(self.tick()),not i)
        self.assertEqual(self.coach.events[-1]["reason"],"budget")
        self.advise()
        for _ in range(LIFETIME//(20*MS)):
            self.tick()
        self.assertEqual(self.coach.events[-1]["reason"],"expired")
        self.advise()
        self.coach.settle(self.trial(7,.5),None)
        self.assertEqual(self.coach.events[-1]["reason"],"recovered")

    def test_three_neutral_attempts_lead_to_a_smaller_experiment(self):
        for n in range(3):
            self.coach.settle(self.trial(n,0.),None)
            self.assertEqual(bool(self.tick()),n==2)
        self.assertEqual(self.coach.events[-1]["max_transfer"],.12)
