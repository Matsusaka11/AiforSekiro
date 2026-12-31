"""Causal approach, paired grading, and replay. Synthetic images and receipts only."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock

from . import approach_policy as policy, encounters
from .arena import locate
from .exploration import Explorer
from .exploration_feedback import approach_text
from .exploration_insights import approach_summary, draw_changes
from .exploration_learning import RoundTeacher
from .exploration_memory import _check_draw
from .exploration_policy import FLOOR, KEYMAP, OPENING
from .guard_control import MS
from .test_exploration import scene
from .test_exploration_learning import trace
from .test_arena_local import field


def far(t, distance=5., y=125, **kwargs):
    sample = scene(t, view=locate(encounters.MONK, (0,0,0), (distance,0,0)), lock=(480,y))
    sample.update(kwargs)
    return sample


def player(target=encounters.MONK, roll=.2):
    weights = dict(OPENING, approach={"approach":.43, "wait":.57})
    exp = Explorer(17, weights=weights, approach_target=target)
    exp.rng = Mock()
    exp.rng.random.return_value = roll
    return exp


def observe(exp, end=100, **kwargs):
    return [exp.step(**far(t, **kwargs)) for t in range(0, end+1, 20)]


class ApproachTests(TestCase):
    def test_approach_must_use_the_shared_score(self):
        frame = dict(source_ns=0, segment=1)
        plan = dict(lock=(480, 125), sample_ns=0, axis=True, score=.003, threat=.1,
                    closing=0., height=0., distance=5., blade_busy=False, warn=0.,
                    result="idle", advance_ms=0., high_ready=False)
        guard = dict(result="wait",student_score=.003)
        policy.Window(encounters.MONK).verify(frame,guard,plan)
        with self.assertRaises(ValueError):
            policy.Window(encounters.MONK).verify(frame,dict(guard,student_score=.00006,
                                                            exploration_score=.003),plan)
        with self.assertRaises(ValueError):
            policy.Window(encounters.MONK).verify(frame,dict(result="wait"),plan)

    def test_mibu_height_check_requires_stable_feet_and_previous_path_on_this_map(self):
        paths = [[0,0,0],[.75,.15,0],[5,1,0]]
        def course(points, *, speed=0., height=1., distance=5., lock_y=130):
            plan = field(paths=points)
            plan["floor"] = [0.,1.5]
            exp = Explorer(1, weights=OPENING, wall_plan=plan, approach_target=encounters.MONK)
            v = locate(encounters.MONK,(0.,0.,0.),(distance,height,0.))
            rows = [exp.step(**far(t,view=v,height=height,closing=speed,y=lock_y)) for t in range(0,281,20)]
            return rows
        for y in (130,160):
            rows = course(paths,lock_y=y)
            self.assertFalse(any(p.get("choice") for p in rows[:13]))
            self.assertEqual(rows[13]["action"],"approach")
            self.assertTrue(rows[13]["slope_approach"])
            self.assertEqual(bool(rows[13].get("high_approach")),y<150)
        for missing in range(3):
            rows=course(paths[:missing]+paths[missing+1:])
            self.assertFalse(any(q.get("choice") for q in rows))
        self.assertFalse(any(q.get("choice") for q in course([paths[0],[-.1,0,0],paths[2]])))
        for change in (dict(speed=1.3),dict(height=1.26),dict(distance=3.9),dict(lock_y=105)):
            self.assertFalse(any(p.get("choice") for p in course(paths,**change)))

    def test_slope_evidence_cannot_survive_changed_height_or_be_replayed_without_geometry(self):
        from .arena_local import LocalGuide
        paths = [[0,0,0],[.8,.15,0],[5,1,0]]
        terrain=LocalGuide(field(paths=paths)["local"])
        a=policy.Window(encounters.MONK,terrain)
        v=locate(encounters.MONK,(0.,0.,0.),(5.,1.,0.))
        row=dict(lock=(480,120),sample_ns=0,axis=True,score=.01,threat=.1,closing=0.,
                 height=1.,distance=5.,blade_busy=False,warn=0.,result="idle")
        for t in range(0,240,20):
            proof=a.observe(t*MS,1,dict(row,sample_ns=t*MS),view=v)
        self.assertEqual(proof["advance_ms"],220)
        self.assertFalse(proof["slope_ready"])
        next_row=dict(row,sample_ns=240*MS,height=1.12)
        proof=a.observe(240*MS,1,next_row,view=v)
        self.assertEqual(proof["advance_ms"],0)
        self.assertFalse(proof["slope_ready"])
        with self.assertRaises(ValueError):
            a.verify(dict(source_ns=240*MS,segment=1),dict(result="wait",student_score=.01),
                     dict(next_row,**proof))

    def test_extension_is_causal_limited_to_tall_targets_and_walking(self):
        for boss in ("monk", "true_monk"):
            exp = player(encounters.PRIMARY[boss])
            rows = observe(exp)
            self.assertTrue(all(not p.get("choice") for p in rows[:-1]))
            final = rows[-1]
            self.assertTrue(final["high_approach"])
            self.assertEqual((final["context"],final["action"],final["move"]), ("approach","approach","W"))
            self.assertEqual(final["advance_ms"], 100)
            self.assertEqual(exp.rng.random.call_count,1)
        for target in (None, encounters.GENICHIRO, encounters.PRIMARY["owl"]):
            self.assertEqual(observe(player(target),end=400)[-1]["state"], "view_angle")
        self.assertFalse(any(p.get("choice") for p in observe(player(),end=500,distance=2.05)))
        for boss in ("monkeys", "dragon"):
            with self.assertRaises(ValueError):
                player(encounters.TARGETS[boss][0])

    def test_requires_every_sample_and_starts_over_after_a_break(self):
        for patch in (dict(lock=None),dict(lock=(541,130)),dict(lock=(512,125)),
                      dict(lock=(480,109)),dict(lock=(480,345)),dict(score=.06),dict(warn=.46),
                      dict(axis=False),dict(duplicate=True),dict(view=None,closing=None),
                      dict(threat=None),dict(threat=.30),dict(blade_busy=True),dict(sweep=True),
                      dict(sample_ns=None),dict(sample_ns=101*MS),dict(height=.56),dict(closing=2.5),
                      dict(guard=True),dict(segment=2)):
            with self.subTest(patch):
                exp=player()
                observe(exp,end=80)
                self.assertIsNone(exp.step(**far(100,**patch))["choice"])
                self.assertIsNone(exp.step(**far(120))["choice"])
        exp=player()
        observe(exp,end=80)
        self.assertNotIn("high_approach",exp.step(**far(130)))
        self.assertNotIn("high_approach",exp.step(**far(150)))

    def test_wait_roll_becomes_less_likely_but_the_round_weights_are_unchanged(self):
        exp=player(roll=.65)
        initial=deepcopy(exp.weights)
        rows=observe(exp,end=480)
        choices=[p for p in rows if p.get("choice")]
        self.assertEqual([p["choice"] for p in choices],["wait","approach"])
        self.assertIsNone(choices[0]["action"])
        self.assertTrue(all(p["state"]=="cooldown" for p in rows[6:23]))
        self.assertEqual(rows[6]["ready_ns"],450*MS)
        self.assertGreater(choices[1]["probabilities"]["approach"],choices[0]["probabilities"]["approach"])
        self.assertEqual(exp.weights,initial)
        self.assertEqual(policy.distribution(initial["approach"],0),initial["approach"])
        self.assertAlmostEqual(policy.distribution(initial["approach"],250)["wait"],.31)
        self.assertEqual(policy.distribution(initial["approach"],50000)["wait"],FLOOR)

    def test_ordinary_openings_are_unchanged_when_evidence_is_missing_or_experiment_off(self):
        for target,kwargs in [(None,{}),(encounters.MONK,dict(blade_busy=True))]:
            exp=player(target)
            final=observe(exp,end=100,y=200,**kwargs)[-1]
            self.assertEqual(final["probabilities"],exp.weights["approach"])
            self.assertNotIn("advance_ms",final)
        def draws(exp):
            return [(i,p["probabilities"]) for i,p in enumerate(observe(exp,y=200,distance=1.5))
                    if p.get("choice")]
        active = draws(player())
        self.assertTrue(active)
        self.assertEqual(active,draws(player(None)))

    def test_approved_w_can_continue_but_loses_to_guard_and_danger(self):
        walking=dict(action="approach",move="W")
        for overrides in (dict(guard=True),dict(warn=.9),dict(sweep=True),dict(blade_busy=True),
                          dict(distance=1.8),dict(lock=None),dict(sample_ns=None),dict(duplicate=True)):
            with self.subTest(overrides):
                exp=player()
                observe(exp,end=100,y=152)
                hold=exp.step(**far(120,y=145,busy=True,ongoing=walking))
                self.assertFalse(hold["cancel"])
                p=exp.step(**far(140,y=145,busy=True,ongoing=walking,**overrides))
                self.assertTrue(p["cancel"])
        e=player()
        observe(e,end=80)
        self.assertEqual(e.step(**far(100,busy=True,ongoing=dict(action="thrust",move=None)))["state"],"view_angle")

    def test_replay_resets_on_authorization_and_rejects_invented_evidence(self):
        verifier=policy.Window(encounters.MONK)
        rows=observe(player())
        guard=dict(authorization=1,student_score=.01,result="wait")
        for t,p in enumerate(rows):
            f=dict(segment=3,source_ns=t*20*MS)
            verifier.verify(f,guard,dict(p,result="idle"))
        for change in (dict(authorization=2),dict(held_before=True),dict(student_score=.7)):
            with self.assertRaises(ValueError):
                policy.Window(encounters.MONK).verify(f,dict(guard,**change),dict(p,result="idle"))
        for mutate in (dict(advance_ms=500),dict(action="attack"),dict(high_approach=False)):
            verifier=policy.Window(encounters.MONK)
            for t,q in enumerate(rows[:-1]):
                verifier.verify(dict(segment=3,source_ns=t*20*MS),guard,dict(q,result="idle"))
            with self.assertRaises(ValueError):
                verifier.verify(f,guard,dict(p,result="idle",**mutate))

    def test_draw_replays_without_counting_the_time_rule_as_learning(self):
        exp=player(roll=.5)
        p=dict(observe(exp)[-1],kind="plan",result="sent",frame=5)
        self.assertEqual(p["choice"],"approach")
        config=dict(keymap=KEYMAP,opening=exp.weights,approach_version=policy.VERSION,seed=17)
        self.assertEqual(draw_changes([p],config)["changed"],0)
        g=dict(frame=5,kind="decision",result="wait",armed=False)
        stats=approach_summary([dict(p,source_ns=100*MS)],[g],
                               [dict(context="approach",frame=5,episode=1,action="approach",exclusion=None)],
                               rounds=[dict(episode=1,probabilities=exp.weights)])
        self.assertEqual((stats["ramp_checked"],stats["ramp_changes"]),(1,1))
        self.assertIn("1 次会从前进变成等待",approach_text(stats))
        _check_draw(p,exp.weights,True,None,active_approach=True)
        for change in (dict(roll=.99),dict(advance_ms=0.),dict(move="D"),dict(probabilities=exp.weights["approach"])):
            with self.assertRaises(ValueError):
                _check_draw(dict(p,**change),exp.weights,True,None,active_approach=True)


class GradingTests(TestCase):
    def test_wall_hint_alone_does_not_end_a_valid_walk_or_wait(self):
        idle=dict(decision_ns=45*MS,cancel=False,state="cooldown",distance=6.8,risk=True,
                  clearance=None,wall={"basis":"history"})
        self.assertIsNone(policy.interruption(idle,0))
        self.assertEqual(policy.interruption(dict(idle,wall=None,clearance=1.1),0),"brake")
        self.assertEqual(policy.interruption(dict(idle,distance=2.),0),"brake")
        self.assertIsNone(policy.interruption(dict(idle,decision_ns=150*MS,cancel=True),0))

    def grade(self,action,at=5,*,enabled=True,change=None):
        teacher=RoundTeacher(keep_rows=True)
        original=teacher.observe
        def step(frame,recent,guard,p,keys):
            if not p["frame"] and enabled:
                p["approach_version"]=policy.VERSION
            if p["frame"]==at:
                p.update(state="view_angle",cancel=True)
            original(frame,recent,guard,p,keys)
        teacher.observe=step
        trace(action,group="approach",teacher=teacher,change=change,
              release="view_angle" if at<8 else "duration")
        return teacher.finish(),teacher.rows[0]

    def test_interrupted_wait_and_walk_are_both_excluded_without_zero_reward(self):
        for action in ("wait","approach"):
            result,row=self.grade(action)
            self.assertEqual(result["approach_version"],policy.VERSION)
            self.assertEqual(row["exclusion"],"unstable_approach")
            self.assertEqual(row["approach_interruption"]["reason"],"view_angle")
            self.assertNotIn("reward",row)
            self.assertEqual(result["next_weights"]["approach"],OPENING["approach"])
            self.assertIsNone(self.grade(action,at=8)[1]["exclusion"])
        self.assertIsNone(self.grade("wait",enabled=False)[1]["exclusion"])
        self.assertEqual(self.grade("approach",enabled=False)[1]["exclusion"],"cut_short")

    def test_hits_confirmed_before_cancellation_are_preserved_without_future_damage(self):
        for action in ("wait","approach"):
            for side in ("wolf","enemy"):
                def loss(t):
                    if t<180:
                        return {}
                    return {side+"_hp": (1000 if side=="wolf" else 10000)-(100 if t<260 else 200)}
                _,row=self.grade(action,change=loss)
                self.assertIsNone(row["exclusion"])
                self.assertTrue(row["contact_before_stop"])
                self.assertEqual(row[side+"_hp_loss"],100)
                self.assertEqual(row["reward"]>0,side=="enemy")
                self.assertNotIn("follow_until_ns",row)

    def test_silence_excludes_held_keys_and_disjoint_authorization(self):
        plans=[dict(frame=i,source_ns=i*20*MS,kind="plan",state="view_angle",result="idle",
                    segment=1,authorization=3) for i in range(211)]
        guards=[dict(frame=i,kind="decision",held_before=False,held_after=False,result="wait",
                     armed=True,authorization=3) for i in range(len(plans))]
        long_gap=approach_summary(plans,guards,[])
        self.assertEqual(long_gap["long_idle_s"],4.2)
        self.assertEqual(long_gap["long_gaps"][0],dict(start_frame=0,middle_frame=105,end_frame=210,seconds=4.2,
                                                     state_seconds={"view_angle":4.2}))
        self.assertIn("4.20 秒",approach_text(long_gap))
        frames={p["frame"]:p for p in plans}
        detail=approach_text(long_gap,frames,lambda f,tag:f'{tag} {f["frame"]}')
        self.assertIn("视角限制 4.20 秒",detail)
        self.assertIn("中间 105",detail)
        keys=[dict(kind="key",key="W",down=down,end_ns=t*MS,result="sent") for down,t in [(True,1700),(False,2500)]]
        self.assertEqual(approach_summary(plans+keys,guards,[])["long_gaps"],[])
        guards[75]["armed"]=guards[150]["armed"]=False
        self.assertEqual(approach_summary(plans,guards,[])["long_gaps"],[])
