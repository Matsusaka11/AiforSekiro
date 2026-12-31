"""Synthetic arena, history and timing checks. No game process, devices or live memory."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import arena, arena_memory as memory, encounters, exploration_review
from .arena_escape import WallGuide
from .exploration import Explorer, UNCERTAIN_RED
from .exploration_insights import draw_changes
from .exploration_policy import KEYMAP, OPENING
from .guard_control import MS
from .weapon_geometry import unsafe_dash

BOSS = "monk"


def profile(uid="earlier", *, width=20, boss=BOSS):
    bounds = [-width/2*abs(x)-10*abs(z) for x,z in memory.DIRECTIONS]
    return dict(boss=boss,uid=uid,version=memory.VERSION,map_id=encounters.BY_KEY[boss].map_id,
                samples=200,floor=[0,0],bounds=bounds,wolf_bounds=bounds.copy(),repeat_bounds=bounds.copy())


def plan():
    return memory.combine(BOSS,[profile()])


def weak_edge():
    # The boss reached x=-10 but Wolf's nearest confirmed visits were at -8.
    item = profile()
    item["wolf_bounds"] = profile(width=16)["bounds"]
    item["repeat_bounds"] = item["wolf_bounds"].copy()
    return memory.combine(BOSS,[item])


def policy(**kwargs):
    return Explorer(123,weights=OPENING,wall_plan=kwargs.pop("wall_plan",plan()),**kwargs)


def scene(ms,x=-9.6,d=3.6,z=0.,y=0.,target=arena.MONK,**kwargs):
    view = arena.locate(target,(x,y,z),(x+d,y,z),(0,0,0))
    data = dict(now=ms*MS,segment=1,view=view,score=.01,lock=(480,120),axis=True,warn=0.,
                closing=0.,height=0.,threat=.03,sweep=False,sample_ns=ms*MS,blade_busy=False)
    return dict(data,**kwargs)


def steps(ctrl,duration=500,**kwargs):
    return [ctrl.step(**scene(t,**kwargs)) for t in range(0,duration,20)]


def footprints(count=100):
    frames,states,guards = [],[],[]
    for i in range(count):
        t = (100+80*i)*MS
        identity = dict(run_id="earlier",target_id=arena.MONK,segment=1,episode=1,track_start_ns=0)
        frames.append(dict(identity,frame=i,source_ns=t,capture_start_ns=t))
        guards.append(dict(run_id="earlier",frame=i,kind="decision",result="wait",armed=True,
                           source_ns=t,segment=1,position_sample_ns=t-MS))
        x,z = (i%10-5)*2.,(i//10-5)*2.
        states.append(dict(identity,sample_start_ns=t-2*MS,sample_end_ns=t-MS,sample_ns=t-MS,
                           coordinate_status="valid",wolf_xyz=[x,0,z],enemy_xyz=[x+2,0,z],
                           wolf_hp=object(),enemy_hp=object()))
    return frames,states,guards


class MemoryTests(unittest.TestCase):
    def test_fit_only_authorized_nonduplicates_no_outcomes(self):
        f,p,g = footprints()
        f[0]["duplicate_image"] = True
        g[1]["armed"] = False
        g[2]["result"] = "blocked"
        g[3]["kind"] = "skip"
        g[4]["position_sample_ns"] = None
        p[5]["wolf_xyz"][1] = 60
        r = memory.fit(BOSS,"earlier",f,p,g)
        self.assertEqual(r["samples"],94)
        self.assertTrue(memory.valid_plan(memory.combine(BOSS,[r])))
        self.assertEqual(r["floor"],[0,0])
        self.assertIsNone(memory.fit(BOSS,"earlier",*footprints(59)))

    def test_mixing_and_late_reads_rejected(self):
        for key,value in [("segment",3),("run_id","other"),("target_id",arena.TARGET),
                          ("sample_start_ns",-1),("coordinate_status","pending"),
                          ("sample_end_ns",100*MS)]:
            f,p,g = footprints()
            p[0][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                memory.fit(BOSS,"earlier",f,p,g)
        f,p,g = footprints()
        f[0]["capture_start_ns"] = 98*MS
        with self.assertRaises(ValueError):
            memory.fit(BOSS,"earlier",f,p,g)
        with self.assertRaises(ValueError):
            memory.fit("true_monk","earlier",*footprints())

    def test_no_cross_boss_memory_or_tiny_footprints(self):
        self.assertFalse(memory.combine(BOSS,[profile(width=4)])["sources"])
        for rows in [[profile(boss="true_monk")],[profile(),profile()],[None],
                     [dict(profile(),map_id="other")],[dict(profile(),floor=[1,17.1])]]:
            with self.assertRaises(ValueError):
                memory.combine(BOSS,rows)
        for bad in [dict(plan(),bounds=[]),dict(plan(),map_id="unknown"),dict(plan(),roof=True),
                    dict(plan(),bounds=[float("nan")]*32),dict(plan(),sources=[])]:
            with self.assertRaises(ValueError):
                WallGuide(bad)

    def test_one_episode_never_validates_itself_even_if_very_long(self):
        first = memory.fit(BOSS,"earlier",*footprints())
        self.assertEqual(first["repeat_bounds"],[])
        self.assertEqual(memory.combine(BOSS,[first])["sources"],[])
        second = dict(first,uid="next")
        field = memory.combine(BOSS,[first,second])
        self.assertEqual(field["repeat_bounds"],first["wolf_bounds"])
        self.assertTrue(memory.valid_plan(field))

    def test_registration_is_authoritative_and_per_boss(self):
        with TemporaryDirectory() as td,patch.object(encounters,"ROOT",Path(td)):
            folder = encounters.bank(BOSS)
            folder.mkdir(parents=True)
            db = sqlite3.connect(folder/"motions.sqlite3")
            try:
                db.execute("CREATE TABLE runs (run_id,source,context)")
                for n in range(6):
                    uid = str(n)*32
                    info = dict(mode="recorded",policy="weapon_live",binding="right-mouse",
                                exploration=dict(live=True,footprint=profile(uid)))
                    if n==1:
                        info["mode"] = "replay"
                    if n==2:
                        info["exploration"]["live"] = False
                    if n==3:
                        info["exploration"]["footprint"] = profile("other")
                    if n==4:
                        del info["exploration"]["footprint"]
                        path = memory._legacy_path(BOSS,uid)
                        path.parent.mkdir(parents=True)
                        path.write_text(json.dumps(profile(uid)),encoding="utf8")
                    if n==5:
                        info["exploration"]["footprint"] = profile(uid,boss="true_monk")
                    db.execute("INSERT INTO runs VALUES (?,?,?)",(uid,"no raw I/O",json.dumps(info)))
                db.commit()
            finally:
                db.close()
            self.assertEqual(memory.prepare(BOSS)["sources"],["4"*32,"0"*32])
            self.assertFalse(memory.prepare("true_monk")["sources"])
            self.assertIsNone(memory._legacy_path(BOSS,"../path"))

    def test_routes_and_roof_height(self):
        self.assertEqual({k for k in encounters.NAMES if not memory.supported(k)},
                         {"genichiro","monkeys","dragon"})
        for boss in memory.ROOFTOP:
            guide = WallGuide(memory.combine(boss,[]))
            target = encounters.PRIMARY[boss]
            def test(y):
                v = arena.locate(target,(-111.8753,y,221.7623),(-111.6137,y,222.7905))
                return guide.observe(20*MS,v,(470,220),19*MS,False)
            self.assertFalse(test(44.))
            guide.reset()
            self.assertEqual(test(54.)["basis"],"roof")


class EscapeTests(unittest.TestCase):
    def test_deterministic_wall_escape_does_not_break_policy_replay(self):
        cfg = dict(seed=123,keymap=KEYMAP,opening=OPENING)
        escape = dict(steps(policy(),320)[-1],kind="plan",frame=15,result="sent")
        self.assertEqual(escape["choice"],"escape")
        self.assertNotIn("roll",escape)
        sampled = dict(kind="plan",frame=60,context="near",choice="attack",roll=0.,
                       probabilities={"attack":1.},result="sent")
        before = draw_changes([sampled],cfg)
        self.assertEqual(before["total"],1)
        self.assertEqual(draw_changes([escape,sampled],cfg),before)
        self.assertEqual(draw_changes([escape],cfg)["total"],0)
        for broken in (dict(escape,wall=None),dict(escape,probabilities={"escape":1.}),
                       {k:v for k,v in sampled.items() if k != "roll"}):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                draw_changes([broken],cfg)

    def test_missing_draw_is_not_inferred_from_an_old_seed(self):
        cfg = dict(seed=1, opening={"near":{"attack":.5,"wait":.5}})
        sampled = dict(kind="plan",context="near",choice="wait",probabilities=cfg["opening"]["near"])
        with self.assertRaisesRegex(ValueError, "抽签值"):
            draw_changes([sampled], cfg)

    def test_enemy_only_edge_is_not_confident_enough(self):
        trace = profile()
        trace["wolf_bounds"] = profile(width=12)["bounds"]
        trace["repeat_bounds"] = trace["wolf_bounds"]
        ctrl = policy(wall_plan=memory.combine(BOSS,[trace]))
        self.assertFalse(any(row.get("wall") for row in steps(ctrl,1000)))
        ctrl = policy(wall_plan=memory.combine(BOSS,[trace,profile(uid="second")]))
        self.assertEqual(steps(ctrl,320)[-1]["action"],"escape")

    def test_history_waits_for_real_stall_and_stable_direction(self):
        rows = steps(policy(),320)
        self.assertFalse(any(p["action"] for p in rows[:-1]))
        last = rows[-1]
        self.assertEqual((last["action"],last["move"]),("escape","W"))
        self.assertEqual(last["wall"]["basis"],"history")
        self.assertGreater(last["wall"]["projected_gain"],0)
        self.assertIsNone(last["clearance"])
        self.assertIsNone(last["back"])

    def test_close_enemy_cannot_be_crossed_or_backstepped_into_wall(self):
        q = steps(policy(),320,d=1.6)[-1]
        self.assertIn(q["move"],("WA","WD"))
        self.assertGreater(q["wall"]["dx"],0.)
        self.assertGreaterEqual(q["wall"]["camera_gain"],0.)
        self.assertFalse(any(p["action"] for p in steps(policy(),d=.6)))

    def test_open_ground_tall_boss_and_wrong_floor_do_not_cause_a_dash(self):
        for opts in (dict(x=0.,d=1.4),dict(y=2.),dict(d=11.),dict(target=encounters.PRIMARY["true_monk"]),
                     dict(x=-15.),dict(d=4.,lock=(480,240))):
            with self.subTest(opts=opts):
                self.assertFalse(any(p.get("wall") or p["action"]=="escape"
                                     for p in steps(policy(),800,**opts)))

    def test_no_guard_peril_or_missing_blade_override(self):
        for opts in [dict(guard=True),dict(sweep=True),dict(warn=.99),dict(warn=UNCERTAIN_RED),
                     dict(lock=None),dict(lock=(480,30)),dict(lock=(601,120)),dict(score=.1),
                     dict(busy=True),dict(blade_busy=True),dict(axis=False),dict(closing=3.5),
                     dict(height=1.),dict(threat=.45),dict(threat=None),dict(duplicate=True),
                     dict(view=None),dict(sample_ns=None)]:
            with self.subTest(opts=opts):
                self.assertFalse(any(p["action"]=="escape" for p in steps(policy(),**opts)))

    def test_repeated_stale_or_future_pair_resets_quiet_window(self):
        for bad in [260,301,280]:
            ctrl=policy()
            steps(ctrl,300)
            p=ctrl.step(**scene(300,sample_ns=bad*MS))
            self.assertFalse(p.get("wall"))
            self.assertFalse(ctrl.step(**scene(320))["action"])

    def test_segment_teleport_lock_spike_and_long_gap_clear_stability(self):
        for t,opts in [(300,dict(segment=2)),(300,dict(x=9.6,d=-3.6)),(400,{}),
                       (300,dict(lock=(544,120))),(300,dict(guard=True))]:
            ctrl=policy()
            steps(ctrl,300)
            self.assertNotEqual(ctrl.step(**scene(t,**opts))["action"],"escape")
            self.assertNotEqual(ctrl.step(**scene(t+20))["action"],"escape")

    def test_off_does_not_change_ordinary_action_or_random_draws(self):
        shadow = policy(auto_escape=False)
        original = policy(wall_plan=None,auto_escape=False)
        signals=0
        for t in range(0,1800,20):
            data = scene(t,d=1.9,lock=(480,210))
            a,b = shadow.step(**data),original.step(**data)
            signals += "wall" in a
            for key in ["state","choice","action","move","cancel","intent"]:
                self.assertEqual(a[key],b[key])
            self.assertEqual(shadow.rng.getstate(),original.rng.getstate())
        self.assertGreater(signals,0)

    def test_movement_does_not_cancel_its_own_press_but_interruptions_win(self):
        for opts,keep in [({},True),(dict(guard=True),False),(dict(warn=.99),False),
                          (dict(blade_busy=True),False),(dict(view=None),False),
                          (dict(duplicate=True),False),(dict(d=-3.6),False)]:
            ctrl = policy()
            p = steps(ctrl,320)[-1]
            q = ctrl.step(**scene(320,x=-9.,busy=True,ongoing=p,**opts))
            self.assertEqual(q["cancel"],not keep)

    def test_no_displacement_retries_another_heading_and_limits_survive_gaps(self):
        ctrl=policy()
        sent=[]
        for t in range(0,6000,20):
            if t in (2400,4000):
                ctrl.reset()
            p=ctrl.step(**scene(t))
            if p["action"]=="escape":
                sent.append((t,p["move"]))
        self.assertEqual(len(sent),2)
        self.assertNotEqual(sent[0][1],sent[1][1])
        self.assertGreaterEqual(sent[1][0]-sent[0][0],1800)
        self.assertTrue(any(ctrl.step(**scene(t))["action"]=="escape"
                            for t in range(6000,6800,20)))

    def test_first_visit_requires_a_route_and_sustained_pressure(self):
        def first_visit(retreat,approach,reset=False):
            ctrl=policy(wall_plan=memory.combine(BOSS,[]))
            trace=[]
            for t in range(0,2000,20):
                x = -min(4.,t*.005) if retreat else 0.
                d = max(2.,4.-max(t-900,0)*.004) if approach else 2.5
                trace.append(ctrl.step(**scene(t,x=x,d=d,segment=2 if reset and t>=950 else 1)))
            return [row for row in trace if row["action"]=="escape"]
        self.assertFalse(first_visit(False,True))
        self.assertFalse(first_visit(True,False))
        self.assertFalse(first_visit(True,True,reset=True))
        moves = first_visit(True,True)
        self.assertEqual(len(moves),1)
        self.assertEqual(moves[0]["wall"]["basis"],"trail")
        self.assertIn(moves[0]["move"],("WA","WD"))

    def test_weapon_veto_uses_speed_even_at_low_confidence(self):
        blade = dict(length=130.)
        def cue(**kwargs):
            return dict(blade=blade,motion=dict(dict(inward=0.,spin=.1),**kwargs),
                        reliability=.05,ttc_ms=None)
        self.assertFalse(unsafe_dash(cue()))
        for v in [None,{},cue(inward=12.),cue(spin=-16.),dict(cue(),ttc_ms=120.)]:
            self.assertTrue(unsafe_dash(v))


class RecoveryTests(unittest.TestCase):
    def control(self,**kwargs):
        return policy(wall_plan=memory.with_recovery(weak_edge()),**kwargs)

    def test_only_new_trial_relaxes_an_unconfirmed_side_after_stall_and_quiet_period(self):
        old = policy(wall_plan=weak_edge())
        self.assertFalse(any(q.get("wall") for q in steps(old,1500,x=-11.2)))
        trace = steps(self.control(),1320,x=-11.2)
        self.assertTrue(all("wall" not in q for q in trace[:60]))
        self.assertTrue(all(q["action"] is None for q in trace[:-1]))
        self.assertEqual(trace[-1]["wall"]["basis"],"recovery")
        self.assertEqual(trace[-1]["wall"]["stalled_ms"],1300)
        self.assertEqual((trace[-1]["action"],trace[-1]["move"]),("escape","W"))
        self.assertNotIn("roll",trace[-1])
        enabled = policy(wall_plan=memory.with_recovery(plan()))
        self.assertEqual(steps(enabled,320)[-1]["wall"]["basis"],"history")

    def test_stall_requires_history_and_an_unconfirmed_map_edge(self):
        self.assertIsNone(memory.with_recovery(None))
        cold = memory.combine(BOSS,[])
        roof = memory.combine("owl",[profile(boss="owl")])
        for field in (cold,roof):
            self.assertNotIn("recovery",memory.with_recovery(field))
            with self.assertRaises(ValueError):
                WallGuide(dict(field,recovery=memory.RECOVERY))
        with self.assertRaises(ValueError):
            WallGuide(dict(weak_edge(),recovery="invalid"))
        for opts in (dict(x=-9.8),dict(x=0.),dict(x=-10.5),dict(x=-13.3),
                     dict(y=1.2),dict(d=7.1),dict(lock=(480,215)),dict(lock=None),
                     dict(target=encounters.PRIMARY["true_monk"])):
            with self.subTest(opts=opts):
                trace = steps(self.control(),1600,**dict({"x":-11.2},**opts))
                self.assertFalse(any(q.get("wall") or q["action"]=="escape" for q in trace))

    def test_pay_attention_to_preceding_second_not_one_bad_camera_frame(self):
        ctrl = self.control()
        for t in range(0,1540,20):
            row = ctrl.step(**scene(t,x=-11.2,lock=(480,240 if t<1200 else 120)))
            self.assertNotIn("wall",row)
        self.assertTrue(any(ctrl.step(**scene(t,x=-11.2))["action"]=="escape"
                            for t in range(1540,2040,20)))

    def test_fresh_pair_stable_camera_and_uninterrupted_permission_required(self):
        for gate in (dict(guard=True),dict(blade_busy=True),dict(sweep=True),
                     dict(warn=.99),dict(busy=True),dict(duplicate=True),dict(view=None),
                     dict(sample_ns=1301*MS),dict(sample_ns=1280*MS),dict(lock=(480,250)),
                     dict(height=1.0),dict(threat=.45),dict(score=.10)):
            with self.subTest(gate=gate):
                ctrl = self.control()
                steps(ctrl,1300,x=-11.2)
                self.assertNotEqual(ctrl.step(**scene(1300,x=-11.2,**gate))["action"],"escape")
                self.assertNotEqual(ctrl.step(**scene(1320,x=-11.2))["action"],"escape")
        for t,opts in [(1300,dict(segment=2)),(1400,{}),(1300,dict(x=-11.8))]:
            ctrl = self.control()
            steps(ctrl,1300,x=-11.2)
            self.assertNotIn("wall",ctrl.step(**scene(t,**dict({"x":-11.2},**opts))))

    def test_recovery_off_and_world_direction_retry(self):
        trace = steps(self.control(auto_escape=False),1800,x=-11.2)
        self.assertTrue(any(q.get("wall") for q in trace))
        self.assertFalse(any(q["action"]=="escape" for q in trace))
        trace = steps(self.control(),7200,x=-11.2)
        sent = [(i*20,q["move"]) for i,q in enumerate(trace) if q["action"]=="escape"]
        self.assertEqual(len(sent),2)
        self.assertGreaterEqual(sent[1][0]-sent[0][0],1800)
        self.assertNotEqual(sent[0][1],sent[1][1])


class ReviewTests(unittest.TestCase):
    @staticmethod
    def record(displacement=1.,visible=True,release="duration",damage=0,refill=False,duplicate=False,
               recovery=False):
        field = memory.with_recovery(weak_edge()) if recovery else plan()
        ctrl = policy(wall_plan=field)
        initial = -11.2 if recovery else -9.6
        after = 1500 if recovery else 500
        f,states,guards,journal = [],[],[],[]
        ident = dict(run_id="test",segment=1,episode=1,target_id=arena.MONK,track_start_ns=0)
        for i in range(115 if recovery else 45):
            ms=i*20
            now=ms*MS
            x=initial+(displacement if ms>=after else 0.)
            view = (480,120) if visible or ms<=after-200 else None
            q=ctrl.step(**scene(ms,x=x,lock=view,sample_ns=now))
            f.append(dict(ident,frame=i,source_ns=now,capture_start_ns=now,
                          duplicate_image=duplicate and ms>300))
            states.append(dict(ident,sample_ns=now,sample_start_ns=now,sample_end_ns=now,
                               coordinate_status="valid",wolf_xyz=[x,0,0],enemy_xyz=[-6,0,0],
                               wolf_hp=100 if ms<after else 110 if refill else 100-damage,enemy_hp=100))
            guards.append(dict(ident,seq=i,frame=i,kind="decision",result="wait",request="wait",
                               source_ns=now,decision_ns=now+MS,position_sample_ns=now,
                               held_after=False,armed=True,authorization=1))
            q.update(kind="plan",frame=i,segment=1,source_ns=now,start_ns=now+MS,
                     decision_ns=now+2*MS,guard_seq=i,authorization=1,result="sent" if q["action"] else "idle")
            if not i:
                q.update(keymap=KEYMAP,auto_escape=True,wall_plan=deepcopy(field))
            journal.append(q)
            if q["action"]:
                for key,down,at in [("W",True,3),("space",True,4),("space",False,69),("W",False,70)]:
                    journal.append(dict(kind="key",frame=i,action="escape",key=key,down=down,
                                       start_ns=now+at*MS,end_ns=now+at*MS,result="sent",reason=release))
        cfg=dict(live_input=True,exploration=dict(keymap=KEYMAP,auto_escape=True,mode="peril",seed=123,
                 wall_plan=field,counts=Counter(p["result"] for p in journal if p["kind"]=="plan"),
                 held_at_end=[]))
        return f,states,guards,journal,cfg

    def test_recovery_tracks_both_windows_even_on_early_release_without_grading(self):
        data=self.record(recovery=True,release="reorient",damage=5)
        rows,stats=exploration_review.review(*data)
        self.assertEqual(rows[0]["exclusion"],"cut_short")
        self.assertEqual(stats["trials"],0)
        g=stats["wall_guide"]
        self.assertEqual(g["by_source"],{"recovery":1})
        for h in ["350","800"]:
            obs=rows[0]["wall_windows"][h]["observation"]
            self.assertEqual((obs["window_ms"],obs["along_move"]),(int(h),1.))
            self.assertEqual(g["recovery_windows"][h]["injured"],1)
            self.assertEqual(g["windows"][h]["moved_with_view"],1)
            self.assertEqual(g["windows"][h]["short"],1)

    def test_recovery_does_not_mix_refills_or_forged_evidence(self):
        f,s,g,j,cfg=self.record(recovery=True)
        s[100]["wolf_hp"]=110
        rows,stats=exploration_review.review(f,s,g,j,cfg)
        self.assertEqual(stats["wall_guide"]["windows"]["350"]["measured"],1)
        self.assertEqual(stats["wall_guide"]["windows"]["800"]["measured"],0)
        self.assertEqual(rows[0]["wall_windows"]["800"]["exclusion"],"refill")
        p=next(p for p in j if p.get("state")=="escape")
        p["wall"]["compressed"]=1
        with self.assertRaisesRegex(ValueError,"停滞"):
            exploration_review.review(f,s,g,j,cfg)

    def test_report_measures_actual_displacement_visibility_and_injury_independently(self):
        for d,vis,dmg in [(1.,True,0),(0.,True,5),(-.8,True,0),(1.,False,0)]:
            with self.subTest(d=d,visible=vis,damage=dmg):
                rows,stats=exploration_review.review(*self.record(displacement=d,visible=vis,damage=dmg))
                guide=stats["wall_guide"]
                self.assertEqual(guide["observed"],1)
                self.assertEqual(guide["moved"],int(d>=.25))
                self.assertEqual(guide["stable_view"],int(vis))
                self.assertEqual(guide["moved_with_view"],int(d>=.25 and vis))
                self.assertEqual(guide["injured"],int(dmg>0))
                self.assertEqual(rows[0]["observation"]["along_move"],d)
                self.assertIsNone(rows[0]["observation"]["clearance_change"])

    def test_refill_duplicate_view_and_cut_short_do_not_count_as_success(self):
        for reason,options in [("refill",dict(refill=True)),("insufficient_view",dict(duplicate=True)),
                               ("cut_short",dict(release="defend"))]:
            rows,stats=exploration_review.review(*self.record(**options))
            self.assertEqual(stats["wall_guide"]["observed"],0)
            self.assertEqual(stats["wall_guide"]["excluded"],{reason:1})

    def test_reject_current_run_as_history_and_changed_plan_or_danger(self):
        for key in ["sources","snapshot","blade_busy","sweep","score","lock"]:
            f,states,g,j,cfg=self.record()
            p=next(q for q in j if q.get("state")=="escape")
            if key=="sources":
                cfg["exploration"]["wall_plan"]["sources"]=["test"]
            elif key=="snapshot":
                j[0]["wall_plan"]["bounds"][0]-=.1
            else:
                p[key]=None if key=="lock" else True
            with self.subTest(key=key),self.assertRaises(ValueError):
                exploration_review.review(f,states,g,j,cfg)
