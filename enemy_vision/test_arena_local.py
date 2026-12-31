"""Local escape regression checks. No system input, game session or persistent bank."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from . import arena, arena_local as local, arena_memory as memory, exploration_review
from .arena_escape import WallGuide, recovery_evidence
from .exploration import UNCERTAIN_RED, Warning
from .exploration_policy import KEYMAP
from .explore_input import buttons
from .guard_control import MS
from .test_arena_escape import BOSS, plan, policy, scene


def field(*,paths=None,stalls=(),routes=()):
    p = memory.with_recovery(plan())
    p["local"] = dict(version=local.VERSION,boss=BOSS,map_id=p["map_id"],sources=p["sources"][:],
                      paths=[[0,0,3]] if paths is None else paths,stalls=list(stalls),routes=list(routes))
    return p


def step(ctrl,ms,**kw):
    return ctrl.step(**scene(ms,**dict({"x":0.,"d":1.6},**kw)))


def play(p=None,*,duration=1600,auto=True,**kw):
    ctrl = policy(wall_plan=p or field(),auto_escape=auto)
    return [step(ctrl,ms,**kw) for ms in range(0,duration,20)]


def first(p,**kw):
    return next((q for q in play(p,**kw) if q["action"]=="escape"),None)


def sent(now=1300,move="A",action="escape",result="sent"):
    row = dict(frame=now//20,action=action,move=move,source_ns=now*MS,result=result)
    keys = [dict(frame=row["frame"],key=k,down=True,result=result,end_ns=(now+i+1)*MS)
            for i,k in enumerate(buttons(action,move))]
    return row,keys


class LocalPlanTests(TestCase):
    def test_snapshot_is_per_boss_and_registered_not_just_a_filename(self):
        p = field()
        item = p["local"]
        def source(data,mode="recorded",uid="earlier"):
            return uid,"",json.dumps(dict(mode=mode,binding="right-mouse",policy="weapon_live",
                               exploration=dict(live=True,footprint=dict(local=data))))
        self.assertEqual(local.opening(p,[source(item)]),item)
        for row in (source(item,mode="replay"),source(item,uid="absent"),
                    source(dict(item,boss="true_monk")),source(dict(item,sources=["other"]))):
            self.assertFalse(local.opening(p,[row])["paths"])

    def test_malformed_or_unbound_geometry_does_not_arm(self):
        p = field()
        for kw in (dict(version="bad"),dict(sources=[]),dict(sources=["foreign"]),dict(boss="owl"),
                   dict(map_id=-1),dict(paths=[[0,1,0]]),dict(paths=[[20,0,0]]),
                   dict(stalls=[[0,0,float("nan")]]),dict(routes=[[0,0,0,0,0,"helped"]]),
                   dict(routes=[[0,0,0,1,0,"unknown"]]),dict(paths=[None])):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                WallGuide(dict(p,local=dict(p["local"],**kw)))
        with self.assertRaises(ValueError):
            WallGuide(dict(plan(),local=p["local"]))
        self.assertNotIn("local",memory.with_recovery(plan()))

    def test_staying_in_place_never_supplies_a_through_path(self):
        rows=[dict(frame=k,result="idle",lock=[480,115],sample_ns=k*80*MS)for k in range(54)]
        trace=local.Trace(rows)
        for i,row in enumerate(rows):
            obs=dict(frame=i,segment=1,episode=1,target_id=arena.MONK)
            trace.observe(obs,{},row["sample_ns"],0.,0.,0.,1.4)
        self.assertFalse(trace.paths)
        self.assertEqual(len(trace.stalls),1)
        trace.interrupt()
        for i,row in enumerate(rows):
            obs=dict(frame=i,segment=1,episode=1,target_id=arena.MONK)
            trace.observe(obs,{},row["sample_ns"],i*.2,0.,0.,1.4)
        self.assertGreater(len(trace.paths),10)
        self.assertNotIn([0.,0.,0.],trace.paths.values())

    def test_interruption_and_track_changes_do_not_forge_a_path(self):
        for reset in ("episode","authorization","blocked","gap"):
            rows=[dict(frame=k,result="idle",lock=[480,115],sample_ns=k*80*MS)for k in range(8)]
            trace=local.Trace(rows)
            for i,p in enumerate(rows):
                f=dict(frame=i,segment=1,episode=1+int(i>=4 and reset=="episode"),target_id=arena.MONK)
                g=dict(authorization=int(i>=4 and reset=="authorization"))
                if reset=="blocked" and i==4:p["result"]="blocked"
                if reset=="gap" and i>=4:p["sample_ns"]+=200*MS
                trace.observe(f,g,p["sample_ns"],i*.22,0.,0.,1.)
            self.assertFalse(trace.paths,reset)


class LocalDecisionTests(TestCase):
    def test_interior_sidestep_even_if_global_clearance_drops(self):
        before=play(memory.with_recovery(plan()))
        self.assertFalse(any(p["action"]=="escape" for p in before))
        after=play()
        i=next(i for i,p in enumerate(after) if p["action"]=="escape")
        self.assertEqual(i*20,1300)
        h=after[i]["wall"]
        self.assertEqual((h["basis"],h["move"],h["error"]),("local","A",0.))
        self.assertLess(h["landing"],h["margin"])
        self.assertTrue(recovery_evidence(after[i],field()))

    def test_evidence_requires_an_actual_near_height_recorded_path(self):
        for p in [field(paths=[]),field(paths=[[0,0,1.]]),field(paths=[[0,0,4.8]]),
                  field(paths=[[0,0,3]],stalls=[[0,0,3]]),field(paths=[[3,0,0]])]:
            self.assertIsNone(first(p))
        self.assertIsNone(first(field(),y=.701))
        self.assertIsNone(first(field(),auto=False))
        self.assertIsNone(first(field(),d=2.06))
        self.assertIsNone(first(field(),lock=(480,160)))
        self.assertIsNone(first(field(),lock=None))
        p=field(paths=[[.1,0,0],[0,0,3]])
        self.assertIsNone(first(p))
        p["local"]["stalls"]=[[0,0,0]]
        self.assertTrue(first(p)["wall"]["known"])

    def test_guard_weapon_gaps_and_weak_red_all_cancel_stability(self):
        changes=[dict(guard=True),dict(busy=True),dict(blade_busy=True),dict(axis=False),
                 dict(sweep=True),dict(threat=.45),dict(warn=.45),dict(warn=.95),
                 dict(warn=UNCERTAIN_RED),dict(lock=(480,300)),
                 dict(score=.10),dict(sample_ns=1301*MS),dict(sample_ns=1280*MS),
                 dict(duplicate=True),dict(height=.9),dict(segment=2),dict(view=None)]
        for kw in changes:
            with self.subTest(kw=kw):
                c=policy(wall_plan=field())
                for ms in range(0,1300,20):
                    step(c,ms)
                self.assertNotEqual(step(c,1300,**kw)["action"],"escape")
                self.assertNotEqual(step(c,1320)["action"],"escape")

    def test_old_results_prefer_a_clear_landing_and_penalize_injury_or_failed_progress(self):
        paths=[[0,0,3],[0,0,-3]]
        self.assertEqual(first(field(paths=paths))["move"],"A")
        for tag in ("blocked","injured","blind"):
            p=field(paths=paths,routes=[[0,0,0,0,1,tag]])
            self.assertEqual(first(p)["move"],"D")
        p=field(paths=paths,routes=[[0,0,0,0,-1,"helped"]])
        self.assertEqual(first(p)["move"],"D")
        p=field(routes=[[0,0,0,0,1,"blocked"]]*2)
        self.assertIsNone(first(p))

    def test_unconfirmed_or_cancelled_chords_never_count_as_failed(self):
        v=scene(0,x=0,d=1.6)["view"]
        for event in ("simulated","partial","cancel","stale","moved","interrupted","guard"):
            ctrl=policy(wall_plan=field())
            g=ctrl.guide.local
            step(ctrl,1300)
            p,keys=sent(result="simulated" if event=="simulated" else "sent")
            if event=="partial":keys.pop()
            g.accept(p,keys,v)
            if event=="cancel":
                g.accept(dict(result="idle"),[dict(frame=p["frame"],down=False,reason="guard")],v)
            if event=="interrupted":ctrl.reset()
            if event=="guard":step(ctrl,1320,guard=True)
            g.observe((1800 if event=="stale" else 1660)*MS,
                      scene(0,x=0,z=1.5 if event=="moved" else 0,d=1.6)["view"])
            self.assertFalse(g.failed,event)

    def test_failed_walk_can_unlock_interior_escape_and_failed_dash_rotates_in_world(self):
        p=field(paths=[[0,0,0],[0,0,3],[0,0,-3]])
        c=policy(wall_plan=p)
        v=scene(0,x=0,d=3.)["view"]
        for ms in range(0,700,20):
            step(c,ms,d=3.)
        g=c.guide.local
        g.accept(*sent(700,"W","approach"),v)
        for ms in range(700,1420,20):
            q=step(c,ms,d=3.)
            if ms==1060:self.assertTrue(q["movement_check"]["stalled"])
            self.assertNotEqual(q["action"],"escape")
        q=step(c,1420,d=3.)
        self.assertNotEqual(q["action"],"escape")
        q=step(c,1460,d=3.)
        self.assertTrue(q["wall"]["blocked"])
        self.assertEqual(q["move"],"A")
        g.accept(*sent(1460),v)
        for ms in range(1480,1880,20):
            step(c,ms,d=3.)
        self.assertIsNone(g.preference(1880*MS,v,0,1))
        turned=arena.locate(arena.MONK,(0,0,0),(-3,0,0))
        self.assertIsNone(g.preference(1880*MS,turned,0,1))
        self.assertEqual(g.preference(1880*MS,turned,0,-1),0)
        self.assertEqual(g.preference(10000*MS,v,0,1),0)
        c.reset()
        self.assertFalse(g.failed)


class OutcomeTests(TestCase):
    def record(self, *, damage=False, extra=False):
        cfg_plan=field()
        c=policy(wall_plan=cfg_plan)
        fs,ss,gs,log=[],[],[],[]
        ident=dict(run_id="new",segment=1,episode=1,target_id=arena.MONK,track_start_ns=0)
        # Leave >60 samples after the 60 ms footprint stride.
        for i in range(190):
            tick=i*20
            now=tick*MS
            z=1.4 if tick>=1500 else 0.
            d=2.7 if tick>=1500 else 1.6
            p=step(c,tick,z=z,d=d)
            fs.append(dict(ident,frame=i,source_ns=now,capture_start_ns=now))
            ss.append(dict(ident,sample_ns=now,sample_start_ns=now,sample_end_ns=now,
                           coordinate_status="valid",wolf_xyz=[0.,0.,z],enemy_xyz=[d,0.,z],
                           wolf_hp=70 if damage and tick>=1500 else 100,enemy_hp=100))
            press=bool(extra and tick==1520)
            gs.append(dict(ident,seq=i,frame=i,kind="decision",result="sent" if press else "wait",
                           request="press" if press else "wait",send_start_ns=now+MS,
                           source_ns=now,decision_ns=now+MS,position_sample_ns=now,
                           held_after=press,armed=True,authorization=1))
            p.update(kind="plan",frame=i,segment=1,source_ns=now,start_ns=now+MS,
                     decision_ns=now+2*MS,guard_seq=i,authorization=1,result="sent" if p["action"] else "idle")
            if not i:
                p.update(keymap=KEYMAP,auto_escape=True,wall_plan=deepcopy(cfg_plan))
            log.append(p)
            if p["action"]:
                self.assertEqual(p["move"],"A")
                for key,down,at in [("A",True,3),("space",True,4),("space",False,69),("A",False,70)]:
                    log.append(dict(kind="key",frame=i,action="escape",key=key,down=down,
                                    start_ns=now+at*MS,end_ns=now+at*MS,result="sent",reason="duration"))
        cfg=dict(live_input=True,exploration=dict(keymap=KEYMAP,auto_escape=True,mode="peril",seed=100,
                 wall_plan=cfg_plan,counts=Counter(p["result"] for p in log if p["kind"]=="plan"),
                 held_at_end=[]))
        return fs,ss,gs,log,cfg

    def test_post_fight_authorized_displacement_reaches_next_opening(self):
        rows,stats=exploration_review.review(*self.record())
        guide=stats["wall_guide"]
        self.assertEqual(guide["by_source"],{"local":1})
        self.assertEqual(guide["local_windows"]["800"]["moved_with_view"],1)
        self.assertEqual(guide["route_feedback"],{"helped":1})
        record=stats["footprint"]["local"]
        self.assertEqual(record["routes"],[[0.,0.,0.,0.,1.,"helped"]])
        self.assertEqual(record["sources"],["new"])
        p=field()
        p["sources"]=["new"]
        source="new","",json.dumps(dict(mode="recorded",binding="right-mouse",policy="weapon_live",
                                     exploration=stats))
        self.assertEqual(local.opening(p,[source])["routes"],record["routes"])

    def test_damage_and_another_press_are_never_credited_as_success(self):
        for kw,expected in [(dict(damage=True),"injured"),(dict(extra=True),"unconfirmed")]:
            rows,stats=exploration_review.review(*self.record(**kw))
            self.assertEqual(stats["wall_guide"]["route_feedback"],{expected:1})
            self.assertNotIn("helped",str(stats["footprint"]["local"]["routes"]))

    def test_sideways_slip_is_not_a_blocked_route(self):
        args=self.record()
        for s in args[1]:
            if s["sample_ns"]>=1500*MS:
                s["wolf_xyz"]=[1.2,0.,0.]
        rows,stats=exploration_review.review(*args)
        self.assertEqual(rows[0]["wall_windows"]["350"]["observation"]["horizontal_move"],1.2)
        self.assertEqual(stats["wall_guide"]["route_feedback"],{"unconfirmed":1})

    def test_world_direction_verified_against_the_pre_press_pair(self):
        args=self.record()
        args[1][65]["enemy_xyz"]=[-1.6,0.,0.]
        with self.assertRaisesRegex(ValueError,"离墙方向"):
            exploration_review.review(*args)

    def test_tampered_hint_blocked_or_new_map_cannot_enter_review(self):
        for key,value in [("path",[0,0,4]),("height",1.1),("landing",12.),("error",1.3),("samples",2)]:
            args=self.record()
            row=next(q for q in args[3] if q.get("state")=="escape")
            row["wall"][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                exploration_review.review(*args)

    def test_cold_start_collects_but_does_not_read_the_current_session(self):
        cold=memory.with_recovery(memory.combine(BOSS,[]),local=True)
        self.assertTrue(cold["collect_local"])
        self.assertNotIn("local",cold)
        self.assertTrue(memory.valid_plan(cold))
        self.assertIsNone(first(cold))
        roof=memory.with_recovery(memory.combine("owl",[]),local=True)
        self.assertNotIn("collect_local",roof)


class WarningTests(TestCase):
    def setUp(self):
        rng=np.random.default_rng(19)
        test=rng.integers(0,255,(540,960,3),dtype=np.uint8)
        with patch.object(Path,"read_bytes",return_value=cv2.imencode(".jpg",test)[1].tobytes()):
            self.detector=Warning(Path("synthetic"),closeup=True)
            self.standard=Warning(Path("synthetic"))
        self.image=np.zeros_like(test)

    def test_negative_template_match_is_zero_in_both_views(self):
        self.image[190:222,450:492,2]=220
        with patch.object(cv2,"matchTemplate",return_value=np.array([[-.23]],dtype=np.float32)):
            self.assertEqual(self.standard(self.image,None),0)
            self.assertEqual(self.detector(self.image,None),0)

    def test_large_glow_with_bright_strokes_overrides_dense_center_dot(self):
        self.image[0:230,310:650]=(55,61,235)
        self.image[0:215,345:378]=(240,245,255)
        self.image[125:155,380:570]=(212,221,255)
        self.assertEqual(self.detector(self.image,(480,90)),1.)
        self.assertEqual(self.detector.source,"large_peril")
        c=policy(wall_plan=field())
        step(c,0,warn=1.)
        self.assertEqual(step(c,20,warn=1.)["context"],"peril_close")

    def test_repeated_red_dot_does_not_cancel_a_choice_or_block_the_next_round(self):
        lock=(480,210)
        self.image[190:230,460:500]=(5,5,250)
        for detector,wall in ((self.standard,None),(self.detector,field())):
            with self.subTest(closeup=detector.closeup):
                ctrl=policy(wall_plan=wall)
                baseline=policy(wall_plan=wall)
                seen=[]
                for ms in range(0,420,20):
                    tick=dict(lock=lock,segment=1 if ms<200 else 2)
                    score=detector(self.image,lock) if ms<200 else 0.
                    self.assertIsNone(detector.source)
                    self.assertTrue(0 <= score < .45)
                    plan=step(ctrl,ms,warn=score,**tick)
                    self.assertEqual(plan,dict(step(baseline,ms,**tick),warn=score))
                    seen.append(plan["action"])
                self.assertIn("attack",seen)

    def test_red_dot_does_not_discard_a_confirmed_peril_or_prevent_rising(self):
        lock=(480,210)
        self.image[190:230,460:500]=(5,5,250)
        for detector,wall in ((self.standard,None),(self.detector,field())):
            ctrl=policy(wall_plan=wall)
            red=detector(self.image,lock)
            plans=[step(ctrl,t,lock=lock,warn=1. if t<40 else red) for t in range(0,760,20)]
            self.assertEqual(plans[1]["context"],"peril_close")
            self.assertEqual([p["action"] for p in plans if p["action"]],[plans[1]["choice"]])
            self.assertEqual(step(ctrl,760,lock=lock,warn=red,
                                  rise=dict(phase="ready",attempts=0))["action"],"rise")

    def test_large_red_cover_only_pauses_while_obscured(self):
        lock=(216,187)
        self.image[140:235,170:258]=(5,5,250)
        self.assertEqual(self.detector(self.image,lock),UNCERTAIN_RED)
        self.assertEqual(self.detector.source,"obscured")
        c=policy(wall_plan=field())
        for ms in (0,20):
            self.assertEqual(step(c,ms,warn=UNCERTAIN_RED,lock=(480,200))["state"],"warning")
        self.assertEqual(step(c,40,lock=(480,200))["state"],"near")
        self.assertFalse(Warning._large_glyph(self.image))
        self.image[:300,:]=(60,163,255)
        self.assertFalse(Warning._large_glyph(self.image))

    def test_near_screen_edges_only_a_broad_red_cover_obscures_the_view(self):
        for u,v in ((25,26),(936,512),(480,22)):
            self.image.fill(0)
            self.image[v-20:v+20,u-20:u+20]=(5,5,250)
            self.assertFalse(Warning._obscured(self.image,u,v))
            self.image[max(0,v-40):v+40,max(0,u-40):u+40]=(5,5,250)
            self.assertTrue(Warning._obscured(self.image,u,v))

    def test_overlap_requires_the_same_position_for_color_and_strokes(self):
        self.image[140:235,170:258]=(5,5,250)
        lock=(216,187)
        def matches(_data,ref,_method):
            out=np.zeros((24,24),np.float32)
            out[3,4 if ref.dtype==np.uint8 else column]=.92
            return out
        with patch.object(cv2,"matchTemplate",side_effect=matches):
            column=15
            self.assertEqual(self.detector(self.image,lock),UNCERTAIN_RED)
            column=4
            self.assertEqual(self.detector(self.image,lock),1.)
            self.assertEqual(self.detector.source,"overlap_peril")
