"""Read-only HUD tests. No game process, desktop capture or real input."""
import ctypes as ct
from ctypes import wintypes as w
from hashlib import sha256
import json
from pathlib import Path
import os
from queue import Empty,Full
import time
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

import numpy as np

from .control_fixtures import OfflineControlCase
from .action_group_features import CHANNELS
from .battle_hud import MS,Panel,Presenter,packet,snapshot,action_name
from .hud_bridge import Channel,CLASSES,PROCESSED,READY,FAILED,STALE
from .hud_window import Popup,render,placement
from .motion_policy import MotionCue
from .test_motion_policy import forest


def fixture(t=1000,**updates):
    ns=t*MS
    stamp=dict(frame=t//10,episode=2,segment=3,target_id=1110800,run_id="hud-test",
               source_ns=ns,capture_start_ns=ns-2,track_start_ns=0,duplicate_image=False)
    guard=dict(frame=stamp["frame"],source_ns=ns,seq=5,binding="right-mouse",kind="decision",
               armed=True,authorization=7,request="wait",held_after=False,result="wait",
               student_score=.02,student_cutoff=.38,student_suggest=False)
    plan=dict(frame=stamp["frame"],source_ns=ns,guard_seq=5,action=None,context=None,choice=None,
              result="idle",warn=0.,state="cooldown")
    world=dict(sample_ns=ns-5,velocity=None,height=0.,distance=2.,horizontal=2.,closing=None,
               relative_xyz=[2.,0.,0.],enemy_hp=500)
    row=dict(frame=stamp["frame"],source_ns=ns,visual=dict(lock=(480,240),blade=None),
             world=world,combined_threat=.1,stable=False)
    control=SimpleNamespace(observation=row,decision=guard,last_plan=plan)
    for k,v in updates.items():
        getattr(control,k).update(v)
    return stamp,control


def event(t=1000,**changes):
    p=snapshot(*fixture(t))
    p.update(changes)
    return p


def grouped(cue,t):
    stamp,c = fixture(t)
    c.explorer = SimpleNamespace(motion_cue=cue)
    c.decision["position_sample_ns"] = c.observation["world"]["sample_ns"]
    observation = np.arange(CHANNELS,dtype=np.float32)/CHANNELS
    cue.push(stamp,c.decision,c.observation,image=None,recent=[],sample=observation)
    return stamp,c


class DecisionTests(unittest.TestCase):
    def test_shared_controller_and_special_task_have_unambiguous_labels(self):
        stamp,c = fixture(1000,decision=dict(guard_abstention="no_lock_or_geometry"))
        c.reflection = dict(boss="genichiro", mode="shared", combat=True)
        panel = Presenter().show(snapshot(stamp,c))
        self.assertIn("共享防御 · 形态 1",panel.recent)
        self.assertIn("暂停防御",panel.recent)
        c.decision.update(binding="simulate",guard_abstention="special_objective")
        c.reflection.update(boss="monkeys",combat=False)
        stamp["target_id"] = 2000801
        panel = Presenter().show(snapshot(stamp,c))
        self.assertEqual(panel.wolf,"仅观察")
        self.assertEqual(panel.key,"")
        self.assertIn("不发送按键",panel.heading)

    def test_estimated_wall_is_not_a_key_receipt_and_does_not_hide_defense(self):
        for source,label in [("history","过往轨迹"),("trail","本轮来路"),("roof","天守阁边界"),
                             ("recovery","持续停滞"),("local","局部地形")]:
            stamp,c=fixture(1000,last_plan=dict(state="view_angle",wall=dict(basis=source,dx=1.)))
            data=snapshot(stamp,c)
            self.assertNotIn("wall",data)
            panel=Presenter().show(data)
            self.assertEqual((panel.wolf,panel.key),("疑似受困",label))
            self.assertNotIn("已发",panel.recent)
            self.assertEqual(Presenter().show(dict(data,held=True)).wolf,"保持防御")
            panel=Presenter().show(dict(data,action="escape",move="WD",result="sent"))
            self.assertEqual((panel.wolf,panel.key),("垫步离墙","WD + 空格"))

    def test_large_red_unknown_displays_obscured(self):
        panel=Presenter().show(event(warn=-2.,state="warning"))
        self.assertEqual(panel.enemy,"红光遮挡")

    def test_weak_red_match_does_not_hide_a_counter_or_an_attack(self):
        panel=Presenter().show(event(warn=.63,counter="after_deflect",phase="ready",
                                     context="after_deflect",action="attack",result="sent"))
        self.assertEqual(panel.enemy,"疑似被狼弹开")
        self.assertEqual(panel.wolf,action_name("attack","after_deflect",None)[0])

    def setUp(self):
        self.presenter=Presenter()

    def test_choice_group_overrides_an_inferred_or_carried_label(self):
        model = Mock()
        model.observe.return_value = {"stable":"002"}
        presenter = Presenter(model, labels={"002":"A018"})
        presenter.show(snapshot(*grouped(MotionCue(forest()),1000)))
        self.assertEqual(presenter.last_id, "A018")
        item = snapshot(*fixture(1020,last_plan={"strategy":{"cue":{"label":"A007"}}}))
        presenter.show(item)
        self.assertEqual(presenter.last_id, "A007")
        presenter.show(snapshot(*fixture(1040,last_plan={"strategy":{"cue":None}})))
        self.assertIsNone(presenter.label)

    def test_suggest_is_not_a_guard_receipt(self):
        d=self.presenter.show(event(score=.71))
        self.assertEqual(d.wolf,"防御候选")
        self.assertNotIn("已发",d.recent)
        g=self.presenter.show(event(1020,request="press",guard_result="sent",suggest=True,held=True))
        self.assertEqual((g.wolf,g.key),("防御","右键"))
        self.assertIn("最近已发",g.recent)
        g=self.presenter.show(event(1040,held=True))
        self.assertEqual(g.wolf,"保持防御")
        self.assertIn("防御",g.recent)
        g=self.presenter.show(event(1060,request="release",guard_result="sent"))
        self.assertEqual(g.wolf,"松开防御")
        trial = Presenter().show(event(guard_owner="specialist",score=.82))
        self.assertIn("专属防御",trial.recent)
        self.assertEqual(trial.key,"未发新按键")

    def test_short_passive_hints_do_not_hide_an_urgent_action(self):
        start = self.presenter.show(event())
        brief = self.presenter.show(event(1020,state="uncertain",threat=.75))
        self.assertEqual((brief.enemy,brief.wolf),(start.enemy,start.wolf))
        now = self.presenter.show(event(1040,action="attack",context="pressure",result="sent",sweep=True))
        self.assertEqual((now.enemy,now.wolf),("攻击逼近","追击"))
        next_frame = self.presenter.show(event(1060,armed=False,guard_result="blocked",blocked="paused_v"))
        self.assertEqual(next_frame.wolf,"暂停操作")
        self.assertNotIn("追击",next_frame.recent)

    def test_recent_expires_and_popup_distinguishes_release_from_a_new_press(self):
        g=self.presenter.show(event(action="thrust",context="after_mikiri",result="sent"))
        self.assertIn("长按左键",g.recent)
        for t in range(1020,2601,20):
            self.assertIn("突刺",self.presenter.show(event(t)).recent)
        last = self.presenter.show(event(2620)).recent
        self.assertNotIn("突刺",last)
        self.assertIn("1.6 秒",last)

    def test_wait_cooldown_and_missing_observations_have_distinct_labels(self):
        self.assertEqual(Presenter().show(event()).recent,"近期无按键记录")
        for request,label in [
                (dict(state="view_angle",visual=dict(lock=(480,120),blade=None)), "锁定点偏高"),
                (dict(state="view_angle",visual=dict(lock=(480,345),blade=None)), "锁定点偏低"),
                (dict(state="uncertain",visual=None), "未找到锁定点"),
                (dict(state="uncertain",world=None), "等待坐标更新"),
                (dict(state="unknown_motion"), "未看清武器"),
                (dict(state="unknown_motion",visual=dict(lock=(480,220),blade={"x":1}),threat=None), "等待武器轨迹"),
                (dict(state="view_angle",visual=dict(lock=(480,120),blade=None),advance_ms=60), "确认高位锁定"),
                (dict(state="view_angle",slope_ready=False),"核对地面高差"),
                (dict(state="threat",world={"closing":0,"height":1.1}),"地面高差过大"),
                (dict(choice="wait"), "主动等待")]:
            with self.subTest(label):
                self.assertEqual(Presenter().show(event(**request)).wolf,label)

    def test_cooldown_time_does_not_leak_onto_a_different_hint_or_hide_a_guard(self):
        packet=snapshot(*fixture(last_plan={"ready_ns":1310*MS}))
        panel=self.presenter.show(packet)
        self.assertEqual((panel.wolf,panel.key),("动作冷却","310 ms"))
        waiting=self.presenter.show(event(1020,choice="wait"))
        self.assertEqual(waiting.wolf,"主动等待")
        next_panel=self.presenter.show(event(1040,ready_ns=1310*MS))
        self.assertEqual((next_panel.wolf,next_panel.key),("主动等待",""))
        self.assertEqual(self.presenter.show(event(1060,held=True)).wolf,"保持防御")

    def test_only_stable_motion_is_shown_and_peril_overrides_the_id(self):
        model=Mock()
        model.observe.side_effect=[dict(stable=None),dict(stable="013"),dict(stable="013"),dict(stable=None)]
        p=Presenter(model)
        sample = np.zeros(CHANNELS,np.float32).tobytes()
        self.assertNotIn("013",p.show(event(motion_sample=sample)).enemy)
        self.assertIn("013",p.show(event(1020,motion_sample=sample)).enemy)
        danger=p.show(event(1040,warn=.9,peril="P004",motion_sample=sample))
        self.assertEqual((danger.enemy,danger.tag),("危招","P004"))
        clean=p.show(event(1060,segment=5,motion_sample=sample))
        self.assertNotIn("013",clean.enemy)
        self.assertFalse(clean.tag)
        self.assertEqual(model.reset.call_count,2)

    def test_hud_consumes_only_the_current_authorized_row_of_the_real_student(self):
        cue = MotionCue(forest())
        presenter = Presenter(forest(),labels={"042":"A042"})
        stamp,c = grouped(cue,1000)
        first = snapshot(stamp,c)
        np.testing.assert_array_equal(np.frombuffer(first["motion_sample"],np.float32),
                                      np.arange(CHANNELS,dtype=np.float32)/CHANNELS)
        presenter.show(first)
        self.assertIsNone(presenter.last_id)
        stamp,c = grouped(cue,1020)
        presenter.show(snapshot(stamp,c))
        self.assertEqual(presenter.last_id,"A042")
        self.assertIsNone(presenter.model_error)
        self.assertIsNone(cue.display_sample(dict(stamp,episode=42),7))
        self.assertIsNone(cue.display_sample(dict(stamp,frame=99),7))
        self.assertIsNone(cue.display_sample(dict(stamp,source_ns=0),7))
        self.assertIsNone(cue.display_sample(stamp,8))
        c.decision["result"]="blocked"
        self.assertNotIn("motion_sample",snapshot(stamp,c))
        presenter.show(event(1040))
        self.assertIsNone(presenter.label)
        presenter.show(snapshot(*grouped(cue,1060)))
        self.assertIsNone(presenter.last_id)

    def test_model_error_only_disables_the_independent_label(self):
        for sample in (bytes(40),np.full(CHANNELS,np.nan,np.float32).tobytes()):
            presenter = Presenter(forest())
            p = event(motion_sample=sample,guard_owner="specialist",request="press",
                      guard_result="sent",held=True)
            view = presenter.show(p)
            self.assertEqual((view.wolf,view.key),("防御","右键"))
            self.assertIn("专属防御",view.recent)
            self.assertIn("第 100 帧",presenter.model_error)
            self.assertIsNone(presenter.model)
            presenter.show(event(1020,choice_id="A008"))
            self.assertEqual(presenter.last_id,"A008")

    def test_warning_then_decision_do_not_invent_a_response(self):
        f,c=fixture()
        c.explorer=SimpleNamespace(pending=(1400*MS,{"peril_start":"peril_far"},1000*MS))
        a=self.presenter.show(snapshot(f,c))
        self.assertEqual((a.enemy,a.wolf,a.key),("危招","判断危招","约 400 ms"))
        self.assertNotIn("已发",a.recent)
        b=self.presenter.show(event(1020,peril="P002",context="peril_far",action="step",result="sent"))
        self.assertEqual((b.enemy,b.tag,b.wolf,b.key),("危招","P002","垫步","空格"))
        self.assertNotIn("成功",b.recent)
        c=self.presenter.show(event(1040,context="peril_close",action="jump",result="proposal"))
        self.assertEqual((c.wolf,c.key),("仅建议向前跳跃","不发送"))
        self.assertNotIn("向前跳跃",c.recent)
        sim=self.presenter.show(event(1060,context="peril_close",action="jump",
                                      result="simulated",binding="simulate"))
        self.assertEqual((sim.mode,sim.key),("模拟","W + Shift"))
        self.assertNotIn("已发",sim.recent)
        idle=self.presenter.show(event(1080,binding="simulate",guard_result="blocked",
                                       blocked="stale_frame",result="blocked"))
        self.assertEqual(idle.mode,"模拟")
        self.assertNotIn("按 V",idle.recent)
        self.assertFalse(idle.key)

    def test_pause_and_identity_changes_clear_recent_input(self):
        for reset in (dict(authorization=8),dict(segment=4),dict(episode=3),
                      dict(armed=False,guard_result="blocked",blocked="paused_v"),
                      dict(result="failed"),dict(guard_result="blocked",blocked="cursor_outside")):
            a=self.presenter.show(event(result="sent",action="attack",context="near"))
            self.assertIn("左键",a.recent)
            b=self.presenter.show(event(1020,**reset))
            self.assertNotIn("已发",b.recent)
            if b.mode!="自动操作":
                self.assertFalse(b.key)
        self.presenter.show(event(result="sent",action="attack",context="near"))
        self.assertNotIn("已发",self.presenter.show(event(1600)).recent)

    def test_two_flash_directions_and_priority(self):
        a=self.presenter.show(event(pressure="enemy_deflect",state="yield_to_enemy"))
        self.assertIn("弹开狼",a.enemy)
        self.assertEqual(a.wolf,"暂停追击")
        b=self.presenter.show(event(1020,pressure="yield",request="press",held=True,guard_result="sent"))
        self.assertEqual(b.wolf,"防御")
        c=self.presenter.show(event(1040,counter="after_deflect",phase="ready",context="after_deflect",
                                    action="attack",result="sent"))
        self.assertEqual((c.enemy,c.wolf,c.key),("疑似被狼弹开","反斩","左键"))
        self.assertEqual(self.presenter.show(event(1060,warn=.94)).enemy,"危招")
        d=self.presenter.show(event(1080,state="attack_recovery",pressure="recover",ready_ns=1510*MS))
        self.assertEqual(d.wolf,"等待追击机会")
        self.assertNotIn("已发   追击",d.recent)
        e=self.presenter.show(event(1100,action="attack",context="pressure",result="sent"))
        self.assertEqual(e.wolf,"追击")

    def test_guard_only_and_basic_keys(self):
        f,c=fixture()
        c.last_plan=None
        c.decision.update(binding="k",request="press",result="sent",held_after=True)
        d=self.presenter.show(snapshot(f,c))
        self.assertEqual((d.wolf,d.key),("防御","K"))
        self.assertEqual(action_name("thrust"),("尝试突刺","长按左键"))
        self.assertEqual(action_name("circle",move="A"),("向左绕行","A"))
        self.assertEqual(action_name("escape",move="WD"),("垫步离墙","WD + 空格"))
        self.assertEqual(action_name("relock"),("尝试重新锁定","U"))

    def test_no_future_samples_no_outcomes_no_stale_observation(self):
        f,c=fixture(last_plan=dict(result="idle",reward=1.,peril={"match":"P004","clip":"do-not-copy"}))
        p=snapshot(f,c)
        self.assertNotIn("reward",p)
        self.assertNotIn("enemy_hp",p["world"])
        self.assertNotIn("do-not-copy",str(p))
        c.observation["world"]["sample_ns"]=f["capture_start_ns"]+1
        self.assertIsNone(snapshot(f,c)["world"])
        c.observation["frame"]-=1
        self.assertIsNone(snapshot(f,c)["visual"])
        c.last_plan["guard_seq"]+=1
        with self.assertRaises(ValueError):
            snapshot(f,c)
        c.decision["frame"]+=1
        with self.assertRaises(ValueError):
            packet(f,c.decision,None,None)

    def test_reader_does_not_block_on_a_full_channel_or_bad_record(self):
        ch=Channel.__new__(Channel)
        ch.status=[0]*7
        ch.queue=Mock()
        ch.queue.put_nowait.side_effect=Full()
        ch.times=[]
        ch.invalid=ch.dropped=0
        ch.publish(*fixture())
        ch.publish(*fixture(last_plan=dict(guard_seq=1)))
        self.assertEqual((ch.dropped,ch.invalid,len(ch.times)),(1,1,2))
        ch.queue.put_nowait.assert_called_once()

class ActivationTests(OfflineControlCase):
    def test_failure_after_ready_keeps_the_frame_and_traceback(self):
        from . import hud_bridge as bridge
        status = [0]*9
        failure = ct.create_string_buffer(4096)
        queue = Mock()
        queue.get.return_value = event(1000)
        queue.get_nowait.side_effect = Empty
        with patch.object(bridge.signal,"signal"),patch.object(bridge.mp,"parent_process"), \
                patch.object(bridge,"perf_counter_ns",return_value=1000*MS), \
                patch("enemy_vision.hud_window.Popup"),patch("enemy_vision.hud_window.render"), \
                patch.object(bridge.Presenter,"show",side_effect=ValueError("测试故障")),patch("builtins.print"):
            bridge.worker(0,"right",queue,status,error=failure)
        self.assertTrue(status[READY] and status[FAILED])
        log = failure.value.decode("utf8")
        self.assertIn(f"第 {queue.get.return_value['frame']} 帧",log)
        self.assertIn("测试故障",log)
        self.assertIn("Traceback",log)

    def test_hud_follows_environment_unless_explicit(self):
        from . import teacher_live
        with patch.object(teacher_live,"_route") as route,patch("builtins.print"):
            for extra,setting,expected in (([],"left","left"),([],"right","right"),
                                           ([],"off","off"),(["--hud","right"],"off","right")):
                with patch.dict(os.environ,SEKIRO_HUD=setting):
                    teacher_live.main(["--simulate",*extra])
                self.assertEqual(route.call_args.args[0].hud,expected)
                self.assertFalse(route.call_args.args[0].live)

    def test_channel_is_closed_on_early_stop_even_if_display_is_unavailable(self):
        from .teacher_stream import record
        from .test_teacher_live import Simulated
        from .test_teacher_live import simulation
        sim,camera=Simulated(),Mock()
        camera.start.side_effect=KeyboardInterrupt()
        for fails in (False,True):
            with TemporaryDirectory() as folder,patch("builtins.print"),patch("enemy_vision.hud_bridge.Channel")as ch:
                if fails:
                    ch.side_effect=OSError("no display")
                else:
                    ch.return_value.close.return_value={"failed":False}
                stats=record(sim,sim,Path(folder)/"run",seconds=1,hud="right",
                             **simulation(),
                             source_factory=lambda *_:camera)
                if not fails:
                    ch.return_value.close.assert_called_once()
                self.assertEqual(stats["battle_hud"]["failed"],fails)
                self.assertFalse(stats["guard_test"]["held_at_end"])


@unittest.skipUnless(os.name=="nt","Win32-only display")
class DisplayTests(unittest.TestCase):
    def test_worker_uses_live_group_features_and_preserves_diagnostics(self):
        from . import motion_student
        path=Path(self.enterContext(TemporaryDirectory()))/"student.npz"
        meta=dict(catalog="actions/groups/test",version=motion_student.VERSION,runs=["other"],
                  feature_version=motion_student.FEATURE_VERSION,delays_ms=motion_student.DELAYS_MS,
                  channels=CHANNELS)
        np.savez(path,meta=json.dumps(meta),**vars(forest()))
        spec=(path,sha256(path.read_bytes()).hexdigest(),{"042":"A042","073":"A073"})
        ch=Channel(0,"right",group_model=spec,opponent="永真")
        cue=MotionCue(forest())
        try:
            until=time.monotonic()+12
            while not ch.status[READY] and not ch.status[FAILED] and time.monotonic()<until:
                time.sleep(.02)
            self.assertTrue(ch.status[READY])
            self.assertEqual(ch.status[CLASSES],2)
            for i in range(30):
                ch.publish(*grouped(cue,time.perf_counter_ns()//MS))
                if ch.status[PROCESSED]>=2:
                    break
                time.sleep(.02)
            self.assertGreaterEqual(ch.status[PROCESSED],2)
            self.assertEqual(ch.status[CLASSES],2)
            ch.queue.put_nowait(event(time.perf_counter_ns()//MS,motion_sample=bytes(40)))
            until=time.monotonic()+2
            while ch.status[CLASSES] and time.monotonic()<until:
                time.sleep(.01)
        finally:
            stats=ch.close()
        self.assertIn("特征长度",stats["recognition_error"])
        self.assertFalse(stats["failed"] or stats["invalid"],stats)
        self.assertEqual(stats["exitcode"],0)

    def test_panel_is_inside_client_on_both_sides(self):
        for width,height in ((960,540),(1280,720),(1920,1080),(3840,2160)):
            box = (-width,22,width,height)
            for side in ("left","right"):
                x,y,n=placement(box,side)
                self.assertTrue(-width<x and x+n<0)
                self.assertTrue(22<y and y+round(166*n/360)<22+height)
                if side=="left":
                    self.assertGreater(y,22+height*.14)

    def test_hidden_window_has_no_activation_or_mouse_input(self):
        screen=Popup()
        try:
            handle=screen.handle
            self.assertFalse(screen.visible(handle))
            style=ct.windll.user32.GetWindowLongW
            style.argtypes=(w.HWND,ct.c_int)
            self.assertEqual(style(handle,-20)&Popup.STYLE,Popup.STYLE)
            for width in (274,360,480):
                pic=render(Panel(8,"模拟","疑似弹开狼的刀","动作 023","向前跳跃","W + Shift","仅模拟",True),width)
                self.assertEqual(pic.getpixel((0,0))[3],0)
                screen.paint(pic,10,10)
                self.assertTrue(screen.pump())
                self.assertFalse(screen.visible(handle))
            self.assertIsNone(screen.client(0))
        finally:
            screen.close()
        self.assertFalse(screen.alive(handle))

    def test_worker_can_receive_and_close_without_game_or_visible_window(self):
        ch=Channel(0,"right")
        try:
            until=time.monotonic()+12
            while not ch.status[READY] and not ch.status[FAILED] and time.monotonic()<until:
                time.sleep(.02)
            self.assertTrue(ch.status[READY])
            ch.publish(*fixture())
            for i in range(30):
                ch.publish(*fixture(time.perf_counter_ns()//MS))
                if ch.status[PROCESSED] and ch.status[STALE]:
                    break
                time.sleep(.015)
        finally:
            stats=ch.close()
        self.assertTrue(stats["processed"] and stats["stale"],stats)
        self.assertFalse(stats["painted"] or stats["invalid"] or stats["failed"],stats)
        self.assertEqual(stats["exitcode"],0)


if __name__=="__main__":
    unittest.main()
