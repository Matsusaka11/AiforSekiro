"""Safety, time-order and end-to-end checks without a game process or native input."""
import unittest


from .combat_review import feedback
from .guard_control import MS
from .test_recording import shot, state


def observed():
    frames = [shot(i,t) for i,t in enumerate([40,220,240,420,448])]
    states = [dict(state(i,t,2.), wolf_hp=100 if t<292 else 70)
              for i,t in enumerate(range(4, 650, 4))]
    actions = []
    for i,f in enumerate(frames):
        down = i%2==0
        active = i < 4
        actions.append(dict(seq=i+1, frame=i, segment=1, kind="decision", source_ns=f["source_ns"],
                            position_sample_ns=f["source_ns"], decision_ns=f["source_ns"]+2*MS,
                            student_score=.8 if down else .0, student_cutoff=.5, armed=active,
                            student_suggest=down, request="press" if down else "release",
                            result="sent" if active else "blocked", reason=None if active else "paused_v",
                            send_end_ns=f["source_ns"] + 3*MS if active else None))
    return frames, states, actions


class FeedbackTests(unittest.TestCase):
    def test_no_double_credit_or_reward_for_damage(self):
        frames,states,actions = observed()
        rows,events,stats = feedback(frames,states,actions,replay=False,toggle=True)
        self.assertEqual([r["status"] for r in rows], ["sent","sent","blocked"])
        self.assertTrue(rows[0]["cut_by_next_press"])
        self.assertEqual(rows[0]["observations"], [])
        self.assertEqual(rows[1]["observations"][0]["kind"],"hp_drop")
        self.assertEqual(rows[1]["hold_ms"],180)
        self.assertEqual(events[0]["trial_seq"],3)
        self.assertEqual(stats["sent_presses"],2)
        self.assertEqual(stats["blocked_suggestions"],1)
        self.assertTrue(all(r["defense_result"]=="unknown" and r["training_target"] is None for r in rows))

    def test_next_track_cannot_give_feedback_and_no_future_coordinates(self):
        frames,states,actions = observed()
        states = [dict(s,segment=2) if 270*MS<s["sample_ns"]<405*MS else s for s in states]
        rows,events,stats = feedback(frames,states,actions,replay=False)
        self.assertIsNone(events[0]["trial_seq"])
        self.assertEqual(rows[1]["observations"],[])
        self.assertEqual(stats["unmatched_events"],1)
        actions[0]["position_sample_ns"] += 4*MS
        with self.assertRaisesRegex(ValueError, "坐标"):
            feedback(frames,states,actions,replay=False)

    def test_bad_pairs_live_unarmed_and_live_in_replay_rejected(self):
        f,s,a = observed()
        with self.assertRaises(ValueError):
            feedback(f,s,a,replay=True)
        with self.assertRaises(ValueError):
            feedback(f,s,a[:3],replay=False)
        a[0]["armed"] = False
        with self.assertRaisesRegex(ValueError, "授权"):
            feedback(f,s,a,replay=False,toggle=True)

    def test_historical_clock_not_used_as_live_latency(self):
        f,s,a = observed()
        for row in a[:4]:
            row.update(result="simulated", send_end_ns=row["send_end_ns"]+9999*MS)
        trials,_,stats = feedback(f,s,a,replay=True)
        self.assertEqual(stats["sent_presses"],0)
        self.assertEqual(stats["simulated_presses"],2)
        self.assertIsNone(stats["source_to_decision_ms"])
        self.assertIsNone(trials[1]["press_sent_ns"])
        self.assertIsNone(trials[1]["hold_ms"])
        self.assertEqual(trials[1]["observations"][0]["kind"],"hp_drop")
