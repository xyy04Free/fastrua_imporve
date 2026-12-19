from types import SimpleNamespace
import unittest

from recovery.policy import Controller, prompted


class RecoveryPolicyTests(unittest.TestCase):
    def test_modes_and_budget(self):
        original = [{"role": "tool", "content": "xyz"}]
        for mode in ("baseline", "fixed", "adaptive", "adaptive_sft"):
            controller = Controller(mode, 24, 80)
            first = controller.decide()
            self.assertEqual(first.limit, 80 if mode == "fixed" else 24)
            controller.observe("gripper", SimpleNamespace(goal=0, holding=False))
            decision = controller.decide()
            self.assertEqual(decision.alarms, ("empty_grip",))
            self.assertEqual(decision.limit, 24 if mode == "baseline" else 80)
            sent = prompted(original, decision)
            self.assertEqual(len(original), 1)
            self.assertEqual(len(sent), 1 if mode == "baseline" else 2)
            self.assertEqual(controller.decide(), first)

    def test_no_false_grip_alarms(self):
        policy = Controller("adaptive")
        for g, holding in ((1, False), (0.6, False), (0, None), (0, True)):
            policy.observe("gripper", SimpleNamespace(goal=g, holding=holding))
            self.assertFalse(policy.decide().alarms)
        policy.observe("gripper", SimpleNamespace(goal=0, holding=False))
        policy.observe("gripper", SimpleNamespace(goal=0, holding=True))
        self.assertFalse(policy.decide().alarms)

    def test_dry_run_and_motion(self):
        policy = Controller("adaptive")
        policy.observe("goto", SimpleNamespace(dry_run=True, blocked=True, reached=False))
        self.assertFalse(policy.decide().alarms)
        policy.observe("arc", SimpleNamespace(dry_run=False, blocked=True, reached=False))
        policy.error("RobotError", "what the hand held slipped out")
        self.assertEqual(policy.decide().alarms, ("blocked", "slip"))
        policy.error("NotExecuted", "target out of reach")
        self.assertEqual(policy.decide().alarms, ("unreachable",))

    def test_perception_recovers_in_same_cell(self):
        policy = Controller("adaptive")
        policy.observe("find", [])
        policy.observe("measure", object())
        self.assertFalse(policy.decide().alarms)
        policy.error("NotFound", "no current observation")
        self.assertEqual(policy.decide().alarms, ("not_found",))

    def test_repeat_requires_unchanged_step(self):
        p = Controller("adaptive")
        call = [{"function": {"name": "python", "arguments": "{}"}}]
        for step in [0, 1]:
            p.reply(call, "tool_calls", step)
            self.assertFalse(p.decide().alarms)
        p.reply(call, "tool_calls", 1)
        self.assertEqual(p.decide().alarms, ("repeat",))
        p.reply([], "length", 1)
        self.assertEqual(p.decide().alarms, ("truncated",))
        p.reply([], "stop", 1)
        self.assertEqual(p.decide().alarms, ("no_call",))
