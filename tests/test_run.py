import json
from pathlib import Path
import tempfile
import unittest

from recovery.export import export, local
from recovery.run import ROOT, execute, make_plan, prepare, write_json


TASK = "libero_goal_t0"


class RunnerTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.run = self.root / "run"
        self.config = dict(tasks=[TASK], modes=["adaptive"], seeds=[0, 10])
        self.plan = make_plan(self.config)
        prepare(self.run, self.plan)

    def test_configs_and_constraints(self):
        for path in (ROOT / "configs").glob("*.json"):
            make_plan(json.loads(path.read_text(encoding="utf-8")))
        for change in (dict(seeds=[0, 0]), dict(seeds=[True]), dict(modes=["unknown"]),
                       dict(tasks=["../libero_goal_t0"]), dict(recovery_tokens=2),
                       dict(tasks=["libero_10_task_t2"]), dict(fault="random"), dict(extra=True)):
            with self.assertRaises(ValueError):
                make_plan({**self.config, **change})
        with self.assertRaises(ValueError):
            prepare(self.run, make_plan({**self.config, "fault": "miss_once"}))

    def test_resume_preserves_legitimate_failure(self):
        seen = []

        def simulate(plan, mode, task, seed, folder, paths):
            seen.append(seed)
            if seed == 10 and seen.count(seed) == 1:
                raise RuntimeError("unavailable simulator")
            return dict(valid=True, success=False, end="turn_limit")

        self.assertEqual(execute(self.run, self.plan, ["adaptive"], simulate, {}), 2)
        self.assertEqual(execute(self.run, self.plan, ["adaptive"], simulate, {}), 2)
        self.assertEqual(execute(self.run, self.plan, ["adaptive"], simulate, {}, True), 0)
        self.assertEqual(seen, [0, 10, 10])
        self.assertTrue((self.run / "adaptive" / TASK / "10/invalid_1.json").exists())

    def test_exclude_held_out(self):
        plan = make_plan({**self.config, "seeds": [20]})
        write_json(self.run / "plan.json", plan)
        with self.assertRaises(ValueError):
            export(self.run, self.root / "dataset")
        with self.assertRaises(ValueError):
            local(self.root, "../outside.jpg")

    def test_split_and_reject_new_errors(self):
        for seed in (0, 10):
            folder = self.run / "adaptive" / TASK / str(seed)
            log = folder / "episode"
            log.mkdir(parents=True)
            call = {"type": "function", "function": {"name": "python", "arguments": '{"code":"robot.look()"}'}}
            messages = [{"role": "user", "content": "look"}, {"role": "assistant", "tool_calls": [call]}]
            write_json(log / "request.json", dict(messages=messages, tools=[]))
            row = dict(turn=2, sample="request.json", hint="retry", alarms=["blocked"], actions=1, after=[])
            summary = dict(seed=seed, task=TASK, mode="adaptive", valid=True, success=True,
                           injected=False, model="fast-rua-4b", record="episode",
                           decisions=[row, dict(row, turn=3, after=["unreachable"]), dict(row, turn=4, actions=0)])
            write_json(folder / "summary.json", summary)
        dest = self.root / "data"
        result = export(self.run, dest)
        self.assertEqual((result["train"], result["val"], result["unconfirmed"]), (1, 1, 4))
        for split, seed in (("train", 0), ("val", 10)):
            row = json.loads((dest / (split + ".jsonl")).read_text(encoding="utf-8"))
            self.assertEqual((row["meta"]["split"], row["meta"]["seed"]), (split, seed))
            self.assertIsInstance(row["messages"][-1]["tool_calls"][0]["function"]["arguments"], dict)
        with self.assertRaises(FileExistsError):
            export(self.run, dest)
