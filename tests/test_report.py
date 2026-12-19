import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from recovery.report import build_report, main


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.task = "libero_spatial_t0"
        self.plan = dict(modes=["baseline", "fixed", "adaptive"], tasks=[self.task], seeds=[0, 1, 2, 3])
        self.save_plan()

    def save_plan(self):
        (self.run / "plan.json").write_text(json.dumps(self.plan), encoding="utf-8")

    def record(self, mode, seed, **changes):
        path = self.run / mode / self.task / str(seed) / "summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        row = dict(
            mode=mode, task=self.task, seed=seed, valid=True, success=False, end="turn_limit",
            seconds=1.0, completion_tokens=50, turns=1, tool_calls=2, latencies_s=[0.1],
            alarms=0, interventions=0,
        )
        row.update(changes)
        path.write_text(json.dumps(row), encoding="utf-8")
        return path

    def test_pair_intersection_across_three_modes(self):
        for mode in self.plan["modes"]:
            self.record(mode, 0, success=mode == "adaptive", alarms=1)
            self.record(mode, 1, success=mode != "adaptive", latencies_s=[0.4], completion_tokens=80)
            self.record(mode, 2, valid=mode != "fixed", completion_tokens=9000)
        self.record("adaptive", 3, success=True)
        stats, rows = build_report(self.run)
        base, fixed, adaptive = stats
        self.assertEqual(len(rows), 12)
        self.assertEqual([s["paired"] for s in stats], [2, 2, 2])
        self.assertEqual(base["failed"], 2)
        self.assertEqual(fixed["invalid"], 1)
        self.assertEqual(fixed["missing"], 1)
        self.assertEqual(adaptive["success"], 2)
        self.assertEqual(adaptive["sr_pct"], 50)
        self.assertEqual(adaptive["alarm_sr_pct"], 100)
        self.assertEqual(adaptive["tokens"], 65)
        self.assertEqual((adaptive["win"], adaptive["loss"], fixed["tie"]), (1, 1, 2))
        self.assertFalse(rows[-1]["paired"])

    def test_percentile_pools_turns_and_uses_nearest_rank(self):
        self.plan.update(modes=["adaptive"], seeds=[0, 1])
        self.save_plan()
        self.record("adaptive", 0, turns=19, latencies_s=list(range(1, 20)))
        self.record("adaptive", 1, latencies_s=[99])
        stats, _ = build_report(self.run)
        self.assertEqual(stats[0]["p95_s"], 19)
        self.assertIsNone(stats[0]["alarm_sr_pct"])

    def test_only_episodes_that_called_measure_count_as_injected(self):
        self.plan.update(modes=["adaptive"], seeds=[0, 1])
        self.save_plan()
        self.record("adaptive", 0, injected=True, success=False)
        self.record("adaptive", 1, injected=False, success=True)
        stats, _ = build_report(self.run)
        self.assertEqual(stats[0]["injected"], 1)
        self.assertEqual(stats[0]["injected_sr_pct"], 0)
        self.assertEqual(stats[0]["sr_pct"], 50)

    def test_malformed_records_are_invalid_not_failures(self):
        self.record("baseline", 0, task="wrong")
        self.record("baseline", 1, latencies_s=[float("nan")])
        self.record("baseline", 2, success="false")
        self.record("baseline", 3).write_text("{", encoding="utf-8")
        self.record("adaptive", 0, turns=0)
        self.record("adaptive", 1, tool_calls=-1)
        self.record("adaptive", 2, completion_tokens=True)
        stats, rows = build_report(self.run)
        self.assertEqual([s["invalid"] for s in stats], [4, 0, 3])
        self.assertTrue(all(r["issue"] for r in rows))
        self.assertTrue(all(s["sr_pct"] is None and s["failed"] == 0 for s in stats))

    def test_plan_validation(self):
        for key, bad in [("seeds", [0, 0]), ("seeds", [False]), ("modes", []), ("tasks", ["../outside"])]:
            previous = self.plan[key]
            self.plan[key] = bad
            self.save_plan()
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                build_report(self.run)
            self.plan[key] = previous

    def test_cli_preserves_missing_and_invalid_rows(self):
        self.record("fixed", 0, valid=False, end="gateway_error")
        out = self.run / "stats" / "audit.csv"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            main([str(self.run), "--csv", str(out)])
        self.assertIn("n/a", stdout.getvalue())
        with out.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0]["status"], "missing")
        self.assertEqual(rows[1]["status"], "invalid")
        self.assertEqual(rows[1]["end"], "gateway_error")
        self.assertEqual(rows[1]["success"], "")


if __name__ == "__main__":
    unittest.main()
