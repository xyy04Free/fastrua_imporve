"""Audit every planned episode. Compare modes only on their common valid (task, seed) set."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import fmean


CSV_FIELDS = (
    "mode", "task", "seed", "status", "paired", "vs_first", "issue", "end",
    "valid", "success", "seconds", "completion_tokens", "turns", "tool_calls",
    "alarms", "interventions", "latencies_s", "injected",
)


def _load_json(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _count(value):
    return type(value) is int and value >= 0


def _duration(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _plan(run_dir):
    plan = _load_json(run_dir / "plan.json")
    for key in ("modes", "tasks", "seeds"):
        items = plan.get(key)
        if not isinstance(items, list) or not items:
            raise ValueError(f"plan.json: expected a nonempty list of {key}")
        for value in items:
            if key == "seeds":
                good = _count(value)
            else:
                good = isinstance(value, str) and re.fullmatch(r"[\w-][\w.-]*", value, re.ASCII)
            if not good:
                raise ValueError(f"plan.json: invalid {key} entry {value!r}")
        if len(set(items)) != len(items):
            raise ValueError(f"plan.json: duplicate {key} would double-count episodes")
    return plan


def _episode(run_dir, mode, task, seed):
    path = run_dir / mode / task / str(seed) / "summary.json"
    row = dict(mode=mode, task=task, seed=seed, status="invalid", paired=False, vs_first="")
    try:
        data = _load_json(path)
        if (data.get("mode"), data.get("task"), data.get("seed")) != (mode, task, seed) or not _count(data.get("seed")):
            raise ValueError("identity differs from plan")
        if not isinstance(data.get("end"), str) or not data["end"]:
            raise ValueError("missing end reason")
        row["end"] = data["end"]
        if data.get("valid") is False:
            row.update(valid=False, issue="invalid run; see episode log")
            return row
        if data.get("valid") is not True or type(data.get("success")) is not bool:
            raise ValueError("expected boolean valid and success")
        for field in ("completion_tokens", "turns", "tool_calls", "alarms", "interventions"):
            if not _count(data.get(field)):
                raise ValueError(f"invalid {field}")
        if not _duration(data.get("seconds")):
            raise ValueError("invalid seconds")
        elapsed = data.get("latencies_s")
        if not isinstance(elapsed, list) or len(elapsed) != data["turns"] or not all(map(_duration, elapsed)):
            raise ValueError("expected one finite nonnegative latencies_s entry per turn")
        row["injected"] = data.get("injected", False)
        if type(row["injected"]) is not bool:
            raise ValueError("invalid fault flag")
        row.update({k: data[k] for k in CSV_FIELDS if k not in row and k != "issue"})
        row["status"] = "success" if data["success"] else "failed"
    except FileNotFoundError:
        row.update(status="missing", issue="missing summary.json")
    except (OSError, ValueError, OverflowError) as exc:
        row["issue"] = str(exc)
    return row


def _stats(mode, all_rows):
    rows = [r for r in all_rows if r["mode"] == mode]
    paired = [r for r in rows if r["paired"]]
    alerted = [r for r in paired if r["alarms"] > 0]
    injected = [r for r in paired if r["injected"]]
    latencies = sorted(s for r in paired for s in r["latencies_s"])

    def mean(field):
        return fmean(r[field] for r in paired) if paired else None

    def rate(subset):
        return 100 * fmean(r["success"] for r in subset) if subset else None

    return {
        "mode": mode, "planned": len(rows),
        **{status: sum(r["status"] == status for r in rows)
           for status in ("missing", "invalid", "failed", "success")},
        "paired": len(paired), "sr_pct": rate(paired), "alarmed": len(alerted),
        "alarm_sr_pct": rate(alerted), "tokens": mean("completion_tokens"),
        "injected": len(injected), "injected_sr_pct": rate(injected),
        "seconds": mean("seconds"), "calls": mean("tool_calls"), "interv": mean("interventions"),
        "p95_s": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        **{result: sum(r["vs_first"] == result for r in paired) for result in ("win", "loss", "tie")},
    }


def build_report(run_dir):
    """Return (per-mode statistics, per-episode rows). None denotes an undefined metric."""
    run_dir = Path(run_dir)
    plan = _plan(run_dir)
    rows = []
    for task in plan["tasks"]:
        for seed in plan["seeds"]:
            group = [_episode(run_dir, mode, task, seed) for mode in plan["modes"]]
            if all(r.get("valid") for r in group):
                base = group[0]["success"]
                for row in group:
                    row["paired"] = True
                    row["vs_first"] = "tie" if row["success"] == base else ("win" if row["success"] else "loss")
            rows.extend(group)
    return [_stats(mode, rows) for mode in plan["modes"]], rows


def _table(stats, fields):
    def show(value):
        if value is None:
            return "n/a"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = [fields] + [[show(row[k]) for k in fields] for row in stats]
    widths = [max(map(len, col)) for col in zip(*lines)]
    for line in lines:
        print("  ".join(cell.rjust(w) for cell, w in zip(line, widths)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--csv", type=Path, help="Write one audit row for every planned episode.")
    args = parser.parse_args(argv)
    try:
        stats, rows = build_report(args.run_dir)
        if args.csv:
            if args.csv.suffix.lower() != ".csv":
                parser.error("please choose a .csv file to avoid overwriting run records")
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("All planned episodes (failed and success include unpaired valid episodes)")
    _table(stats, ["mode", "planned", "missing", "invalid", "failed", "success"])
    print(f"\nCommon valid pairs only. Win/loss/tie by success vs {stats[0]['mode']}.")
    _table(stats, ["mode", "paired", "sr_pct", "alarmed", "alarm_sr_pct",
                   "injected", "injected_sr_pct", "win", "loss", "tie"])
    print("\nEpisode means and nearest-rank p95 across all decision turns in those pairs")
    _table(stats, ["mode", "tokens", "seconds", "calls", "interv", "p95_s"])
    print("alarm_sr_pct is success among episodes with alarms, not a causal recovery effect.")


if __name__ == "__main__":
    main()
