"""Sequential LIBERO runner. Run from the project root, e.g. python -m recovery.run smoke runs/smoke."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
from urllib.request import build_opener, ProxyHandler

from . import UPSTREAM_SHA
from .policy import MODES

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".vendor" / "Fast-RUA"
SEEDS = {"train": range(10), "val": range(10, 20), "test": range(20, 30)}
TASK = re.compile(r"libero_(spatial|goal|object|10)(_(swap|object|lan|task))?_t[0-9]")
MISSING = {"libero_10_object_t4", "libero_spatial_task_t3", "libero_spatial_task_t7", "libero_10_task_t2"}


def make_plan(config):
    keys = {"seeds", "tasks", "modes", "fault", "normal_tokens", "recovery_tokens", "max_turns", "budget_s"}
    if set(config) - keys or not {"seeds", "tasks", "modes"} <= set(config):
        raise ValueError("specify tasks, seeds, modes and only documented configuration keys")
    for key in ("seeds", "tasks", "modes"):
        values = config[key]
        kind = int if key == "seeds" else str
        if (not isinstance(values, list) or not values or any(type(v) is not kind for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"invalid or duplicated {key}")
    if any(not TASK.fullmatch(t) or t in MISSING for t in config["tasks"]):
        raise ValueError("unknown LIBERO task or absent initial states")
    if not set(config["seeds"]) <= set(range(30)) or not set(config["modes"]) <= set(MODES):
        raise ValueError("expected seeds 0..29 and supported modes")
    plan = dict(normal_tokens=768, recovery_tokens=1536, max_turns=40, budget_s=1800, fault="none")
    plan.update(config)
    for key in ("normal_tokens", "recovery_tokens", "max_turns", "budget_s"):
        if type(plan[key]) is not int or plan[key] < 1:
            raise ValueError(f"invalid {key}")
    if not plan["normal_tokens"] <= plan["recovery_tokens"] <= 2048 or plan["fault"] not in ("none", "miss_once"):
        raise ValueError("expected normal_tokens <= recovery_tokens <= 2048 and fault none or miss_once")
    plan["models"] = {m: "fast-rua-4b-recovery" if m == "adaptive_sft" else "fast-rua-4b"
                      for m in plan["modes"]}
    return dict(plan, upstream=UPSTREAM_SHA)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare(output, plan):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != plan:
            raise ValueError("existing run has a different plan; choose a new output directory")
    elif any(output.iterdir()):
        raise ValueError("refusing to mix an experiment with another directory")
    else:
        write_json(manifest, plan)


def preflight(expected):
    if sys.platform != "linux" or sys.version_info < (3, 11):
        raise RuntimeError("simulation requires the Linux client environment in docs/GPU.md")
    if not (UPSTREAM / ".git").is_dir():
        raise RuntimeError("run bash scripts/setup_gpu.sh first")
    rev = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if rev != UPSTREAM_SHA:
        raise RuntimeError(f"expected upstream {UPSTREAM_SHA}, got {rev}")
    harness = UPSTREAM / "harness"
    paths = {
        "sim": str(harness / ".venvs/bench-libero/bin/python"),
        "env": str(harness / ".bench-data/libero-pro/env.sh"),
        "api": "http://127.0.0.1:48710/v1", "sam": "http://127.0.0.1:18300",
    }
    for key in ("sim", "env"):
        if not Path(paths[key]).is_file():
            raise FileNotFoundError(paths[key])
    opener = build_opener(ProxyHandler({}))
    with opener.open(paths["api"] + "/health", timeout=5) as response:
        gateway = json.load(response)
    if not gateway.get("ready") or gateway.get("model") != expected:
        raise RuntimeError(f"start the gateway serving {expected} before this stage")
    with opener.open(paths["sam"] + "/health", timeout=10) as response:
        if not json.load(response).get("ok"):
            raise RuntimeError("SAM3 unavailable")
    # Never forward a personal credential to a local experiment.
    os.environ["OPENAI_API_KEY"] = "local-eval"
    sys.path.insert(0, str(harness / "src"))
    return paths


def execute(output, plan, modes, simulate, paths, retry_invalid=False):
    invalid = 0
    for task in plan["tasks"]:
        for seed in plan["seeds"]:
            for mode in modes:
                folder = output / mode / task / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                summary = folder / "summary.json"
                if summary.exists():
                    previous = json.loads(summary.read_text(encoding="utf-8"))
                    if previous["valid"] or not retry_invalid:
                        invalid += int(not previous["valid"])
                        continue
                    i = 1
                    while (folder / f"invalid_{i}.json").exists():
                        i += 1
                    write_json(folder / f"invalid_{i}.json", previous)
                row = dict(task=task, seed=seed, mode=mode, model=plan["models"][mode])
                try:
                    row.update(simulate(plan, mode, task, seed, folder, paths))
                except Exception:
                    row.update(valid=False, success=False, end="error", errors=[traceback.format_exc()])
                write_json(summary, row)
                print(f"{mode} {task} {seed} valid={row['valid']} success={row['success']} end={row['end']}",
                      flush=True)
                if not row["valid"]:
                    invalid += 1
                    print(f"See {summary} for diagnostic details.", file=sys.stderr)
    return 2 if invalid else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", help="configs/<name>.json or a path")
    p.add_argument("output", type=Path)
    p.add_argument("--stage", choices=["base", "merged"], default="base")
    p.add_argument("--plan-only", action="store_true", help="prepare a manifest without running any episodes")
    p.add_argument("--retry-invalid", action="store_true", help="archive and retry infrastructure errors only")
    args = p.parse_args(argv)
    config = Path(args.config) if args.config.endswith(".json") else ROOT / "configs" / (args.config + ".json")
    try:
        plan = make_plan(json.loads(config.read_text(encoding="utf-8-sig")))
        modes = [m for m in plan["modes"] if (m == "adaptive_sft") == (args.stage == "merged")]
        if not modes:
            p.error("no modes in this stage")
        prepare(args.output, plan)
        n = len(plan["seeds"]) * len(plan["tasks"]) * len(modes)
        print(f"{args.stage} stage: {n} planned episodes in {args.output}")
        if args.plan_only:
            return 0
        paths = preflight(plan["models"][modes[0]])
        from .bridge import simulate
        return execute(args.output, plan, modes, simulate, paths, args.retry_invalid)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
