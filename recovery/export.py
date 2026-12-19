"""Export recovery turns from successful episodes with source and filtering metadata."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from . import UPSTREAM_SHA
from .run import SEEDS, make_plan, write_json


def local(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or Path(name).is_absolute():
        raise ValueError(f"path outside episode: {name}")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def convert(record, turn, dest):
    data = read(local(record, turn["sample"]))
    messages = data["messages"]
    last = messages[-1]
    if last["role"] != "assistant" or not last.get("tool_calls"):
        raise ValueError("missing action target")
    for msg in messages:
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            if not isinstance(fn["arguments"], dict):
                raise ValueError("invalid historical tool call")
            if msg is last:
                code = fn["arguments"].get("code")
                if fn["name"] != "python" or not isinstance(code, str) or not code.strip():
                    raise ValueError("target must be a Python tool call")
        if isinstance(msg.get("content"), list):
            for i, part in enumerate(msg["content"]):
                if part["type"] == "text":
                    continue
                if part["type"] != "picture":
                    raise ValueError("expected a local harness picture")
                image = local(record, part["file"]).read_bytes()
                name = "images/" + hashlib.sha256(image).hexdigest() + ".jpg"
                if not (dest / name).exists():
                    (dest / name).write_bytes(image)
                msg["content"][i] = {"type": "image", "image": name}
    return data


def export(run, dest):
    plan = read(run / "plan.json")
    if plan["upstream"] != UPSTREAM_SHA:
        raise ValueError("incompatible harness version")
    # Revalidate identities before resolving any input paths from a manifest.
    clean = {k: v for k, v in plan.items() if k not in ("upstream", "models")}
    if make_plan(clean) != plan or "adaptive" not in plan["modes"]:
        raise ValueError("expected an adaptive collection plan")
    if any(s in SEEDS["test"] for s in plan["seeds"]):
        raise ValueError("test episodes cannot enter a training export")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "images").mkdir()
    counts = Counter(train=0, val=0)
    rejected = []
    with (dest / "train.jsonl").open("x", encoding="utf-8") as train, \
            (dest / "val.jsonl").open("x", encoding="utf-8") as val:
        for task in plan["tasks"]:
            for seed in plan["seeds"]:
                split = "train" if seed in SEEDS["train"] else "val"
                folder = run / "adaptive" / task / str(seed)
                if not (folder / "summary.json").is_file():
                    counts["missing"] += 1
                    continue
                episode = read(folder / "summary.json")
                if (episode["task"], episode["seed"], episode["mode"]) != (task, seed, "adaptive"):
                    raise ValueError(f"episode identity mismatch in {folder}")
                if episode["valid"] is not True or episode["success"] is not True:
                    counts["failed_or_invalid"] += 1
                    continue
                record = local(folder, episode["record"])
                for turn in episode["decisions"]:
                    if not turn["alarms"] or not turn["hint"]:
                        continue
                    if turn["after"] or turn["actions"] < 1 or not turn.get("sample"):
                        counts["unconfirmed"] += 1
                        continue
                    uid = f"{task}-s{seed}-{plan['fault']}-r{turn['turn']}"
                    try:
                        row = convert(record, turn, dest)
                    except (KeyError, ValueError, OSError, IndexError, TypeError) as exc:
                        rejected.append({"id": uid, "error": str(exc)})
                        continue
                    row["id"] = uid
                    row["meta"] = dict(task=task, seed=seed, split=split, turn=turn["turn"],
                                       alarms=turn["alarms"], fault=plan["fault"], injected=episode["injected"],
                                       upstream=UPSTREAM_SHA, record=episode["record"], model=episode["model"])
                    counts[split] += 1
                    print(json.dumps(row, ensure_ascii=False), file=train if split == "train" else val)
    write_json(dest / "audit.json", dict(plan=plan, counts=dict(counts), rejected=rejected))
    return {**counts, "rejected": len(rejected)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args(argv)
    try:
        result = export(args.run, args.dest)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))
    if not result["train"]:
        parser.error("no usable training turns; inspect audit.json and the original episodes")


if __name__ == "__main__":
    main()
