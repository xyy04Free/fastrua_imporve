"""Single-GPU recovery SFT. Imports of the ML stack are lazy for CPU-only validation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random


def image_paths(row, root):
    for msg in row["messages"]:
        if isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if part["type"] == "text":
                    continue
                if part["type"] != "image":
                    raise ValueError("expected text or local image")
                name = Path(part["image"])
                path = (root / name).resolve()
                if name.is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
                    raise ValueError(f"missing or unsafe image path: {name}")
                yield path


def read_rows(path, training=False):
    rows, seen = [], set()
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not row["id"] or row["id"] in seen:
                    raise ValueError("empty or duplicate id")
                seen.add(row["id"])
                if training and row["meta"].get("split") != "train":
                    raise ValueError("fit requires meta.split=train")
                if training and "seed" in row["meta"] and row["meta"]["seed"] not in range(10):
                    raise ValueError("non-training seed in training dataset")
                if not any(tool["function"]["name"] == "python" for tool in row["tools"]):
                    raise ValueError("missing python tool")
                messages = row["messages"]
                last = messages[-1]
                if len(messages) < 2 or last["role"] != "assistant" or not last.get("tool_calls"):
                    raise ValueError("final assistant tool call required")
                for msg in messages:
                    for call in msg.get("tool_calls") or []:
                        fn = call["function"]
                        args = fn["arguments"]
                        if not isinstance(args, dict):
                            raise ValueError("tool arguments must be objects")
                        if msg is last and (fn["name"] != "python" or
                                            not isinstance(args.get("code"), str) or not args["code"].strip()):
                            raise ValueError("expected a nonempty python recovery action")
                # Keep previous evidence but never use free text or hidden reasoning as the target.
                messages[-1] = {"role": "assistant", "content": "", "tool_calls": last["tool_calls"]}
                list(image_paths(row, path.parent))
                rows.append(row)
            except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not rows:
        raise ValueError(f"empty dataset: {path}")
    return rows


def target_span(tokenizer, prompt, full, ids):
    """Return [start, stop) in *image-expanded* input_ids, including the stop token."""
    marker = "</think>\n\n"
    if not prompt.endswith("<think>\n\n" + marker) or not full.startswith(prompt):
        raise ValueError("non-thinking template does not match deployment prefix")
    answer = full[len(prompt):].rstrip()
    if (not answer.startswith("<tool_call>") or not answer.endswith("</tool_call><|im_end|>")
            or answer.count("<|im_end|>") != 1):
        raise ValueError("unexpected tool-call template")

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    target = encode(answer)
    suffix = encode(full[len(prompt) + len(answer):])
    stop = len(ids) - len(suffix)
    start = stop - len(target)
    tail = encode(marker)
    if start < len(tail) or ids[start - len(tail):] != tail + target + suffix:
        raise ValueError("token boundary mismatch in final action")
    return start, stop


def encode_row(row, root, processor):
    from PIL import Image

    kwargs = dict(tools=row["tools"], tokenize=False, enable_thinking=False)
    prompt = processor.apply_chat_template(row["messages"][:-1], add_generation_prompt=True, **kwargs)
    full = processor.apply_chat_template(row["messages"], add_generation_prompt=False, **kwargs)
    images = []
    for path in image_paths(row, root):
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    batch = processor(text=[full], images=images or None, return_tensors="pt",
                      return_mm_token_type_ids=True, truncation=False)
    if images and not {"pixel_values", "image_grid_thw", "mm_token_type_ids"} <= set(batch):
        raise ValueError("processor missing multimodal inputs")
    ids = batch["input_ids"][0].tolist()
    return batch, target_span(processor.tokenizer, prompt, full, ids)


def scan(args, processor):
    rows = read_rows(args.data, training=args.command == "fit")
    if processor is None:
        print(json.dumps({"rows": len(rows), "check": "structure and image paths only"}))
        return rows
    kept, skipped = [], []
    longest = 0
    for row in rows:
        batch, _ = encode_row(row, args.data.parent, processor)
        size = batch["input_ids"].shape[1]
        longest = max(longest, size)
        if size > args.max_length:
            skipped.append(row["id"])
        else:
            kept.append(row)
    print(json.dumps({"rows": len(rows), "kept": len(kept), "longest": longest,
                      "over_limit": len(skipped), "skipped_ids": skipped}), flush=True)
    if not kept:
        raise ValueError("no complete examples under --max-length")
    return kept


def make_model(args):
    import torch
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["model.visual", "lm_head"],
    )
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, device_map={"": 0}, quantization_config=quant,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    targets = r"model\.language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|linear_attn\.(in_proj_qkv|out_proj))"
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=targets))
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".language_model." not in name or "lora_" not in name for name in trainable):
        raise RuntimeError("expected only language LoRA trainable")
    model.print_trainable_parameters()
    model.train()
    base.model.visual.eval()
    return model


def backward(model, batch, span):
    import torch

    start, stop = span
    batch = {k: v.to("cuda:0") for k, v in batch.items()}
    # Predict each supervised token from the preceding position. Avoid [sequence, vocab] logits.
    positions = torch.arange(start - 1, stop - 1, device="cuda:0")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**batch, use_cache=False, logits_to_keep=positions).logits
        loss = torch.nn.functional.cross_entropy(
            logits[0], batch["input_ids"][0, start:stop], reduction="sum"
        )
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss")
    loss.backward()
    return loss.item(), stop - start


def fit(args, rows, processor):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("a BF16-capable CUDA GPU is needed for fit")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model = make_model(args)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    step = 0
    args.output.mkdir(parents=True)
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for epoch in range(args.epochs):
            rng.shuffle(rows)
            for i in range(0, len(rows), args.accum):
                opt.zero_grad(set_to_none=True)
                total, tokens = 0.0, 0
                for row in rows[i:i + args.accum]:
                    batch, span = encode_row(row, args.data.parent, processor)
                    loss, count = backward(model, batch, span)
                    total += loss
                    tokens += count
                for p in params:
                    if p.grad is not None:
                        p.grad.div_(tokens)
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                step += 1
                event = json.dumps(dict(step=step, epoch=epoch + 1, tokens=tokens, loss=total / tokens,
                                        peak_allocated_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3)))
                print(event, flush=True)
                print(event, file=stream, flush=True)
                if step == args.max_steps:
                    break
            if step == args.max_steps:
                break
    model.save_pretrained(args.output, safe_serialization=True)
    (args.output / "fit.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")


def merge(args, processor):
    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration

    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, device_map={"": "cpu"}, dtype=torch.bfloat16
    )
    tuned = PeftModel.from_pretrained(base, str(args.adapter), local_files_only=True)
    merged = tuned.merge_and_unload(safe_merge=True)
    args.output.mkdir(parents=True)
    merged.save_pretrained(args.output, max_shard_size="4GB")
    processor.save_pretrained(args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("check", "fit", "merge"):
        p = sub.add_parser(command)
        p.add_argument("--model", type=Path, required=command != "check")
        if command != "merge":
            p.add_argument("--data", type=Path, required=True)
            p.add_argument("--max-length", type=int, default=12288)
        if command != "check":
            p.add_argument("--output", type=Path, required=True)
        if command == "fit":
            p.add_argument("--lr", type=float, default=1e-4)
            p.add_argument("--accum", type=int, default=4)
            p.add_argument("--epochs", type=int, default=1)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--max-steps", type=int)
        if command == "merge":
            p.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args(argv)
    for key in ("lr", "accum", "epochs", "max_length", "max_steps"):
        value = getattr(args, key, None)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if hasattr(args, "output") and args.output.exists():
        parser.error("select a new output directory")
    processor = None
    if args.model:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    if args.command == "merge":
        merge(args, processor)
    else:
        rows = scan(args, processor)
        if args.command == "fit":
            fit(args, rows, processor)


if __name__ == "__main__":
    main()
