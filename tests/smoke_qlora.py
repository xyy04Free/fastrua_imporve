"""Optional CUDA integration check with random tiny weights. No task metrics are produced."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processor", type=Path, help="local Fast-RUA-4B-SFT processor and config")
    args = parser.parse_args()
    from PIL import Image
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from recovery import train

    processor = AutoProcessor.from_pretrained(args.processor, local_files_only=True)
    config = Qwen3_5Config.from_pretrained(args.processor, local_files_only=True)
    text = config.text_config
    text.hidden_size = 64
    text.intermediate_size = 128
    text.num_hidden_layers = 2
    text.layer_types = ["linear_attention", "full_attention"]
    text.num_attention_heads, text.num_key_value_heads = 2, 1
    text.linear_num_key_heads = text.linear_num_value_heads = 2
    text.linear_key_head_dim = text.linear_value_head_dim = 32
    vision = config.vision_config
    vision.hidden_size, vision.intermediate_size, vision.out_hidden_size = 64, 128, 64
    vision.depth, vision.num_heads = 1, 2
    vision.num_position_embeddings = 256
    with TemporaryDirectory() as folder:
        root = Path(folder)
        model = root / "base"
        torch.manual_seed(42)
        Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(model)
        processor.save_pretrained(model)
        Image.new("RGB", (256, 256), "gray").save(root / "frame.jpg")
        fn = {"name": "python", "description": "Run one cell", "parameters": {
            "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}
        parts = [{"type": "text", "text": "Recheck grip"}, {"type": "image", "image": "frame.jpg"}]
        call = {"name": "python", "arguments": {"code": "robot.look('wrist')"}}
        row = {"id": "synthetic", "meta": {"split": "train"},
               "tools": [{"type": "function", "function": fn}],
               "messages": [{"role": "user", "content": parts}, {"role": "assistant", "content": "",
                             "tool_calls": [{"type": "function", "function": call}]}]}
        data = root / "tiny.jsonl"
        data.write_text(json.dumps(row) + "\n", encoding="utf-8")
        adapter = root / "adapter"
        train.main(["fit", "--model", str(model), "--data", str(data), "--output", str(adapter),
                    "--accum", "1", "--max-steps", "1"])
        weights = load_file(str(adapter / "adapter_model.safetensors"))
        if not any("lora_B" in key and value.abs().max().item() > 0 for key, value in weights.items()):
            raise RuntimeError("no LoRA update")
        train.main(["merge", "--model", str(model), "--adapter", str(adapter), "--output", str(root / "merged")])
        Qwen3_5ForConditionalGeneration.from_pretrained(root / "merged", local_files_only=True)
        print("Tiny random model: LoRA update, merge and reload passed.")


if __name__ == "__main__":
    main()
