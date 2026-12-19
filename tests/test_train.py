import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from recovery import train


class Tokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        return list(map(ord, text))


class RecoveryTrainingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "train.jsonl"
        self.row = {
            "id": "row-0",
            "tools": [{"function": {"name": "python"}}],
            "messages": [
                {"role": "user", "content": "pick the bowl"},
                {"role": "assistant", "content": "plan", "reasoning_content": "omit",
                 "tool_calls": [{"function": {"name": "python", "arguments": {"code": "robot.look()"}}}]},
            ],
            "meta": {"split": "train"},
        }

    def write(self):
        self.path.write_text(json.dumps(self.row) + "\n", encoding="utf-8")

    def test_check_cpu_and_exclude_reasoning(self):
        self.write()
        with patch("sys.stdout", new_callable=io.StringIO) as stream:
            train.main(["check", "--data", str(self.path)])
            self.assertEqual(json.loads(stream.getvalue())["rows"], 1)
        target = train.read_rows(self.path, True)[0]["messages"][-1]
        self.assertNotIn("reasoning_content", target)
        self.assertEqual(target["content"], "")
        self.assertTrue(target["tool_calls"])

    def test_fit_rejects_eval_and_check_accepts(self):
        self.row["meta"]["split"] = "test"
        self.write()
        self.assertTrue(train.read_rows(self.path))
        with self.assertRaisesRegex(ValueError, "split=train"):
            train.read_rows(self.path, True)

    def test_bad_action(self):
        self.row["messages"][-1]["tool_calls"][0]["function"]["arguments"] = '{"code": "x"}'
        self.write()
        with self.assertRaisesRegex(ValueError, "objects"):
            train.read_rows(self.path)

    def test_reject_mislabeled_test_seed(self):
        self.row["meta"]["seed"] = 20
        self.write()
        with self.assertRaisesRegex(ValueError, "non-training seed"):
            train.read_rows(self.path, True)

    def test_image_must_be_local_to_dataset(self):
        self.row["messages"][0]["content"] = [{"type": "image", "image": str(self.path)}]
        self.write()
        with self.assertRaisesRegex(ValueError, "image path"):
            train.read_rows(self.path)

    def test_expanded_image_and_stop_token(self):
        prompt = "img<think>\n\n</think>\n\n"
        answer = "<tool_call>corrective action</tool_call><|im_end|>"
        full = prompt + answer + "\n"
        ids = [888] * 17 + Tokenizer.encode(full)
        start, stop = train.target_span(Tokenizer, prompt, full, ids)
        self.assertEqual(ids[start:stop], Tokenizer.encode(answer))
        self.assertEqual(ids[stop:], [10])
        ids[start] = 777
        with self.assertRaisesRegex(ValueError, "boundary"):
            train.target_span(Tokenizer, prompt, full, ids)

    def test_no_truncation(self):
        self.write()
        args = SimpleNamespace(command="check", data=self.path, max_length=8192)
        batch = {"input_ids": SimpleNamespace(shape=(1, 8193))}
        with patch.object(train, "encode_row", return_value=(batch, (8000, 8192))), \
                patch("sys.stdout", new_callable=io.StringIO) as stream:
            with self.assertRaisesRegex(ValueError, "no complete"):
                train.scan(args, object())
            self.assertEqual(json.loads(stream.getvalue())["skipped_ids"], ["row-0"])
