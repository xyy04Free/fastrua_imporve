"""Contract test: real upstream Episode, Gateway serialization, transcript and result writer.

The HTTP, kernel and simulator boundaries are replaced. This never measures model success.
"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from recovery.export import export
from recovery.run import execute, make_plan, prepare
from recovery.train import read_rows


@unittest.skipUnless(importlib.util.find_spec("rua_harness"), "set PYTHONPATH to Fast-RUA/harness/src")
class HarnessContract(unittest.TestCase):
    def test_closed_loop_record_export(self):
        import numpy as np
        from rua_harness.benches.libero.session import LiberoSession
        from rua_harness.kernel.host import CallFailed, CellResult, Kernel
        from rua_harness.runtime.llm import Gateway
        from recovery.bridge import simulate

        requests = []

        def open_session(session, settings, rec, attach):
            session.perception = True
            session.rec = rec
            session.facts = {"instruction": "put the bowl on the plate"}
            session.first = {"agentview": np.zeros((32, 32, 3), dtype=np.uint8)}
            session.status = {"step": 0, "horizon": 220, "over": False, "success": False}

            def measure(name, args, kwargs):
                session.status.update(step=3, over=True, success=True)
                return "bowl"

            session.host = SimpleNamespace(scene=None, start_tcp=np.eye(4), proprio={"width": 0.08},
                                           finger_stroke_m=0.08, dispatch=measure, pictures=lambda: {})

        def respond(gateway, payload, timeout):
            request = json.loads(payload)
            requests.append(request)
            code = "robot.measure('bowl')" if len(requests) == 1 else "print(robot.measure('black bowl'))"
            call = {"type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}
            msg = {"content": "", "tool_calls": [call]}
            return 200, {"choices": [{"message": msg, "finish_reason": "tool_calls"}],
                         "usage": {"completion_tokens": 9}}, None

        def run_cell(kernel, code):
            try:
                output = kernel.dispatch("measure", ("bowl",), {})
                return CellResult(output, None)
            except CallFailed as exc:
                return CellResult("", exc.kind)

        paths = dict(api="http://127.0.0.1:48710/v1", sam="http://127.0.0.1:18300", sim="mock", env=None)
        task = "libero_spatial_t0"
        plan = make_plan(dict(seeds=[0], tasks=[task], modes=["adaptive"], fault="miss_once"))
        with tempfile.TemporaryDirectory() as folder, patch.object(LiberoSession, "open", open_session), \
                patch.object(Gateway, "_post", respond), patch.object(Kernel, "start", lambda k: None), \
                patch.object(Kernel, "run", run_cell), patch.dict(os.environ, OPENAI_API_KEY="mock"):
            root = Path(folder)
            run = root / "run"
            prepare(run, plan)
            rc = execute(run, plan, ["adaptive"], simulate, paths)
            summary = json.loads((run / "adaptive" / task / "0/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(rc, 0, summary)
            self.assertTrue(summary["injected"])
            self.assertEqual(summary["completion_tokens"], 18)
            self.assertEqual([r["max_tokens"] for r in requests], [768, 1536])
            self.assertIn("refine", requests[-1]["messages"][-1]["content"])
            self.assertEqual(summary["decisions"][1]["alarms"], ["not_found"])
            self.assertEqual(export(run, root / "data")["train"], 1)
            row, = read_rows(root / "data/train.jsonl", training=True)
            self.assertEqual(row["messages"][-2], requests[-1]["messages"][-1])
            self.assertEqual(row["messages"][1]["content"][-1]["type"], "image")
            self.assertNotIn("success", json.dumps(row["messages"][-1]))
            self.assertIsInstance(row["messages"][2]["tool_calls"][0]["function"]["arguments"], dict)
            if os.environ.get("FAST_RUA_PROCESSOR"):
                from transformers import AutoProcessor
                from recovery.train import encode_row
                processor = AutoProcessor.from_pretrained(os.environ["FAST_RUA_PROCESSOR"], local_files_only=True)
                batch, (start, stop) = encode_row(row, root / "data", processor)
                text = processor.decode(batch["input_ids"][0, start:stop])
                self.assertIn("robot.measure('black bowl')", text)
                self.assertTrue(text.endswith("</tool_call><|im_end|>"))
                self.assertLessEqual(batch["input_ids"].shape[-1], 12288)
                self.assertGreater(batch["pixel_values"].shape[0], 0)
