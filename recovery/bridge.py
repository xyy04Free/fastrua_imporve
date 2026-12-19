"""Extension points for the pinned Fast-RUA harness. Only imported on the simulator host."""

import json
from dataclasses import asdict

from rua_harness.benches.libero.session import LiberoSession
from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.runtime.episode import Episode, Settings

from .policy import Controller, prompted


class ObservedSession(LiberoSession):
    """Inspect public tool results, even when the generated code doesn't print them."""

    def __init__(self, *args, controller, fault, **kwargs):
        super().__init__(*args, **kwargs)
        self.controller = controller
        self.fault = fault
        self.injected = False
        self.actions = 0

    def dispatch(self, name, args, kwargs):
        try:
            if self.fault == "miss_once" and not self.injected and name == "measure" and not self.over:
                self.injected = True
                self.rec.event({"kind": "injected_miss", "operation": name})
                raise CallFailed("NotFound", "No current measurement. Try a new observation.")
            value = super().dispatch(name, args, kwargs)
        except CallFailed as exc:
            self.controller.error(exc.kind, exc.text)
            raise
        except Stop:
            # On goal completion the harness terminates the cell instead of returning a Move.
            if self.over:
                self.actions += 1
            raise
        self.controller.observe(name, value)
        if name in ("goto", "arc", "gripper", "home", "measure", "find", "look") and not kwargs.get("dry_run"):
            self.actions += 1
        return value


class DecisionGateway:
    """Delegate transport, retry, accounting and shutdown to the original Gateway."""

    def __init__(self, gateway, episode):
        self.gateway = gateway
        self.episode = episode

    def __getattr__(self, name):
        return getattr(self.gateway, name)

    def ask(self, messages, tools, **kwargs):
        ep = self.episode
        ep.finish_turn()
        controller = ep.session.controller
        decision = controller.decide()
        old_limit = self.gateway.max_tokens
        try:
            self.gateway.max_tokens = decision.limit
            reply = self.gateway.ask(prompted(messages, decision), tools, **kwargs)
        finally:
            self.gateway.max_tokens = old_limit
        # Use the same IDs that Episode assigns after this reply.
        calls = [ep._normalise(c, i) for i, c in enumerate(reply.calls)]
        for i, call in enumerate(calls):
            if not reply.calls[i].get("id"):
                call["id"] = f"call_{ep.turns + 1}_{i}"
        ep.current = dict(turn=ep.turns + 1, **asdict(decision), latency=reply.seconds,
                          calls=len(calls), actions_before=ep.session.actions)
        if decision.alarms and decision.hint and calls:
            # Capture pictures *before* the next trim. Never store verdicts in the prompt.
            request = prompted(ep.conv.for_record(), decision)
            target = {"role": "assistant", "content": reply.text or "", "tool_calls": calls}
            filename = f"recovery_{ep.turns + 1:03d}.json"
            ep.rec.write_json(filename, {"messages": [*request, target], "tools": tools})
            ep.current["sample"] = filename
        controller.reply(calls, reply.finish_reason, ep.session.step)
        return reply


class RecoveryEpisode(Episode):
    def __init__(self, session, settings, result_dir):
        super().__init__(session, settings, result_dir)
        self.current = None
        self.decisions = []

    def _setup(self):
        super()._setup()
        self.gateway = DecisionGateway(self.gateway, self)

    def _answer(self, call):
        answer = super()._answer(call)
        if answer.startswith(("Could not read the arguments", "python needs", "There is no tool")):
            self.session.controller.alarm("tool_error")
        return answer

    def _cell(self, code):
        text = super()._cell(code)
        if "Traceback (most recent call last)" in text and not self.session.controller.pending:
            self.session.controller.alarm("tool_error")
        return text

    def finish_turn(self):
        if self.current is not None:
            row = self.current
            row["actions"] = self.session.actions - row.pop("actions_before")
            row["after"] = list(self.session.controller.pending)
            self.decisions.append(row)
            self.rec.event({"kind": "decision", **row})
            self.current = None

    def _wrap_up(self):
        self.finish_turn()
        super()._wrap_up()


def simulate(plan, mode, task, seed, output, paths):
    controller = Controller(mode, plan["normal_tokens"], plan["recovery_tokens"])
    session = ObservedSession({"task_name": task, "eval_seed": seed}, controller=controller,
                              fault=plan["fault"], python=paths["sim"], env_file=paths["env"],
                              egl_device="0", profile="libero")
    settings = Settings(api_base=paths["api"], model=plan["models"][mode], sam3_url=paths["sam"],
                        api_key_file="", stream=False, reasoning_effort="", max_tokens=controller.normal,
                        depth=True, ladder=False, max_turns=plan["max_turns"], budget_s=plan["budget_s"],
                        images_max=8, images_low=4)
    episode = RecoveryEpisode(session, settings, output)
    episode.run()
    data = json.loads((episode.rec.dir / "result.json").read_text(encoding="utf-8"))
    decisions = episode.decisions
    valid = (data["end"] not in {"error", "unknown", "gateway_error"}
             and not data["errors"] and bool(data["verdict"]) and not data["verdict"].get("failure")
             and session.perception and data["turns"] == len(decisions))
    return {
        "valid": valid, "success": data["success"], "end": data["end"], "errors": data["errors"],
        "record": episode.rec.dir.name, "seconds": data["seconds"], "turns": data["turns"],
        "completion_tokens": data["tokens"]["completion"], "injected": session.injected,
        "tool_calls": sum(row["calls"] for row in decisions),
        "robot_calls": data["robot_calls"], "latencies_s": [row["latency"] for row in decisions],
        "alarms": sum(bool(row["alarms"]) for row in decisions),
        "interventions": sum(bool(row["hint"]) for row in decisions), "decisions": decisions,
    }
