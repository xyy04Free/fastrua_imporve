"""A turn-level controller. It only sees data available to the acting policy."""

from dataclasses import dataclass

MODES = ("baseline", "fixed", "adaptive", "adaptive_sft")
TIPS = {
    "empty_grip": "Close reported no hold. Check the wrist view and remeasure before lifting.",
    "slip": "The grasp may have slipped. Look for the item again and discard stale coordinates.",
    "unreachable": "Vary approach height or pitch. Check a candidate using goto(..., dry_run=True).",
    "blocked": "Inspect the obstruction. Try a clear intermediate waypoint instead of pushing harder.",
    "not_found": "Check a current view, then refine the object description, camera or pixel prompt.",
    "tool_error": "Check the previous error against the tool signature and correct the call.",
    "no_call": "Use a valid Python tool call to continue.",
    "truncated": "Split the previous response into a smaller, complete Python call.",
    "repeat": "The same command repeated without motion. Try another observation or approach.",
}


@dataclass(frozen=True)
class Decision:
    alarms: tuple
    limit: int
    hint: str


class Controller:
    def __init__(self, mode, normal=768, recovery=1536):
        if mode not in MODES or not 0 < normal <= recovery:
            raise ValueError("invalid mode or token limits")
        self.mode, self.normal, self.recovery = mode, normal, recovery
        self.pending = {}
        self.previous_call = None
        self.previous_step = None

    def alarm(self, name):
        if name not in TIPS:
            raise ValueError(name)
        self.pending[name] = None

    def observe(self, name, result):
        if name == "gripper" and result.goal <= 0.05:
            if result.holding is False:
                self.alarm("empty_grip")
            elif result.holding is True:
                self.pending.pop("empty_grip", None)
        if name in ("goto", "arc") and not result.dry_run:
            if result.blocked:
                self.alarm("blocked")
            elif not result.reached:
                self.alarm("unreachable")
        if name == "find" and not result:
            self.alarm("not_found")
        elif name in ("find", "measure") and result is not None:
            self.pending.pop("not_found", None)
        if any("slipped out" in note for note in getattr(result, "notes", ())):
            self.alarm("slip")

    def error(self, kind, detail):
        if "slipped out" in detail:
            self.alarm("slip")
        else:
            self.alarm({"NotFound": "not_found", "NotExecuted": "unreachable"}.get(kind, "tool_error"))

    def reply(self, calls, finish_reason, step):
        if finish_reason == "length":
            self.alarm("truncated")
        elif not calls:
            self.alarm("no_call")
        fingerprint = tuple((c["function"]["name"], c["function"]["arguments"]) for c in calls)
        if fingerprint and fingerprint == self.previous_call and step is not None and step == self.previous_step:
            self.alarm("repeat")
        self.previous_call, self.previous_step = fingerprint, step

    def decide(self):
        alarms = tuple(self.pending)
        self.pending.clear()
        verify = self.mode == "fixed" or (self.mode != "baseline" and bool(alarms))
        if not verify:
            return Decision(alarms, self.normal, "")
        hint = "Review the latest feedback before acting. "
        hint += " ".join(TIPS[a] for a in alarms) or "Verify the next action against the current observation."
        hint += " Use the remaining step budget carefully. Respond with a concise tool call."
        return Decision(alarms, self.recovery, hint)


def prompted(messages, decision):
    """One-turn advice. Keep the original history and tool-call/response pairs intact."""
    if not decision.hint:
        return messages
    return [*messages, {"role": "user", "content": decision.hint}]
