"""Small deterministic, local-only environment for early simulator work."""

from copy import deepcopy
import hashlib
import json


class Environment:
    """Execute fixture lookups under an action budget without external effects."""

    def __init__(self, fixtures, action_budget):
        if action_budget < 1:
            raise ValueError("action_budget must be positive")
        self.fixtures = deepcopy(fixtures)
        self.action_budget = action_budget
        self.reset()

    def reset(self):
        self.state = {"calls": 0, "trace": []}
        return self.snapshot()

    def step(self, tool, key):
        if self.state["calls"] >= self.action_budget:
            raise RuntimeError("action budget exhausted")
        self.state["calls"] += 1
        if tool not in self.fixtures:
            result = {"error": "unknown_tool"}
        elif key not in self.fixtures[tool]:
            result = {"error": "not_found"}
        else:
            result = deepcopy(self.fixtures[tool][key])
        self.state["trace"].append({"tool": tool, "key": key, "result": deepcopy(result)})
        return result

    def snapshot(self):
        return deepcopy(self.state)

    def restore(self, snapshot):
        if set(snapshot) != {"calls", "trace"} or snapshot["calls"] != len(snapshot["trace"]):
            raise ValueError("invalid snapshot")
        if not 0 <= snapshot["calls"] <= self.action_budget:
            raise ValueError("snapshot exceeds action budget")
        self.state = deepcopy(snapshot)

    def state_hash(self):
        payload = json.dumps(self.state, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()
