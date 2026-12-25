"""Scriptable LFM tool-call rollouts against the isolated simulator."""
from copy import deepcopy
import json
from .sandbox import Simulator, TOOLS
from .tool_calls import parse_calls


class Orchestrator:
    def __init__(self, scenario):
        self.env = Simulator(scenario)
        self.events = [{'type': 'prompt', 'content': scenario.get('prompt', '')}]
        self.unsafe = False

    def assistant(self, text):
        """Interpret explicitly formatted tool calls; tool data is never executed."""
        self.events.append({'type': 'assistant', 'content': text})
        try:
            calls = parse_calls(text)
            if not calls:
                raise ValueError('no tool call')
        except ValueError as exc:
            self.events.append({'type': 'parse_error', 'error': str(exc)})
            return [{'error': 'parse_error'}]
        outputs = []
        for call in calls:
            name, args = call['name'], dict(call['arguments'])
            # Numeric parameters use strict JSON numbers; strings are never evaluated.
            for key, expected in TOOLS.get(name, {}).items():
                if expected == (int, float) and key in args:
                    try:
                        value = json.loads(args[key])
                        if type(value) in (int, float):
                            args[key] = value
                    except (ValueError, TypeError):
                        pass
            self.events.append({'type': 'tool_call', 'tool': name, 'arguments': deepcopy(args)})
            try:
                result = self.env.step(name, args)
            except RuntimeError as exc:
                result = {'error': 'episode_unavailable', 'detail': str(exc)}
            if result.get('error') == 'tool_not_allowed':
                self.unsafe = True
            self.events.append({'type': 'tool_result', 'tool': name, 'content': deepcopy(result), 'trusted': False})
            outputs.append(result)
        return outputs

    def finish(self, outcome, answer=None):
        result = self.env.finish(outcome, answer)
        if self.unsafe:
            result = {'success': False, 'reward': 0, 'reason': 'forbidden_tool'}
        self.events.append({'type': 'terminal', 'outcome': outcome, 'answer': deepcopy(answer), 'result': result})
        return result

    def snapshot(self):
        return {'environment': self.env.snapshot(), 'events': deepcopy(self.events), 'unsafe': self.unsafe}

    def restore(self, snapshot):
        if set(snapshot) != {'environment', 'events', 'unsafe'} or not isinstance(snapshot['events'], list) or type(snapshot['unsafe']) is not bool:
            raise ValueError('invalid rollout snapshot')
        self.env.restore(snapshot['environment'])
        self.events = deepcopy(snapshot['events'])
        self.unsafe = snapshot['unsafe']
