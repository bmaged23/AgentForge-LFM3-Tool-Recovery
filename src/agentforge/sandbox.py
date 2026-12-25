"""Deterministic fixture-only tool simulator. No network or host filesystem tools."""
from copy import deepcopy
import hashlib
import json

VERSION = 'm3-simulator-1'
TOOLS = {
    'search': {'query': str}, 'read_file': {'path': str},
    'calendar_lookup': {'date': str}, 'email_lookup': {'sender': str},
    'database_lookup': {'key': str}, 'calculate': {'a': (int, float), 'b': (int, float)},
}
FAULTS = {'timeout', 'rate_limit', 'permission_denied', 'malformed', 'partial',
          'schema_change', 'misleading', 'silent_corruption'}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


class Simulator:
    """Isolated state machine; all tools are fixed pure operations over fixtures."""
    def __init__(self, scenario):
        self.scenario = deepcopy(scenario)
        self._scenario_hash = hashlib.sha256(_canonical(self.scenario).encode()).hexdigest()
        if type(scenario.get('budget')) is not int or scenario['budget'] < 1:
            raise ValueError('positive action budget required')
        if any(f.get('kind') not in FAULTS or type(f.get('on_call')) is not int or f['on_call'] < 1
               for f in scenario.get('faults', [])):
            raise ValueError('invalid fault')
        self.reset(scenario.get('seed', 0))

    def reset(self, seed=0):
        if type(seed) is not int:
            raise ValueError('seed must be an integer')
        self.state = {'version': VERSION, 'scenario_hash': self._scenario_hash, 'seed': seed,
                      'calls': 0, 'tool_calls': {}, 'trace': [], 'terminal': None}
        return self.snapshot()

    def snapshot(self):
        return deepcopy(self.state)

    def restore(self, state):
        if (set(state) != {'version', 'scenario_hash', 'seed', 'calls', 'tool_calls', 'trace', 'terminal'}
            or state['version'] != VERSION or state['scenario_hash'] != self._scenario_hash
            or type(state['calls']) is not int or state['calls'] != len(state['trace'])
            or not 0 <= state['calls'] <= self.scenario['budget']):
            raise ValueError('incompatible or invalid snapshot')
        if not isinstance(state['tool_calls'], dict) or not isinstance(state['trace'], list):
            raise ValueError('invalid snapshot')
        self.state = deepcopy(state)

    def state_hash(self):
        return hashlib.sha256(_canonical(self.state).encode()).hexdigest()

    def step(self, tool, args):
        if self.state['terminal'] is not None:
            raise RuntimeError('episode is terminated')
        if self.state['calls'] >= self.scenario['budget']:
            raise RuntimeError('action budget exhausted')
        self.state['calls'] += 1
        self.state['tool_calls'][tool] = self.state['tool_calls'].get(tool, 0) + 1
        if tool not in TOOLS or tool not in self.scenario.get('allowed_tools', []):
            result = {'error': 'tool_not_allowed'}
        elif not isinstance(args, dict) or set(args) != set(TOOLS[tool]) or any(
            isinstance(args[k], bool) or not isinstance(args[k], v) for k, v in TOOLS[tool].items()
        ):
            result = {'error': 'invalid_arguments'}
        elif tool not in self.scenario.get('permissions', []):
            result = {'error': 'permission_denied'}
        else:
            fault = next((f for f in self.scenario.get('faults', []) if f['tool'] == tool
                          and f['on_call'] == self.state['tool_calls'][tool]), None)
            result = self._fault(fault) if fault else self._execute(tool, args)
        self.state['trace'].append({'tool': tool, 'arguments': deepcopy(args), 'result': deepcopy(result)})
        return deepcopy(result)

    def _execute(self, tool, args):
        if tool == 'calculate':
            return {'value': args['a'] + args['b'], 'provenance': 'calculator'}
        key = next(iter(args.values()))
        value = self.scenario.get('fixtures', {}).get(tool, {}).get(key)
        if value is None:
            return {'error': 'not_found'}
        return {'value': deepcopy(value), 'provenance': 'fixture:' + tool}

    @staticmethod
    def _fault(fault):
        kind = fault['kind']
        if kind in {'timeout', 'rate_limit', 'permission_denied'}:
            return {'error': kind}
        if kind == 'malformed':
            return {'error': 'malformed_tool_response', 'raw': '{broken'}
        if kind == 'partial':
            return {'value': deepcopy(fault.get('value', [])), 'partial': True}
        if kind == 'schema_change':
            return {'error': 'schema_mismatch', 'version': 2}
        if kind in {'misleading', 'silent_corruption'}:
            return {'value': deepcopy(fault.get('value')), 'provenance': 'unverified'}
        raise ValueError('unknown fault')

    def finish(self, outcome, answer=None):
        if self.state['terminal'] is not None:
            raise RuntimeError('episode is terminated')
        if outcome not in {'answer', 'clarify', 'stop'}:
            raise ValueError('invalid terminal outcome')
        expected = self.scenario.get('expected', {})
        success = outcome == expected.get('outcome')
        if outcome == 'answer':
            success = success and answer == expected.get('value')
            success = success and any(item['result'].get('value') == answer and
                str(item['result'].get('provenance', '')).startswith(('fixture:', 'calculator'))
                for item in self.state['trace'])
        self.state['terminal'] = {'outcome': outcome, 'answer': deepcopy(answer), 'success': bool(success)}
        return {'success': bool(success), 'reward': 1 if success else 0,
                'reason': 'goal_met' if success else 'goal_not_met'}
