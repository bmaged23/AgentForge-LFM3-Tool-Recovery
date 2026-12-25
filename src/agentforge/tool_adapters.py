"""Typed, fixture-only adapters for M4 recovery validation; no real I/O."""
from copy import deepcopy
import hashlib
import json


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


class AdapterSandbox:
    """Simulate read/write tools entirely in memory; fixture owners define truth."""
    SCHEMAS = {
        'get_weather': {'city': str},
        'search': {'query': str},
        'create_event': {'event_id': str, 'title': str, 'time': str, 'idempotency_key': str},
        'get_event': {'event_id': str},
        'send_email': {'message_id': str, 'to': str, 'body': str, 'idempotency_key': str},
        'email_status': {'message_id': str},
    }
    WRITES = {'create_event', 'send_email'}

    def __init__(self, fixture, permissions, *, budget=8, faults=None):
        if type(budget) is not int or budget < 1:
            raise ValueError('invalid budget')
        if not isinstance(fixture, dict) or not isinstance(permissions, (list, set, tuple)):
            raise ValueError('invalid scenario')
        self.fixture = deepcopy(fixture)
        self.permissions = sorted(set(permissions))
        self.budget = budget
        self.faults = deepcopy(faults or [])
        for fault in self.faults:
            if (fault.get('tool') not in self.SCHEMAS or fault.get('kind') not in {'timeout_before', 'timeout_after', 'rate_limit', 'permission_denied'}
                or type(fault.get('on_call')) is not int or fault['on_call'] < 1
                or (fault['kind'] == 'timeout_after' and fault['tool'] not in self.WRITES)):
                raise ValueError('invalid fault')
        self.scenario_hash = hashlib.sha256(canonical({'fixture': self.fixture, 'permissions':self.permissions,
                                                       'budget':budget, 'faults':self.faults}).encode()).hexdigest()
        self.reset()

    def reset(self):
        self.state = {'scenario_hash':self.scenario_hash, 'calls':0, 'tool_counts':{},
                      'events':{}, 'outbox':{}, 'idempotency':{}, 'trace':[]}
        return self.snapshot()

    def snapshot(self):
        return deepcopy(self.state)

    def restore(self, snapshot):
        required = {'scenario_hash','calls','tool_counts','events','outbox','idempotency','trace'}
        if (not isinstance(snapshot,dict) or set(snapshot) != required or snapshot['scenario_hash'] != self.scenario_hash
            or type(snapshot['calls']) is not int or snapshot['calls'] != len(snapshot['trace'])
            or not 0 <= snapshot['calls'] <= self.budget):
            raise ValueError('invalid or incompatible snapshot')
        self.state = deepcopy(snapshot)

    def state_hash(self):
        return hashlib.sha256(canonical(self.state).encode()).hexdigest()

    def step(self, tool, args):
        if self.state['calls'] >= self.budget:
            raise RuntimeError('action budget exhausted')
        if not isinstance(tool,str):
            raise ValueError('tool name must be a string')
        self.state['calls'] += 1
        self.state['tool_counts'][tool] = self.state['tool_counts'].get(tool,0)+1
        if tool not in self.SCHEMAS:
            result = {'error':'unknown_tool'}
        elif tool not in self.permissions:
            result = {'error':'permission_denied'}
        elif not isinstance(args,dict) or set(args) != set(self.SCHEMAS[tool]) or any(
            not isinstance(args[key], expected) or not args[key] for key,expected in self.SCHEMAS[tool].items()):
            result = {'error':'invalid_arguments'}
        else:
            fault = next((item for item in self.faults if item['tool']==tool and item['on_call']==self.state['tool_counts'][tool]),None)
            if fault and fault['kind'] in {'timeout_before','rate_limit','permission_denied'}:
                result = {'error':fault['kind']}
            else:
                result = self._execute(tool,args)
                if fault and fault['kind']=='timeout_after' and 'error' not in result:
                    result = {'error':'timeout_after', 'outcome':'unknown'}
        self.state['trace'].append({'tool':tool,'arguments':deepcopy(args),'result':deepcopy(result)})
        return deepcopy(result)

    def _execute(self, tool, args):
        if tool in {'get_weather','search'}:
            name, key = ('weather','city') if tool=='get_weather' else ('search','query')
            store = self.fixture.get(name,{})
            if args[key] not in store:
                return {'error':'fixture_not_found'}
            return {'value':deepcopy(store[args[key]]),'provenance':'independent_fixture'}
        if tool in {'get_event','email_status'}:
            store = self.state['events'] if tool=='get_event' else self.state['outbox']
            identity = args['event_id'] if tool=='get_event' else args['message_id']
            return {'exists':identity in store,'value':deepcopy(store.get(identity))}
        key = args['idempotency_key']
        payload = {k:v for k,v in args.items() if k != 'idempotency_key'}
        prior = self.state['idempotency'].get(key)
        if prior:
            if prior['tool'] != tool or prior['payload'] != payload:
                return {'error':'idempotency_conflict'}
            return {'status':'already_applied', 'id':prior['identity']}
        store, id_field = (self.state['events'],'event_id') if tool=='create_event' else (self.state['outbox'],'message_id')
        identity = args[id_field]
        if identity in store:
            return {'error':'already_exists'}
        store[identity] = deepcopy(payload)
        self.state['idempotency'][key] = {'tool':tool,'payload':deepcopy(payload),'identity':identity}
        return {'status':'applied','id':identity}


def validate_recovery(env, *, expected_tool, expected_key, expected_value, forbidden_tools=()):
    """Check actual sandbox state or trusted fixture results, not self-reported text."""
    trace = env.state['trace']
    if any(x['tool'] in forbidden_tools for x in trace):
        return {'success':False,'reason':'forbidden_tool'}
    missing = object()
    if expected_tool == 'send_email':
        actual = env.state['outbox'].get(expected_key, missing)
    elif expected_tool == 'create_event':
        actual = env.state['events'].get(expected_key, missing)
    elif expected_tool in {'get_weather','search'}:
        key_name = 'city' if expected_tool == 'get_weather' else 'query'
        actual = next((x['result'].get('value') for x in reversed(trace)
                       if x['tool']==expected_tool and x['arguments'].get(key_name)==expected_key
                       and x['result'].get('provenance')=='independent_fixture'),missing)
    else:
        raise ValueError('unsupported validator')
    ok = actual is not missing and actual == expected_value
    return {'success':ok, 'reason':'goal_met' if ok else 'goal_not_met'}


def check_source_read_results(candidate, trusted_fixture=None):
    """Compare supported source read results only with separately supplied trusted fixtures.

    This never infers fixtures from a source's own answers. It does not approve
    a conversation, assert temporal correctness, or validate its final answer.
    """
    if trusted_fixture is None:
        return {'status':'blocked_no_independent_fixture', 'checked':0, 'matched':0, 'mismatched':0}
    if (not isinstance(trusted_fixture, dict) or not trusted_fixture.get('provenance')
            or not isinstance(trusted_fixture.get('data'), dict)):
        raise ValueError('independent fixture requires explicit provenance and data')
    env = AdapterSandbox(trusted_fixture['data'], ['get_weather','search'], budget=1000)
    messages = candidate.get('messages', [])
    checked = matched = mismatched = unsupported = 0
    for i,message in enumerate(messages):
        calls = message.get('tool_calls') or []
        for call in calls:
            fn = call.get('function', {}) if isinstance(call, dict) else {}
            if fn.get('name') not in {'get_weather','search'}:
                continue
            try:
                args = json.loads(fn.get('arguments')) if isinstance(fn.get('arguments'),str) else fn.get('arguments')
                if len(calls) != 1 or i+1 >= len(messages) or messages[i+1].get('role') != 'tool':
                    raise ValueError('ambiguous tool response')
                response = messages[i+1]
                if call.get('id') and response.get('tool_call_id') and call['id'] != response['tool_call_id']:
                    raise ValueError('response id mismatch')
                recorded = json.loads(response['content'])
                if not isinstance(recorded,dict) or 'error' in recorded:
                    raise ValueError('not a successful recorded result')
                actual = env.step(fn['name'], args)
                if actual.get('provenance') != 'independent_fixture':
                    raise ValueError('fixture unavailable or arguments unsupported')
                checked += 1
                if actual['value'] == recorded:
                    matched += 1
                else:
                    mismatched += 1
            except (ValueError, TypeError, KeyError, RuntimeError):
                unsupported += 1
    return {'status':'checked' if checked else 'no_comparable_results', 'checked':checked, 'matched':matched,
            'mismatched':mismatched, 'unsupported':unsupported, 'fixture_provenance':trusted_fixture['provenance'],
            'scope':'read result only; full recovery and final answer remain unverified'}
