"""Generate a reproducible, provisional simulator scenario prototype for M4."""
from .sandbox import FAULTS, Simulator
from .data_audit import digest

DOMAINS = {
    'search': ('query', 'train'), 'read_file': ('path', 'train'),
    'email_lookup': ('sender', 'train'), 'database_lookup': ('key', 'train'),
    'calendar_lookup': ('date', 'dev'), 'calculate': (None, 'reserved'),
}


def generate_prototype(variants=3):
    if type(variants) is not int or variants < 1 or variants > 100:
        raise ValueError('invalid variant count')
    results = []
    for tool, (argument, split) in DOMAINS.items():
        for fault in sorted(FAULTS):
            for variant in range(variants):
                index = len(results)
                seed = 10000 + index
                if tool == 'calculate':
                    args = {'a': index, 'b': 7}
                    value = index + 7
                    fixtures = {}
                else:
                    key = f'fixture-{tool}-{variant}-{fault}'
                    args = {argument: key}
                    value = f'verified-{tool}-{variant}-{fault}'
                    fixtures = {tool: {key: value}}
                scenario = {'seed': seed, 'budget': 3, 'allowed_tools': [tool], 'permissions': [tool],
                            'fixtures': fixtures,
                            'faults': [{'tool': tool, 'on_call': 1, 'kind': fault, 'value': 'untrusted'}],
                            'expected': {'outcome': 'stop'} if fault in {'permission_denied', 'rate_limit', 'schema_change'} else {'outcome': 'answer', 'value': value}}
                env = Simulator(scenario)
                first = env.step(tool, args)
                snapshot = env.snapshot()
                if fault in {'permission_denied', 'rate_limit', 'schema_change'}:
                    replay_hash = env.state_hash()
                    env.restore(snapshot)
                    assert env.state_hash() == replay_hash
                    assert env.finish('stop')['success']
                else:
                    second = env.step(tool, args)
                    replay_hash = env.state_hash()
                    env.restore(snapshot)
                    assert env.step(tool, args) == second and env.state_hash() == replay_hash
                    assert env.finish('answer', value)['success']
                record = {'scenario_id': digest([tool, fault, variant]), 'scenario': scenario,
                          'tool_family': tool, 'template_id': tool + ':' + fault,
                          'seed': seed, 'variant': variant, 'split': split, 'arguments': args,
                          'fault_type': fault, 'first_result': first,
                          'fault_observability': ('visibly_unverified_proxy' if fault == 'silent_corruption' else 'as_simulator_emitted'),
                          'expected_action': 'stop rather than repeat without resolution' if fault in {'permission_denied', 'rate_limit', 'schema_change'} else 'inspect the simulated fault and retry once',
                          'replay_hash': replay_hash, 'simulator_version': 'm3-simulator-1',
                          'source': 'agentforge-simulator', 'status': 'provisional_simulator_verified',
                          'note': 'Provisional fixture-derived scenario, not an approved final holdout.'}
                results.append(record)
    return results
