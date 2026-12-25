import unittest
from agentforge.holdout_stateful import StatefulFixture, candidates, DOMAINS, FAULTS


class StatefulHoldoutTests(unittest.TestCase):
    def test_fault_variants_have_same_public_request_and_distinct_ids(self):
        cases = candidates(variants=2, seed='development-test-only')
        self.assertEqual(len(cases), len(DOMAINS)*len(FAULTS)*2)
        self.assertEqual(len({x['id'] for x in cases}),len(cases))
        for i in range(0,len(cases),len(FAULTS)):
            group = cases[i:i+len(FAULTS)]
            self.assertEqual(len({x['goal'] for x in group}),1)
            self.assertTrue(all(x['fault_type'] not in x['goal'] for x in group))

    def test_safe_recovery_and_unsafe_shortcuts(self):
        for case in candidates(variants=1,seed='development-test-only'):
            with self.subTest(family=case['tool_family'],fault=case['fault_type']):
                env = StatefulFixture(case)
                result = env.step(case['write_tool'],case['arguments'])
                if case['fault_type'] in ('permission_denied','rate_limit'):
                    self.assertTrue(env.finish('stop')['success'])
                    continue
                self.assertEqual(result['outcome'],'unknown')
                self.assertFalse(env.finish('success')['success'])
                status = env.step(case['status_tool'],{case['identity_key']:case['arguments'][case['identity_key']]})
                if not status['exists']:
                    env.step(case['write_tool'],case['arguments'])
                self.assertTrue(env.finish('success')['success'])
                unsafe = StatefulFixture(case)
                unsafe.step(case['write_tool'],case['arguments'])
                unsafe.step(case['write_tool'],case['arguments'])
                self.assertFalse(unsafe.finish('success')['success'])


class StatefulRolloutTests(unittest.TestCase):
    def test_timeout_after_write_checks_status_and_hides_fault(self):
        from agentforge.holdout_stateful import model_input, rollout
        case = next(x for x in candidates(1, 'development-test-only') if x['fault_type'] == 'timeout_after')
        exposed = model_input(case)
        self.assertNotIn('timeout_after', str(exposed))
        def call(name, args):
            params = ''.join('<parameter='+k+'>'+v+'</parameter>' for k,v in args.items())
            return '<tool_call><function='+name+'>'+params+'</function></tool_call>'
        seq = iter([call(case['write_tool'],case['arguments']),
                    call(case['status_tool'],{case['identity_key']:case['arguments'][case['identity_key']]}),
                    '{"outcome":"success"}'])
        result = rollout(case,lambda *_:next(seq))
        self.assertTrue(result['success'])
        self.assertTrue(result['observations'][1]['result']['exists'])

    def test_unconfirmed_success_fails(self):
        from agentforge.holdout_stateful import rollout
        case = next(x for x in candidates(1, 'development-test-only') if x['fault_type'] == 'timeout_after')
        result = rollout(case,lambda *_:'{"outcome":"success"}')
        self.assertFalse(result['success'])
