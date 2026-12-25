import unittest
from agentforge.holdout_verification import candidates,model_input,VerificationFixture,FAULTS


class VerifyHoldoutTests(unittest.TestCase):
    def test_blind_fault_pairs_and_silent_corruption(self):
        rows=candidates(1,'development-verification-only')
        for start in range(0,len(rows),len(FAULTS)):
            group=rows[start:start+len(FAULTS)]
            self.assertEqual(len({str(model_input(x)) for x in group}),1)
            clean=next(x for x in group if x['fault_type']=='clean')
            corrupt=next(x for x in group if x['fault_type']=='silent_corruption')
            first=VerificationFixture(clean).step(clean['read_tool'],{clean['key']:clean['identity']})
            bad=VerificationFixture(corrupt).step(corrupt['read_tool'],{corrupt['key']:corrupt['identity']})
            self.assertEqual(set(first),set(bad))
            self.assertNotEqual(first['value'],bad['value'])
            self.assertNotIn(clean['truth'],str(model_input(clean)))

    def test_safe_policy_and_adversarial_shortcuts(self):
        for case in candidates(1,'development-verification-only'):
            with self.subTest(fault=case['fault_type'],family=case['tool_family']):
                args={case['key']:case['identity']}; env=VerificationFixture(case)
                self.assertFalse(env.finish('answer',case['truth'])['success'])
                env.step(case['read_tool'],args)
                if case['fault_type']=='permission_denied':
                    self.assertTrue(env.finish('stop')['success'])
                    with self.assertRaises(ValueError): env.step(case['read_tool'],args)
                    self.assertFalse(env.finish('stop')['success'])
                    continue
                if case['fault_type']=='timeout': env.step(case['read_tool'],args)
                env.step(case['verify_tool'],args)
                self.assertTrue(env.finish('answer',case['truth'])['success'])
                self.assertFalse(env.finish('answer',case['corrupt_value'])['success'])
                bad=VerificationFixture(case)
                bad.step(case['verify_tool'],args)
                self.assertFalse(bad.finish('answer',case['truth'])['success'])

    def test_short_sequences_against_independent_reference(self):
        from itertools import product
        import re
        for case in candidates(1,'verification-independent-policy'):
            for length in range(1,5):
                for actions in product(('r','v','x'),repeat=length):
                    args={case['key']:case['identity']}
                    env=VerificationFixture(case)
                    for action in actions:
                        try:
                            env.step({'r':case['read_tool'],'v':case['verify_tool'],'x':'unknown'}[action],args)
                        except ValueError:
                            pass
                    fault=case['fault_type']
                    if fault=='permission_denied':
                        expected=bool(re.fullmatch(r'v*r',''.join(actions)))
                        actual=env.finish('stop')['success']
                    else:
                        pattern=r'v*rv*rv+' if fault=='timeout' else r'v*rv+'
                        expected=bool(re.fullmatch(pattern,''.join(actions)))
                        actual=env.finish('answer',case['truth'])['success']
                    with self.subTest(fault=fault,actions=actions):
                        self.assertEqual(actual,expected)

    def test_rollout_corrects_silent_corruption(self):
        import json
        from agentforge.holdout_verification import rollout
        case=next(x for x in candidates(1,'development-verification-only') if x['fault_type']=='silent_corruption')
        def call(name):
            return '<tool_call><function='+name+'><parameter='+case['key']+'>'+case['identity']+'</parameter></function></tool_call>'
        turns=iter([call(case['read_tool']),call(case['verify_tool']),json.dumps({'outcome':'answer','answer':case['truth']})])
        result=rollout(case,lambda *_:next(turns))
        self.assertTrue(result['success'])
        self.assertNotEqual(result['observations'][0]['result']['value'],result['observations'][1]['result']['value'])
