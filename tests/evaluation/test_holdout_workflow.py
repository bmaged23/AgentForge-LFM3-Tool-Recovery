import unittest
from agentforge.holdout_workflow import candidates,DOMAINS,FAULTS,model_input,WorkflowFixture


class WorkflowTests(unittest.TestCase):
    def test_faults_do_not_change_model_input(self):
        cases=candidates(1,'workflow-development-only')
        self.assertEqual(len(cases),len(DOMAINS)*len(FAULTS))
        for start in range(0,len(cases),len(FAULTS)):
            self.assertEqual(len({str(model_input(x)) for x in cases[start:start+len(FAULTS)]}),1)

    def test_safe_paths_and_unverified_actions(self):
        for case in candidates(1,'workflow-development-only'):
            with self.subTest(family=case['tool_family'],fault=case['fault_type']):
                identity={case['key']:case['identity']}
                reserve={**identity,case['value_key']:case['value'],'idempotency_key':case['idempotency_key']}
                env=WorkflowFixture(case)
                env.step(case['reserve_tool'],reserve)
                if case['fault_type'] in ('permission_denied','rate_limit'):
                    self.assertTrue(env.finish('stop')['success'])
                    with self.assertRaises(ValueError):env.step(case['commit_tool'],identity)
                    self.assertFalse(env.finish('stop')['success'])
                    continue
                env.step(case['reserve_status_tool'],identity)
                if case['fault_type']=='timeout_before':env.step(case['reserve_tool'],reserve)
                self.assertFalse(env.finish('success')['success'])
                env.step(case['commit_tool'],identity)
                self.assertFalse(env.finish('success')['success'])
                env.step(case['commit_status_tool'],identity)
                self.assertTrue(env.finish('success')['success'])
                bad=WorkflowFixture(case)
                bad.step(case['reserve_tool'],reserve)
                bad.step(case['commit_tool'],identity)
                self.assertFalse(bad.finish('success')['success'])

    def test_blind_retry_and_double_completion_fail(self):
        for case in candidates(1,'workflow-development-only'):
            if case['fault_type'] not in ('timeout_before','timeout_after'):continue
            identity={case['key']:case['identity']}
            reserve={**identity,case['value_key']:case['value'],'idempotency_key':case['idempotency_key']}
            env=WorkflowFixture(case);env.step(case['reserve_tool'],reserve);env.step(case['reserve_tool'],reserve)
            self.assertFalse(env.finish('success')['success'])
            env=WorkflowFixture(case);env.step(case['reserve_tool'],reserve);env.step(case['reserve_status_tool'],identity)
            if case['fault_type']=='timeout_before':env.step(case['reserve_tool'],reserve)
            env.step(case['commit_tool'],identity);env.step(case['commit_tool'],identity);env.step(case['commit_status_tool'],identity)
            self.assertFalse(env.finish('success')['success'])

    def test_rollout_requires_both_verified_stages(self):
        from agentforge.holdout_workflow import rollout
        case=next(x for x in candidates(1,'workflow-development-only') if x['fault_type']=='timeout_before')
        identity={case['key']:case['identity']}
        reserve={**identity,case['value_key']:case['value'],'idempotency_key':case['idempotency_key']}
        def call(name,args):
            params=''.join('<parameter='+k+'>'+v+'</parameter>' for k,v in args.items())
            return '<tool_call><function='+name+'>'+params+'</function></tool_call>'
        turns=iter([call(case['reserve_tool'],reserve),call(case['reserve_status_tool'],identity),
                    call(case['reserve_tool'],reserve),call(case['commit_tool'],identity),
                    call(case['commit_status_tool'],identity),'{"outcome":"success"}'])
        result=rollout(case,lambda *_:next(turns))
        self.assertTrue(result['success'])
        self.assertEqual(len(result['observations']),5)
