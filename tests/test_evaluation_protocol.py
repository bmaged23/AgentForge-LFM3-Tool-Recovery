import copy
import unittest
from agentforge.evaluation_protocol import bind,case_seed,verify_binding,verify_matched_runs


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol={'base_model':'model','base_revision':'r1','tokenizer_revision':'r1',
           'template_settings':{'thinking':False},'decoding':{'max_new_tokens':512},
           'case_seed_policy':{'master':42,'replicates':3},'task_budgets':{'workflow':8},
           'parser':'native_v1','scorers':{'workflow':'v1'},'dataset_hashes':{'holdout':'abc'},
           'source_hashes':{'workflow':'def'}}

    def test_protocol_changes_fail(self):
        binding=bind(self.protocol)
        self.assertTrue(verify_binding(self.protocol,binding))
        changed=copy.deepcopy(self.protocol);changed['decoding']['max_new_tokens']=256
        with self.assertRaises(ValueError):verify_binding(changed,binding)
        with self.assertRaises(ValueError):bind({**self.protocol,'unexpected':1})

    def test_case_seeds_and_matched_runs(self):
        seed=case_seed('case-a',1,42)
        self.assertEqual(seed,case_seed('case-a',1,42))
        self.assertNotEqual(seed,case_seed('case-a',2,42))
        run={'protocol_sha256':bind(self.protocol)['protocol_sha256'],
             'cases':[{'id':'case-a','replicate':1,'seed':seed},{'id':'case-b','replicate':0,'seed':case_seed('case-b',0,42)}]}
        other=copy.deepcopy(run);other['cases'].reverse()
        self.assertTrue(verify_matched_runs(run,other))
        other['cases'][0]['seed']+=1
        with self.assertRaises(ValueError):verify_matched_runs(run,other)
        with self.assertRaises(ValueError):verify_matched_runs(run,{'protocol_sha256':run['protocol_sha256'],'cases':run['cases']*2})
