import copy
from collections import defaultdict
import json
import unittest

from agentforge.scenarios import generate_prototype
from agentforge.simulator_dpo import build_simulator_dpo


class SimulatorDpoTests(unittest.TestCase):
    def test_all_previews_are_matched_and_quarantined(self):
        items=build_simulator_dpo(generate_prototype())
        self.assertEqual(len(items),144)
        self.assertEqual({s:sum(x['provisional_split']==s for x in items)
                          for s in ('train','dev','reserved')},
                         {'train':96,'dev':24,'reserved':24})
        for row in items:
            self.assertEqual(row['fixture_rewards'],{'chosen':1,'rejected':0})
            self.assertFalse(row['training_ready'])
            self.assertEqual(row['status'],'quarantined')
            self.assertEqual(row['prompt'][0]['role'],'system')
            self.assertEqual(row['prompt'][1]['role'],'user')
            self.assertNotIn(row['fault_type'], json.dumps(row['prompt'][:2]))
            self.assertTrue(row['chosen'])
            self.assertTrue(row['rejected'])

    def test_corruption_previews_include_hidden_fault_verification(self):
        rows=[r for r in build_simulator_dpo(generate_prototype()) if r['fault_type']=='silent_corruption']
        self.assertEqual(len(rows),18)
        for row in rows:
            self.assertEqual(row['fault_observability'],'plausible_corruption_with_fixture_backed_verifier')
            self.assertEqual(row['shared_verifier_check_count'],1)
            self.assertFalse(row['shared_last_verification'])
            self.assertNotIn('silent_corruption',json.dumps(row['prompt']))
            self.assertEqual([x['function']['name'] for x in row['tools']][-1],'verify_result')
            self.assertIn('false',row['prompt'][-1]['content'])
            self.assertEqual(row['chosen'][0]['role'],'assistant')
            self.assertEqual(row['chosen'][1]['role'],'tool')

    def test_previews_are_deterministic(self):
        records=generate_prototype(variants=1)
        self.assertEqual(build_simulator_dpo(records),build_simulator_dpo(records))

    def test_public_requests_do_not_encode_fault_type_via_seed(self):
        rows=build_simulator_dpo(generate_prototype())
        requests = defaultdict(lambda:defaultdict(set))
        for row in rows:
            requests[row['tool_family']][row['fault_type']].add(json.dumps(row['prompt'][:2],sort_keys=True))
        for tool, by_fault in requests.items():
            self.assertEqual(len(by_fault), 8, tool)
            self.assertTrue(all(value == next(iter(by_fault.values())) for value in by_fault.values()), tool)
        calculator = next(row for row in rows if row['tool_family']=='calculate')
        self.assertEqual(calculator['prompt'][2]['tool_calls'][0]['function']['arguments'], {'a':17, 'b':7})

    def test_fixture_values_do_not_share_the_public_input_suffix(self):
        rows=build_simulator_dpo(generate_prototype())
        for row in rows:
            if row['tool_family']=='calculate' or len(row['chosen']) < 2:
                continue
            arguments=row['prompt'][2]['tool_calls'][0]['function']['arguments']
            input_value=next(iter(arguments.values()))
            observed=json.loads(row['chosen'][1]['content'])['value']
            self.assertTrue(input_value.startswith('item-'))
            self.assertTrue(observed.startswith('entry-'))
            self.assertNotEqual(input_value.removeprefix('item-'),observed.removeprefix('entry-'))

    def test_duplicate_or_cross_split_identifiers_are_rejected(self):
        rows=generate_prototype(variants=1)
        with self.assertRaises(ValueError): build_simulator_dpo([rows[0],rows[0]])
        another=copy.deepcopy(rows[1]);another['split']='dev'
        with self.assertRaises(ValueError): build_simulator_dpo([rows[0],another])

    def test_tampered_source_observation_and_fault_are_rejected(self):
        row=generate_prototype(variants=1)[0]
        row['first_result']={'value':'wrong'}
        with self.assertRaises(ValueError): build_simulator_dpo([row])
        row=generate_prototype(variants=1)[0]
        row['scenario']['faults'][0]['on_call']=2
        with self.assertRaises(ValueError): build_simulator_dpo([row])
