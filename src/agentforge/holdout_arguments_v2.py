"""Argument-correction cases, version 2: the tool states its accepted values.

Version 1 rejected phrases such as "basic service package" although its schema
never listed the allowed words. Version 2 changes only what the model is shown;
the fixture and scoring are version 1's. Version 1 files are left unchanged so
its frozen results stay verifiable.
"""
from . import final_runner, holdout_arguments as base, holdout_loop

VERSION = 'arguments-holdout-prototype-2'
DOMAINS = base.DOMAINS
FAULTS = base.FAULTS
ArgumentFixture = base.ArgumentFixture


def candidates(variants=1, seed='arguments-v2-development'):
    rows = base.candidates(variants, seed)
    for row in rows:
        row['id'] = base._hash([VERSION, row['id']])
        row['template_id'] = row['tool_family'] + ':argument_correction_v2'
    return rows


def model_input(case):
    exposed = base.model_input(case)
    properties = exposed['tools'][0]['function']['parameters']['properties']
    words = ', '.join(sorted(base.DOMAINS[case['tool_family']][4]))
    properties[case['choice_key']]['description'] = f'One of: {words}. Pass only that word.'
    properties[case['date_key']]['description'] = 'The date as written in the request, or as YYYY-MM-DD.'
    return exposed


def rollout(case, generate, max_turns=5):
    """Evaluate one trajectory against a fresh isolated fixture."""
    return holdout_loop.run(case, model_input(case), base.ArgumentFixture(case), generate, max_turns)


def activate():
    """Make the shared runner evaluate the arguments pool with this version."""
    final_runner.ENGINES['arguments'] = __import__(__name__, fromlist=['rollout'])
