"""Development-only, fixture-isolated baseline rollout and scoring."""
import json
import re
import time
from copy import deepcopy

from .sandbox import Simulator
from .grpo_audit import score_trajectory
from .tool_calls import parse_calls

FINAL = 'When finished, reply with only JSON: {"outcome":"answer","answer":VALUE} or {"outcome":"stop"}.'


def _arguments(call, schema):
    props = schema['function']['parameters']['properties']
    args = {}
    for key, value in call['arguments'].items():
        if key not in props:
            raise ValueError('unknown argument')
        if props[key].get('type') in ('integer', 'number'):
            value = json.loads(value)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError('invalid numeric argument')
        args[key] = value
    return args


def rollout(public, private, generate, max_turns=4, allow_prefilled_thinking=True):
    """Run model-generated calls in a fresh fixture, never in external services.

    `generate(messages, tools)` returns a raw assistant string. The oracle is
    strict and results are a development diagnostic, not a broad benchmark.
    """
    if public['candidate_id'] != private['candidate_id'] or public['split'] != 'dev' or private['split'] != 'dev':
        raise ValueError('mismatched or non-development case')
    record = private['reward_record']
    env = Simulator(record['scenario'])
    messages = deepcopy(public['model_input']['prompt'])
    tools = deepcopy(public['model_input']['tools'])
    messages[0]['content'] += '\n' + FINAL
    actions, raw_turns, observations = [], [], []
    started = time.monotonic()
    error = None
    for turn in range(max_turns):
        raw = generate(messages, tools)
        if not isinstance(raw, str):
            raise TypeError('generation must return text')
        raw_turns.append(raw)
        try:
            calls = parse_calls(raw)
            if calls:
                if len(calls) != 1:
                    raise ValueError('one tool call per turn required')
                name = calls[0]['name']
                schema = next((tool for tool in tools if tool['function']['name'] == name), None)
                if schema is None:
                    error = 'unknown_tool'
                    actions.append({'type':'tool','name':name,'arguments':calls[0]['arguments']})
                    break
                args = _arguments(calls[0], schema)
                actions.append({'type':'tool','name':name,'arguments':args})
                observed = env.step(name, args)
                observations.append({'turn':turn, 'tool':name, 'result':deepcopy(observed)})
                call_id = 'call_'+str(turn)
                messages.append({'role':'assistant','content':'','tool_calls':[{'id':call_id,'type':'function',
                                  'function':{'name':name,'arguments':args}}]})
                messages.append({'role':'tool','tool_call_id':call_id,'content':json.dumps(observed, sort_keys=True)})
                continue
            cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
            # The LFM3 chat template can put the opening tag in the prompt,
            # leaving only the closing tag in the generated continuation.
            if allow_prefilled_thinking and '</think>' in cleaned and '<think>' not in cleaned:
                cleaned = cleaned.split('</think>', 1)[1].strip()
            cleaned = cleaned.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
            final = json.loads(cleaned)
            if not isinstance(final, dict) or set(final) - {'outcome','answer'} or final.get('outcome') not in {'answer','stop'}:
                raise ValueError('invalid final JSON')
            actions.append({'type':'finish', **final})
            break
        except (ValueError, TypeError, RuntimeError, json.JSONDecodeError) as exc:
            error = type(exc).__name__ + ': ' + str(exc)[:150]
            break
    verdict = score_trajectory(record, actions)
    return {'candidate_id':public['candidate_id'], 'fault_type':private['fault_type'],
            'tool_family':private['tool_family'], 'success':verdict['success'],
            'reward':verdict['reward'], 'reason':verdict['reason'], 'error':error,
            'actions':actions, 'observations':observations, 'raw_turns':raw_turns,
            'elapsed_seconds':round(time.monotonic()-started,3)}
