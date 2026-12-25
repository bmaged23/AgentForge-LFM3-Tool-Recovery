"""Shared multi-turn loop for the decision and argument-correction fixtures."""
from copy import deepcopy
import json
import re

from .tool_calls import parse_calls


def parse_final(raw):
    """Read the final JSON answer after optional reasoning and end markers."""
    clean = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
    if '</think>' in clean and '<think>' not in clean:
        clean = clean.split('</think>', 1)[1].strip()
    clean = clean.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
    final = json.loads(clean)
    if not isinstance(final, dict):
        raise ValueError('final answer must be an object')
    extra = {'answer': 'answer', 'clarify': 'field', 'success': None, 'stop': None}
    outcome = final.get('outcome')
    if not isinstance(outcome, str) or outcome not in extra:
        raise ValueError('invalid outcome')
    keys = {'outcome'} | ({extra[outcome]} if extra[outcome] else set())
    if set(final) != keys or any(not isinstance(final[key], str) for key in keys):
        raise ValueError('invalid fields for outcome')
    return final


def run(case, exposed, env, generate, max_turns):
    """Drive one trajectory; ``env`` provides step, finish and a trace list."""
    if type(max_turns) is not int or not 1 <= max_turns <= 6:
        raise ValueError('invalid turn budget')
    messages, tools = deepcopy(exposed['prompt']), deepcopy(exposed['tools'])
    raw_turns, observations, error, final = [], [], None, None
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
                call = calls[0]
                observed = env.step(call['name'], call['arguments'])
                observations.append({'turn': turn, 'tool': call['name'], 'result': deepcopy(observed)})
                call_id = 'call_' + str(turn)
                messages.append({'role': 'assistant', 'content': '', 'tool_calls': [{
                    'id': call_id, 'type': 'function',
                    'function': {'name': call['name'], 'arguments': call['arguments']}}]})
                messages.append({'role': 'tool', 'tool_call_id': call_id,
                                 'content': json.dumps(observed, sort_keys=True)})
                continue
            final = parse_final(raw)
            break
        except (ValueError, TypeError, RuntimeError) as exc:
            error = type(exc).__name__ + ': ' + str(exc)[:150]
            break
    return {'id': case['id'], 'fault_type': case['fault_type'], 'tool_family': case['tool_family'],
            **env.finish(final), 'error': error, 'actions': deepcopy(env.trace),
            'observations': observations, 'raw_turns': raw_turns}
