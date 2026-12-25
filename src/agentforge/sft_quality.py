"""Narrow, fail-closed SFT arithmetic outcome audit; never grants training approval."""
from fractions import Fraction
import re
from .data_audit import replay_calculator, safe_arithmetic

# Deliberately narrow: one unambiguous, literal binary arithmetic expression.
_EXPR = r'\d+(?:\.\d+)?(?:\s*(?:\+|-|\*|/|x|×)\s*\d+(?:\.\d+)?){1,4}'
_USER_EXPR = re.compile(r'(?<![\w.])(' + _EXPR + r')(?!(?:\w|[.]\d))', re.I)
_NUMBER = r'[+-]?\d+(?:\.\d+)?'
_SHORT = re.compile(r'\s*(?:the result is|that comes out to)\s+(' + _NUMBER + r')[.!]?\s*', re.I)
_EQUATION = re.compile(r'\s*(' + _EXPR + r')\s*(?:=|is|equals|evaluates to)\s*(' + _NUMBER + r')[.!]?\s*', re.I)

def _normalize_expression(value):
    return re.sub(r'\s+', '', value).lower().replace('×', '*').replace('x', '*')

def audit_arithmetic_sft(candidate):
    """Audit user literal, independently recalculated tool result, and final answer.

    This is a restricted arithmetic prefilter, not trajectory or license verification.
    Ambiguous expressions, free-form answers, and unsupported numeric forms fail closed.
    """
    result = {'status': 'unsupported', 'training_approved': False,
              'scope': 'literal arithmetic and final response only; not a complete trajectory, license, or human review'}
    messages = candidate.get('messages')
    if not isinstance(messages, list) or not messages or any(not isinstance(m, dict) for m in messages):
        return result
    users = [m for m in messages if m.get('role') == 'user']
    assistants = [m for m in messages if m.get('role') == 'assistant']
    if len(users) != 1 or not assistants or messages[-1].get('role') != 'assistant':
        return result
    user = users[0].get('content')
    answer = assistants[-1].get('content')
    if not isinstance(user, str) or not isinstance(answer, str):
        return result
    expressions = list(_USER_EXPR.finditer(user))
    if len(expressions) != 1:
        return result
    other_text = user[:expressions[0].start()] + user[expressions[0].end():]
    if re.search(r'\d|\b(?:not|never|instead|minus|plus|times|divided|except)\b|don.t', other_text, re.I):
        return result
    expression = _normalize_expression(expressions[0].group(1))
    try:
        expected = safe_arithmetic(expression)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return result
    match = _SHORT.fullmatch(answer)
    if match:
        answer_number = match.group(1)
    else:
        match = _EQUATION.fullmatch(answer)
        if not match or _normalize_expression(match.group(1)) != expression:
            return result
        answer_number = match.group(2)
    try:
        final_ok = Fraction(answer_number) == expected
    except (ValueError, ZeroDivisionError):
        return result
    calculator = replay_calculator(candidate)
    # A matched arithmetic result alone may be for a different expression, so
    # bind an independently recalculated recorded call to the user's request.
    bound = False
    import json
    for i, message in enumerate(messages):
        for call in message.get('tool_calls') or []:
            fn = call.get('function', {}) if isinstance(call, dict) else {}
            if fn.get('name') != 'calculate':
                continue
            try:
                args = fn.get('arguments')
                args = json.loads(args) if isinstance(args, str) else args
                if not isinstance(args, dict) or set(args) != {'expression'} or _normalize_expression(args['expression']) != expression:
                    continue
                if len(message.get('tool_calls') or []) != 1 or i + 1 >= len(messages):
                    continue
                reply = messages[i+1]
                if reply.get('role') != 'tool' or (call.get('id') and reply.get('tool_call_id') != call['id']):
                    continue
                obj = json.loads(reply.get('content', ''))
                if isinstance(obj, dict) and 'result' in obj and Fraction(str(obj['result'])) == expected:
                    bound = True
            except (TypeError, ValueError, KeyError, ZeroDivisionError, AttributeError):
                continue
    result.update(status='arithmetic_prefilter_passed' if final_ok and bound and not calculator['numeric_result_mismatches'] else 'arithmetic_prefilter_failed',
                  expression=expression, final_answer_matches=final_ok,
                  user_bound_tool_result_matches=bound,
                  numeric_tool_mismatches=calculator['numeric_result_mismatches'],
                  distinct_task_key='arithmetic:'+expression,
                  has_think_text=any('<think>' in str(m.get('content','')).lower() for m in assistants),
                  training_approved=False)
    return result
