"""Restrict BFCL multi-turn calls to declared functions and literal arguments.

BFCL's pinned multi-turn executor uses eval on serialized calls. Only pass it
output from this function, and only with a separately reviewed fixture backend.
"""
import ast
import keyword
import math
import re

_NAME=re.compile(r'^[A-Za-z][A-Za-z0-9_]*$')


def _valid_name(name):
    return isinstance(name,str) and bool(_NAME.fullmatch(name)) and not keyword.iskeyword(name) and not name.startswith('_')


def _literal(value,depth=0):
    if depth>8:raise ValueError('argument nesting too deep')
    if value is None or type(value) in (bool,int,str):
        if isinstance(value,str) and len(value)>4096:raise ValueError('string argument too long')
        if type(value) is int and value.bit_length()>256:raise ValueError('integer argument too large')
        return
    if type(value) is float:
        if not math.isfinite(value):raise ValueError('non-finite number')
        return
    if type(value) is list:
        if len(value)>100:raise ValueError('list argument too long')
        for child in value:_literal(child,depth+1)
        return
    if type(value) is dict:
        if len(value)>100:raise ValueError('object argument too large')
        for key,child in value.items():
            if not isinstance(key,str):raise ValueError('object key must be string')
            _literal(key,depth+1);_literal(child,depth+1)
        return
    raise ValueError('argument must contain only JSON literals')


def _render_literal(value):
    # BFCL rewrites method-looking text with a regex before eval. Escape left
    # parentheses inside strings so the rewrite cannot alter string contents.
    if isinstance(value,str):return repr(value).replace('(',r'\x28')
    if type(value) is list:return '['+','.join(_render_literal(item) for item in value)+']'
    if type(value) is dict:return '{'+','.join(_render_literal(k)+':'+_render_literal(v) for k,v in value.items())+'}'
    return repr(value)


def safe_calls(decoded,allowed_names):
    """Render literal-only calls for known BFCL fixture functions, never raw code."""
    if not isinstance(allowed_names,(set,frozenset)) or not allowed_names or any(not _valid_name(n) for n in allowed_names):
        raise ValueError('invalid allowed function names')
    if not isinstance(decoded,list) or len(decoded)>10:raise ValueError('invalid call list')
    rendered=[]
    for call in decoded:
        if not isinstance(call,dict) or len(call)!=1:raise ValueError('invalid function call')
        name,args=next(iter(call.items()))
        if name not in allowed_names or not _valid_name(name):raise ValueError('function not allowed')
        if not isinstance(args,dict) or len(args)>100:raise ValueError('invalid call arguments')
        if any(not _valid_name(key) for key in args):raise ValueError('invalid argument name')
        for value in args.values():_literal(value)
        expression=name+'('+','.join(key+'='+_render_literal(value) for key,value in args.items())+')'
        if len(expression)>16384:raise ValueError('call too long')
        node=ast.parse(expression,mode='eval').body
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Name) or node.func.id!=name or node.args:
            raise ValueError('unsafe call structure')
        if any(item.arg not in args or ast.literal_eval(item.value)!=args[item.arg] for item in node.keywords):
            raise ValueError('unsafe argument structure')
        rendered.append(expression)
    return rendered
