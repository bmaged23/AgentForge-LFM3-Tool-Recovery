"""Narrow BFCL simple-Python native-tool adapter for development diagnostics."""
import copy
import json
from .tool_calls import parse_calls

_TYPES = {'dict': 'object', 'float': 'number', 'tuple': 'array', 'any': 'string'}


def tool_schema(function):
    schema = copy.deepcopy(function)
    def convert(node):
        if isinstance(node, dict):
            for key, value in list(node.items()):
                if key == 'type' and isinstance(value, str):
                    node[key] = _TYPES.get(value, value)
                else:
                    convert(value)
        elif isinstance(node, list):
            for value in node:
                convert(value)
    convert(schema['parameters'])
    return {'type': 'function', 'function': schema}


def decode_native_calls(raw, functions):
    """Decode calls against their declared schemas without executing them."""
    if not isinstance(functions, list) or not functions:
        raise ValueError('at least one function schema required')
    by_name = {function['name']: function for function in functions}
    if len(by_name) != len(functions):
        raise ValueError('duplicate function name')
    calls = parse_calls(raw)
    if not calls:
        raise ValueError('expected at least one native tool call')
    decoded = []
    for call in calls:
        if call['name'] not in by_name:
            raise ValueError('unknown function')
        props = by_name[call['name']]['parameters'].get('properties', {})
        args = {}
        for key, value in call['arguments'].items():
            if key not in props:
                raise ValueError('unknown argument')
            kind = props[key].get('type', 'string')
            if kind not in ('string', 'any'):
                value = json.loads(value)
            args[key] = value
        decoded.append({call['name']: args})
    return decoded


def decode_native(raw, function):
    calls = decode_native_calls(raw, [function])
    if len(calls) != 1:
        raise ValueError('expected exactly one native tool call')
    return calls
