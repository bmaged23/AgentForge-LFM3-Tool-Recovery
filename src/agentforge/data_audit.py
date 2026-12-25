"""M4 source inspection and conservative candidate preparation."""
from collections import Counter
import hashlib
import json
import re

SOURCE_IDS = ('igidn/tool-failure-recovery', 'GurkanOz/tool-failure-recovery-trajectories',
              'zai-org/AgentInstruct', 'fahadhafeezofficial/agent-failure-bench', 'Team-ACE/ToolACE')

SOURCE_REVISIONS = {
    'igidn/tool-failure-recovery': 'b0eaebd87dec5771adf333d616ee20984ab3cc7d',
    'GurkanOz/tool-failure-recovery-trajectories': 'a53e9021823da414aac19b4197e6d272bd27f827',
    'zai-org/AgentInstruct': 'e252cf78ced8a0ea5f62cfd591784cdbbddbac8a',
    'fahadhafeezofficial/agent-failure-bench': '93257fb35460ed2916189467491e153d9f5844b2',
    'Team-ACE/ToolACE': '6bda777c88d21e5a204703c1ee45597a8fa4f734',
}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def normalize_messages(row):
    messages = row.get('messages') or row.get('conversations')
    if not isinstance(messages, list):
        return None, 'no_message_sequence'
    roles = {'human': 'user', 'gpt': 'assistant', 'system': 'system', 'user': 'user',
             'assistant': 'assistant', 'tool': 'tool', 'function': 'tool'}
    normalized = []
    if isinstance(row.get('system'), str) and row['system'].strip():
        normalized.append({'role':'system', 'content':row['system'], 'trainable_target':False})
    for message in messages:
        if not isinstance(message, dict):
            return None, 'malformed_message'
        role = roles.get(message.get('role', message.get('from')))
        if role is None:
            return None, 'unknown_role'
        content = message.get('content', message.get('value'))
        if content is None:
            content = ''
        if not isinstance(content, str):
            return None, 'non_text_content'
        item = {'role': role, 'content': content}
        # Preserve tool metadata; tool outputs stay context and never targets.
        for key in ('tool_calls', 'tool_call_id', 'name', 'function_call'):
            if message.get(key) is not None:
                item[key] = message[key]
        # No assistant message becomes a target until its correctness is verified.
        item['trainable_target'] = False
        normalized.append(item)
    if not any(m['role'] == 'user' for m in normalized) or not any(m['role'] == 'assistant' for m in normalized):
        return None, 'missing_user_or_assistant'
    return normalized, None


def prepare_sample(source, revision, source_split, indexed_rows):
    """Quarantine candidates pending license, executable and human review."""
    seen, accepted, counts = set(), [], Counter()
    for index, row in indexed_rows:
        counts['examined'] += 1
        key = digest(row)
        if key in seen:
            counts['exact_duplicates'] += 1
            continue
        seen.add(key)
        messages, error = normalize_messages(row)
        if error:
            counts[error] += 1
            continue
        accepted.append({'id': digest([source, revision, source_split, index, key]),
                         'source': source, 'revision': revision, 'source_split': source_split,
                         'source_row': index, 'source_hash': key, 'messages': messages,
                         'tools': row.get('tools'), 'metadata': row.get('metadata'),
                         'source_subcategory': row.get('source'),
                         'status': 'quarantined', 'execution_verified': False,
                         'license_reviewed': False, 'manual_reviewed': False,
                         'split': None})
        counts['quarantined_candidates'] += 1
    return accepted, dict(counts)


def split_groups(records, assignment):
    """Assign only caller-reviewed template/family groups; reject cross-split overlap."""
    groups = {}
    output = []
    for row in records:
        family, template, seed = row.get('tool_family'), row.get('template_id'), row.get('seed')
        if not family or not template or seed is None:
            raise ValueError('family, template and seed are required')
        split = assignment.get(family)
        if split not in {'train', 'dev', 'holdout'}:
            raise ValueError('every tool family needs an explicit split')
        for kind, item in [('family', family), ('template', template), ('seed', seed),
                           ('hash', row.get('source_hash'))]:
            if item is None:
                continue
            key = (kind, str(item))
            if key in groups and groups[key] != split:
                raise ValueError('cross-split contamination: ' + kind)
            groups[key] = split
        output.append(dict(row, split=split))
    return output


def prepare_trajectory_sample(source, revision, source_split, indexed_rows):
    """Preserve comparable failed/corrected trajectory candidates without claiming preference validity."""
    counts, seen, output = Counter(), set(), []
    for index, row in indexed_rows:
        counts['examined'] += 1
        key = digest(row)
        if key in seen:
            counts['exact_duplicates'] += 1
            continue
        seen.add(key)
        required = ('task_description', 'initial_environment_state', 'agent_trajectory', 'corrected_trajectory')
        if any(row.get(k) is None for k in required) or not isinstance(row['agent_trajectory'], list) or not isinstance(row['corrected_trajectory'], list):
            counts['missing_trajectory_or_context'] += 1
            continue
        if not row['agent_trajectory'] or not row['corrected_trajectory']:
            counts['empty_trajectory'] += 1
            continue
        output.append({'id': digest([source, revision, source_split, index, key]), 'source':source,
                       'revision':revision, 'source_split':source_split, 'source_row':index,
                       'source_hash':key, 'record_type':'dpo_candidate', 'data':row,
                       'status':'quarantined', 'execution_verified':False,
                       'matching_prompt_state_verified':False, 'license_reviewed':False,
                       'manual_reviewed':False, 'split':None})
        counts['quarantined_candidates'] += 1
    return output, dict(counts)


def audit_conversation(candidate):
    """Flag structural problems and risky recovery; never claim execution success."""
    messages = candidate.get('messages', [])
    errors, warnings, tool_names, pending = [], [], [], {}
    previous_calls = {}
    for index, message in enumerate(messages):
        role = message.get('role')
        if role == 'assistant':
            calls = message.get('tool_calls') or []
            if not isinstance(calls, list):
                errors.append('invalid_tool_calls')
                continue
            for call in calls:
                if not isinstance(call, dict) or not isinstance(call.get('function'), dict):
                    errors.append('invalid_tool_call')
                    continue
                fn = call['function']
                name, args = fn.get('name'), fn.get('arguments')
                if not isinstance(name, str) or not name:
                    errors.append('missing_tool_name')
                    continue
                try:
                    decoded = json.loads(args) if isinstance(args, str) else args
                except (ValueError, TypeError):
                    errors.append('invalid_tool_arguments_json')
                    continue
                if not isinstance(decoded, dict):
                    errors.append('invalid_tool_arguments_type')
                    continue
                tool_names.append(name)
                cid = call.get('id')
                if cid:
                    if cid in pending:
                        errors.append('duplicate_tool_call_id')
                    pending[cid] = name
                key = (name, canonical(decoded))
                if key in previous_calls and re.search(r'send|create|delete|update|transfer|pay|write|book', name, re.I):
                    warnings.append('repeated_side_effect_call')
                previous_calls[key] = index
        elif role == 'tool':
            cid = message.get('tool_call_id')
            if cid:
                if cid not in pending:
                    errors.append('unmatched_tool_result')
                else:
                    del pending[cid]
    if pending:
        warnings.append('unanswered_tool_calls')
    if not tool_names:
        warnings.append('no_tool_call')
    if not any(m.get('role') == 'tool' for m in messages):
        warnings.append('no_tool_result')
    return {'errors': sorted(set(errors)), 'warnings': sorted(set(warnings)),
            'tool_names': sorted(set(tool_names)), 'execution_verified': False}


def audit_preference(candidate):
    """Assess structural comparability; neither branch is assumed correct."""
    row = candidate['data']
    rejected, chosen = row['agent_trajectory'], row['corrected_trajectory']
    prefix = 0
    for left, right in zip(rejected, chosen):
        if canonical(left) != canonical(right):
            break
        prefix += 1
    failure_point = row.get('failure_point')
    flags = []
    if canonical(rejected) == canonical(chosen):
        flags.append('identical_trajectories')
    if type(failure_point) is not int or not 0 <= failure_point <= len(rejected):
        flags.append('failure_point_out_of_range')
    elif failure_point == len(rejected):
        flags.append('failure_point_at_terminal_review')
    if type(failure_point) is int and prefix < failure_point:
        flags.append('divergence_before_failure')
    return {'shared_prefix_steps': prefix, 'failure_point': failure_point,
            'flags': flags, 'same_prompt_and_state_verified': False,
            'chosen_correctness_verified': False, 'execution_verified': False}


def goal_text(candidate):
    if candidate.get('record_type') == 'dpo_candidate':
        return candidate['data'].get('task_description', '')
    return next((m.get('content', '') for m in candidate.get('messages', []) if m.get('role') == 'user'), '')


def near_duplicate_pairs(candidates, threshold=0.85):
    """Conservative lexical near-duplicate flags; not a semantic embedding audit."""
    if not 0 < threshold <= 1:
        raise ValueError('invalid similarity threshold')
    prepared = []
    for row in candidates:
        words = re.findall(r'[a-z0-9]+', goal_text(row).lower())
        if len(words) < 5:
            continue
        shingles = {tuple(words[i:i+3]) for i in range(len(words)-2)}
        prepared.append((row['id'], shingles))
    pairs = []
    for i, (left, a) in enumerate(prepared):
        for right, b in prepared[i+1:]:
            similarity = len(a & b) / len(a | b)
            if similarity >= threshold:
                pairs.append({'first_id':left, 'second_id':right, 'score':round(similarity,4),
                              'method':'goal_word_trigram_jaccard'})
    return pairs


def source_tool_schemas(candidate):
    """Extract public dataset schemas without executing source text."""
    tools = candidate.get('tools')
    if tools is None:
        markers = ('Available tools:', 'Here is a list of functions in JSON format that you can invoke:')
        for m in candidate.get('messages', []):
            if m.get('role') != 'system':
                continue
            text = m.get('content', '')
            marker = next((marker for marker in markers if marker in text), None)
            if marker is not None:
                text = text.split(marker, 1)[1].strip()
                try:
                    tools, _ = json.JSONDecoder().raw_decode(text)
                except (ValueError, TypeError):
                    return None
                break
    if not isinstance(tools, list):
        return None
    result = {}
    for spec in tools:
        if not isinstance(spec, dict):
            return None
        fn = spec.get('function', spec)
        if not isinstance(fn, dict) or not isinstance(fn.get('name'), str) or not isinstance(fn.get('parameters'), dict):
            return None
        if fn['name'] in result:
            return None
        result[fn['name']] = fn['parameters']
    return result


def _has_schema_reference(value):
    if isinstance(value, dict):
        return any(k in {'$ref', '$dynamicRef'} or _has_schema_reference(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_schema_reference(v) for v in value)
    return False


def normalize_schema_types(value):
    """Normalize common source aliases; leave other constraints untouched."""
    aliases = {'dict':'object', 'int':'integer', 'float':'number', 'bool':'boolean', 'list':'array', 'str':'string'}
    if isinstance(value, dict):
        return {k: aliases.get(v,v) if k == 'type' and isinstance(v,str) else normalize_schema_types(v)
                for k,v in value.items()}
    if isinstance(value, list):
        return [normalize_schema_types(x) for x in value]
    return value


def validate_source_calls(candidate):
    """Validate calls against declared schemas, never contact or execute source tools."""
    import jsonschema
    schemas = source_tool_schemas(candidate)
    if schemas is None:
        return {'status':'no_usable_tool_schema', 'calls_checked':0, 'violations':[]}
    violations, checked = [], 0
    for index, message in enumerate(candidate.get('messages', [])):
        for call in message.get('tool_calls') or []:
            if not isinstance(call, dict) or not isinstance(call.get('function'), dict):
                violations.append({'message_index':index, 'reason':'malformed_call'})
                continue
            fn = call['function']; name = fn.get('name'); args = fn.get('arguments')
            checked += 1
            if name not in schemas:
                violations.append({'message_index':index, 'tool':name, 'reason':'unknown_tool'})
                continue
            try:
                args = json.loads(args) if isinstance(args, str) else args
                schema = normalize_schema_types(schemas[name])
                if _has_schema_reference(schema):
                    violations.append({'message_index':index, 'tool':name, 'reason':'schema_reference_disallowed'})
                    continue
                jsonschema.Draft202012Validator.check_schema(schema)
                issues = list(jsonschema.Draft202012Validator(schema).iter_errors(args))
                if issues:
                    violations.append({'message_index':index, 'tool':name, 'reason':'invalid_arguments'})
            except (ValueError, TypeError, jsonschema.exceptions.SchemaError):
                violations.append({'message_index':index, 'tool':name, 'reason':'invalid_schema_or_json'})
    return {'status':'checked', 'calls_checked':checked, 'violations':violations,
            'note':'Some invalid calls are intentionally present as failure examples; no tool was executed.'}


def training_gate(candidate):
    """Fail closed unless each required review and execution check is explicit."""
    reasons = []
    if candidate.get('known_quality_rejection'):
        reasons.append('known_quality_rejection')
    for key in ('execution_verified', 'license_reviewed', 'manual_reviewed'):
        if candidate.get(key) is not True:
            reasons.append(key + '_missing')
    if candidate.get('split') not in {'train', 'dev'}:
        reasons.append('split_missing_or_not_train_dev')
    audit = candidate.get('structural_audit') or {}
    if audit.get('errors') or audit.get('flags') or 'repeated_side_effect_call' in audit.get('warnings', []):
        reasons.append('structural_review_required')
    if candidate.get('record_type') == 'dpo_candidate' and candidate.get('matching_prompt_state_verified') is not True:
        reasons.append('matching_state_unverified')
    return {'eligible': not reasons, 'reasons': reasons}


def safe_arithmetic(expression):
    """Exact, bounded arithmetic parser: no eval, names, calls, exponentiation or I/O."""
    import ast
    from fractions import Fraction
    if not isinstance(expression, str) or not expression or len(expression) > 128:
        raise ValueError('invalid expression')
    try:
        root = ast.parse(expression, mode='eval')
    except (SyntaxError, ValueError) as exc:
        raise ValueError('invalid expression') from exc
    if len(list(ast.walk(root))) > 40:
        raise ValueError('expression too complex')
    def visit(node, depth=0):
        if depth > 12:
            raise ValueError('expression too deep')
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not isinstance(node.value, int):
                raise ValueError('only integer literals supported')
            value = Fraction(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            child = visit(node.operand, depth+1)
            value = child if isinstance(node.op, ast.UAdd) else -child
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = visit(node.left, depth+1), visit(node.right, depth+1)
            if isinstance(node.op, ast.Add): value = left + right
            elif isinstance(node.op, ast.Sub): value = left - right
            elif isinstance(node.op, ast.Mult): value = left * right
            else:
                if right == 0: raise ValueError('division by zero')
                value = left / right
        else:
            raise ValueError('unsupported arithmetic')
        if abs(value.numerator) > 10**12 or value.denominator > 10**12:
            raise ValueError('arithmetic limit exceeded')
        return value
    return visit(root.body)


def replay_calculator(candidate):
    """Independently recompute supported recorded calculator results, never execute source code."""
    from fractions import Fraction
    matches, mismatches, unsupported = [], [], []
    messages = candidate.get('messages', [])
    for i, message in enumerate(messages):
        calls = message.get('tool_calls') or []
        for call in calls:
            fn = call.get('function', {}) if isinstance(call, dict) else {}
            if fn.get('name') != 'calculate':
                continue
            details = {'message_index': i}
            try:
                args = json.loads(fn.get('arguments')) if isinstance(fn.get('arguments'), str) else fn.get('arguments')
                if not isinstance(args, dict) or set(args) != {'expression'}:
                    raise ValueError('unsupported arguments')
                expected = safe_arithmetic(args['expression'])
                if len(calls) != 1 or i+1 >= len(messages) or messages[i+1].get('role') != 'tool':
                    raise ValueError('ambiguous tool result')
                response = messages[i+1]
                if call.get('id') and response.get('tool_call_id') and call['id'] != response['tool_call_id']:
                    raise ValueError('mismatched tool call id')
                result = json.loads(response.get('content', ''))
                if not isinstance(result, dict) or 'result' not in result:
                    raise ValueError('no numeric result')
                observed = Fraction(str(result['result']))
                if observed == expected:
                    matches.append(details)
                else:
                    mismatches.append(dict(details, reason='numeric_result_mismatch'))
            except (TypeError, ValueError, KeyError, ZeroDivisionError, OverflowError):
                unsupported.append(details)
    return {'supported_results_matched': len(matches), 'numeric_result_mismatches': len(mismatches),
            'unsupported_calls': len(unsupported), 'mismatches': mismatches,
            'scope':'isolated arithmetic result only; not complete trajectory or answer validation'}


def overlap_components(candidates, *pair_sets):
    """Group linked candidates transitively to prevent flagged pairs crossing splits."""
    ids = [candidate['id'] for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate candidate ids')
    parent = {item: item for item in ids}
    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item
    for pairs in pair_sets:
        for pair in pairs:
            first, second = pair['first_id'], pair['second_id']
            if first not in parent or second not in parent:
                raise ValueError('pair references unknown candidate')
            a, b = find(first), find(second)
            if a != b:
                parent[max(a,b)] = min(a,b)
    groups = {}
    for item in ids:
        groups.setdefault(find(item), []).append(item)
    return [sorted(group) for group in sorted(groups.values(), key=min)]


def identical_message_flags(candidates):
    """Flag identical messages, retaining source and tool-context distinctions."""
    seen, flags = {}, []
    for item in candidates:
        if 'messages' in item:
            message_key = digest(item['messages'])
            context = {'messages':item['messages'], 'tools':item.get('tools')}
        else:
            message_key = digest(item.get('data'))
            context = {'data':item.get('data')}
        for original, original_context in seen.get(message_key, []):
            flags.append({'first_id':original['id'], 'duplicate_id':item['id'],
                          'same_source':original.get('source') == item.get('source'),
                          'full_context_equal':canonical(context) == canonical(original_context),
                          'status':'requires_review_no_automatic_deletion'})
        seen.setdefault(message_key, []).append((item, context))
    return flags


def merge_supplemental_components(main_components, supplemental_ids, goal_groups, links):
    """Link provisional main groups, supplemental goals and cross-source flags."""
    main_ids = [item for group in main_components for item in group]
    ids = main_ids + list(supplemental_ids)
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate candidate ids')
    if any(not group for group in main_components):
        raise ValueError('empty main component')
    supplemental_set = set(supplemental_ids)
    flat_goals = [item for group in goal_groups for item in group]
    if len(flat_goals) != len(supplemental_set) or set(flat_goals) != supplemental_set:
        raise ValueError('goal groups must partition supplemental candidates')
    edges = []
    for group in list(main_components) + list(goal_groups):
        edges.extend({'first_id':group[0], 'second_id':item} for item in group[1:])
    for link in links:
        if link['supplemental_id'] not in supplemental_set or link['candidate_id'] not in main_ids:
            raise ValueError('cross-source link references unknown candidate')
        edges.append({'first_id':link['supplemental_id'], 'second_id':link['candidate_id']})
    return overlap_components([{'id':item} for item in ids], edges)


def component_split_conflicts(components, assigned_splits):
    """Find connected components containing incompatible provisional splits."""
    flat = [item for component in components for item in component]
    if len(flat) != len(set(flat)) or not set(assigned_splits).issubset(set(flat)):
        raise ValueError('invalid component partition or missing split assignment')
    conflicts = []
    for group in components:
        splits = sorted({assigned_splits[item] for item in group if item in assigned_splits})
        if len(splits) > 1:
            conflicts.append({'component_size':len(group), 'simulator_splits':splits,
                              'simulator_count':sum(item in assigned_splits for item in group)})
    return conflicts


def balanced_component_proposal(components, simulator_ids):
    """Find a small deterministic diagnostic allocation without splitting components.

    Requires a simulator scenario in each split; family/rights/human review is
    not implied. Refuses large component counts rather than silently guessing.
    """
    import itertools
    flat = [item for group in components for item in group]
    if len(flat) != len(set(flat)) or not set(simulator_ids).issubset(set(flat)):
        raise ValueError('invalid component partition')
    if not components or any(not group for group in components):
        raise ValueError('empty components')
    if len(components) > 12:
        return {'status':'blocked_too_many_components', 'component_count':len(components)}
    sim = set(simulator_ids)
    sizes = [len(group) for group in components]
    has_sim = [bool(set(group) & sim) for group in components]
    targets = (0.8*len(flat), 0.1*len(flat), 0.1*len(flat))
    best = None
    for allocation in itertools.product(range(3), repeat=len(components)):
        seen = {allocation[i] for i, present in enumerate(has_sim) if present}
        if seen != {0,1,2}:
            continue
        counts = [sum(size for size, split in zip(sizes, allocation) if split == k) for k in range(3)]
        score = sum(abs(counts[k] - targets[k]) for k in range(3))
        rank = (score, abs(counts[1]-counts[2]), allocation)
        if best is None or rank < best[0]:
            best = (rank, counts, allocation)
    if best is None:
        return {'status':'blocked_simulator_coverage', 'component_count':len(components)}
    names = ('train','dev','holdout')
    return {'status':'provisional_unreviewed',
            'counts':dict(zip(names,best[1])),
            'assignments':{item:names[best[2][i]] for i, group in enumerate(components) for item in group},
            'note':'Candidate allocation only; simulator labels may change and no training approval is implied.'}


def validate_unified_proposal(components, assignments, scenarios):
    """Check a proposed component split and simulator family/template/seed isolation."""
    ids = [item for group in components for item in group]
    if len(ids) != len(set(ids)) or set(ids) != set(assignments):
        raise ValueError('incomplete or duplicate component assignments')
    if any(split not in {'train','dev','holdout'} for split in assignments.values()):
        raise ValueError('invalid proposed split')
    if component_split_conflicts(components, assignments):
        raise ValueError('component spans splits')
    seen = {field:{} for field in ('tool_family','template_id','seed')}
    for row in scenarios:
        scenario_id = 'simulator:' + row['scenario_id']
        if scenario_id not in assignments:
            raise ValueError('missing simulator scenario')
        for field in seen:
            if field not in row or row[field] is None:
                raise ValueError('missing simulator isolation identifier')
            seen[field].setdefault(row[field], set()).add(assignments[scenario_id])
    if any(len(splits) != 1 for values in seen.values() for splits in values.values()):
        raise ValueError('simulator family, template or seed spans splits')
    return {'status':'passed_provisional', 'records':len(ids), 'simulator_scenarios':len(scenarios),
            'scope':'Known component edges and scenario identifiers only; does not approve data or model behavior.'}


def replay_recorded_conversation(candidate):
    """Replay recorded calls/results as inert data; not independent correctness verification."""
    events, pending, unmatched = [], {}, []
    for index, message in enumerate(candidate.get('messages', [])):
        if message.get('role') == 'assistant':
            for call in message.get('tool_calls') or []:
                if not isinstance(call, dict) or not isinstance(call.get('function'), dict):
                    unmatched.append({'message_index': index, 'reason': 'malformed_call'})
                    continue
                call_id = call.get('id')
                if not isinstance(call_id, str) or not call_id or call_id in pending:
                    unmatched.append({'message_index': index, 'reason': 'missing_or_duplicate_call_id'})
                    continue
                pending[call_id] = call['function'].get('name')
                events.append({'kind':'call', 'id':call_id, 'function':call['function']})
        elif message.get('role') == 'tool':
            call_id = message.get('tool_call_id')
            if call_id not in pending:
                unmatched.append({'message_index':index, 'reason':'unmatched_response'})
                continue
            events.append({'kind':'result', 'id':call_id, 'tool':pending.pop(call_id),
                           'content':message.get('content', '')})
    if pending:
        unmatched.append({'reason':'missing_tool_response', 'count':len(pending)})
    encoded = canonical(events)
    return {'recorded_replay_hash':hashlib.sha256(encoded.encode('utf-8')).hexdigest(),
            'calls_recorded':sum(event['kind']=='call' for event in events),
            'results_recorded':sum(event['kind']=='result' for event in events),
            'issues':unmatched, 'independent_execution_verified':False,
            'scope':'recorded responses replayed as untrusted data; not independent tool execution'}


def proposed_families(candidate):
    """Conservative tool-name families for preliminary leakage analysis, not approval."""
    if candidate.get('record_type') == 'dpo_candidate':
        raw = candidate.get('data', {}).get('available_tools', [])
        names = [x if isinstance(x, str) else x.get('name', '') for x in raw if isinstance(x, (str, dict))]
    else:
        schemas = source_tool_schemas(candidate)
        if schemas is None:
            return None
        names = list(schemas)
    families = set()
    groups = [
        ('email', r'email|mail|inbox'), ('calendar', r'calendar|event|appointment|schedule'),
        ('files', r'file|document|folder|directory|list_dir|read_doc|write_doc'),
        ('financial', r'pay|invoice|billing|transaction|stock|fund|account_balance'),
        ('database', r'database|query_db|sql|table|record'),
        # A search verb alone does not identify the web: search_music,
        # search_flights and lookup_person access different tool domains.
        ('web_search', r'(^search$|web|browse|internet)'),
        ('weather', r'weather|temperature|forecast'), ('calculator', r'calculat|arithmetic|math'),
        ('shell', r'bash|shell|terminal|execute|command'), ('travel', r'flight|hotel|shipment|reroute'),
        ('ticketing', r'ticket'), ('testing', r'^run_tests$'),
        ('delegation', r'^agent$|delegat'), ('confirmation', r'^confirm_action$'),
    ]
    # Narrow aliases checked against the source's tool names and, where supplied,
    # argument schemas. These are provisional families, not quality approval.
    aliases = {
        'lookup_person':'people', 'lookup_customer':'customers',
        'save_draft':'email', 'get_market_summary':'financial',
        'find_restaurants':'restaurants', 'get_restaurant_details':'restaurants',
        'detect_language':'translation', 'translate_text':'translation',
        'play_song':'music', 'search_music':'music',
        'fetch_paper_metadata':'research', 'summarize_paper':'research',
        'search_papers':'research', 'save_to_library':'research',
        'search_product':'shopping', 'place_order':'shopping',
        'assign_task':'task_management', 'get_task':'task_management',
        'update_task_status':'task_management', 'notify_team':'task_management',
        'notify_driver':'travel', 'update_eta':'travel',
        'apply_patch':'software_development', 'search_codebase':'software_development',
        'open_pull_request':'software_development',
    }
    for name in names:
        n = str(name).lower()
        matches = [family for family, pattern in groups if re.search(pattern, n)]
        if n in aliases:
            matches.append(aliases[n])
        families.update(matches or ['unclassified:' + n])
    return sorted(families)


def supplemental_tool_families(calls):
    """Infer tool families from supplemental calls; unknowns stay visible."""
    names = []
    for call in calls:
        name = call.get('name')
        if not isinstance(name, str) or not name:
            names.append('unknown_tool')
            continue
        if name == 'report_result':
            continue
        if name == 'mcp':
            args = call.get('args', call.get('arguments'))
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                args = None
            server = args.get('server') if isinstance(args, dict) else None
            names.append('mcp_' + server if isinstance(server, str) and server else 'unknown_mcp_server')
        else:
            names.append(name)
    return proposed_families({'record_type':'dpo_candidate', 'data':{'available_tools':names}})


def proposed_split_components(candidates, overlap_groups):
    """Combine similarity edges and inferred available tool families into inseparable groups.

    Outputs only a diagnostic: inferred families require review before final splitting.
    Unresolved candidates remain quarantined and cannot be assigned automatically.
    """
    by_id = {x['id']: x for x in candidates}
    if len(by_id) != len(candidates):
        raise ValueError('duplicate ids')
    edges = []
    for group in overlap_groups:
        for item in group[1:]:
            edges.append({'first_id':group[0], 'second_id':item})
    owners, unresolved = {}, []
    for item in candidates:
        # AgentFailureBench documents one canonical template per domain; treat
        # each domain as a single template for conservative isolation.
        if item.get('source') == 'fahadhafeezofficial/agent-failure-bench':
            domain = item.get('data', {}).get('domain')
            if domain:
                template_key = 'benchmark-domain-template:' + str(domain)
                if template_key in owners:
                    edges.append({'first_id':owners[template_key], 'second_id':item['id']})
                else:
                    owners[template_key] = item['id']
        families = proposed_families(item)
        if families is None or not families:
            unresolved.append(item['id'])
            continue
        if any(family.startswith('unclassified:') for family in families):
            unresolved.append(item['id'])
        for family in families:
            if family in owners:
                edges.append({'first_id':owners[family], 'second_id':item['id']})
            else:
                owners[family] = item['id']
    groups = overlap_components(candidates, edges)
    return {'components':groups, 'component_sizes':sorted((len(g) for g in groups),reverse=True),
            'unresolved_family_ids':sorted(unresolved),
            'note':'Provisional inferred families, known benchmark domain templates and duplicate links; not a sealed split.'}


def propose_component_splits(candidates, components):
    """Propose allocation of whole inferred components; never change training eligibility."""
    ids = {row['id'] for row in candidates}
    flat = [item for group in components for item in group]
    if len(flat) != len(ids) or set(flat) != ids:
        raise ValueError('components must partition candidates exactly once')
    if not ids:
        return {'assignments':{}, 'counts':{'train':0,'dev':0,'holdout':0}, 'status':'provisional'}
    targets = {'train':0.8*len(ids), 'dev':0.1*len(ids), 'holdout':0.1*len(ids)}
    counts = {'train':0, 'dev':0, 'holdout':0}
    assignments = {}
    for group in sorted(components,key=lambda g:(-len(g), min(g))):
        split = min(counts, key=lambda k:counts[k] / targets[k])
        for item in group:
            assignments[item] = split
        counts[split] += len(group)
    return {'assignments':assignments, 'counts':counts, 'status':'provisional',
            'note':'Unreviewed tool-family inference; quarantine maintained, not a sealed holdout.'}


def validate_split_proposal(candidates, assignments, *pair_sets):
    """Reject missing assignments, flagged overlap across splits, or inferred family leakage."""
    ids = {row['id'] for row in candidates}
    if set(assignments) != ids or any(s not in {'train','dev','holdout'} for s in assignments.values()):
        raise ValueError('split assignment is incomplete or invalid')
    family_splits = {}
    for row in candidates:
        families = proposed_families(row)
        if not families:
            raise ValueError('tool family unknown')
        for family in families:
            family_splits.setdefault(family,set()).add(assignments[row['id']])
        if row.get('source') == 'fahadhafeezofficial/agent-failure-bench':
            domain = row.get('data', {}).get('domain')
            if domain:
                family_splits.setdefault('benchmark-domain-template:' + str(domain),set()).add(assignments[row['id']])
    leaks = sorted(f for f,v in family_splits.items() if len(v)>1)
    if leaks:
        raise ValueError('tool family crosses split: ' + ', '.join(leaks))
    checked = 0
    for pairs in pair_sets:
        for pair in pairs:
            a,b=pair['first_id'],pair['second_id']
            if a not in ids or b not in ids or assignments[a] != assignments[b]:
                raise ValueError('flagged duplicate crosses split or references unknown id')
            checked += 1
    return {'status':'passed', 'candidate_count':len(ids), 'inferred_family_count':len(family_splits),
            'overlap_edges_checked':checked,
            'scope':'provisional inferred families and known flags only; does not seal the holdout'}


def adjudicate_overlap(candidates, pairs):
    """Mechanically classify high-similarity pairs without dropping related scenarios."""
    indexed = {candidate['id']:candidate for candidate in candidates}
    if len(indexed) != len(candidates):
        raise ValueError('duplicate candidate ids')
    results=[]
    for pair in pairs:
        left, right = indexed[pair['first_id']], indexed[pair['second_id']]
        if 'messages' in left and 'messages' in right:
            same_payload = (canonical(left['messages']) == canonical(right['messages'])
                            and canonical(left.get('tools')) == canonical(right.get('tools')))
        elif 'data' in left and 'data' in right:
            same_payload = canonical(left['data']) == canonical(right['data'])
        else:
            same_payload = False
        same_goal = ' '.join(goal_text(left).casefold().split()) == ' '.join(goal_text(right).casefold().split())
        if same_payload:
            status = 'same_observed_payload_review_provenance'
        elif same_goal:
            status = 'same_goal_different_trajectory_keep_grouped'
        else:
            status = 'similar_goal_manual_review'
        results.append({'first_id':pair['first_id'], 'second_id':pair['second_id'],
                        'score':pair.get('score'), 'classification':status,
                        'drop_automatically':False})
    return results


def parse_toolace_calls(text, allowed_names=None):
    """Parse ToolACE's bracketed call notation without executing source text."""
    import ast
    if not isinstance(text,str) or len(text)>10000:
        raise ValueError('invalid or oversized call text')
    s=text.strip()
    if len(s)<2 or s[0]!='[' or s[-1]!=']':
        raise ValueError('not a call list')
    s=s[1:-1]; pos=0; calls=[]
    while pos < len(s):
        while pos<len(s) and s[pos].isspace():pos+=1
        if allowed_names is not None:
            names = [name for name in allowed_names if isinstance(name,str) and s.startswith(name,pos)
                     and pos+len(name)<len(s) and s[pos+len(name)]=='(']
            if not names:
                raise ValueError('unknown function name')
            name = max(names,key=len)
            pos += len(name)
        else:
            start=pos
            while pos<len(s) and s[pos] not in '(),[]\n\r':pos+=1
            name=s[start:pos].strip()
        if not name or pos>=len(s) or s[pos]!='(':
            raise ValueError('invalid function name')
        pos+=1; start=pos; depth=1; quote=None; escape=False
        while pos<len(s) and depth:
            ch=s[pos]
            if quote:
                if escape:escape=False
                elif ch=='\\':escape=True
                elif ch==quote:quote=None
            elif ch in "'\"":quote=ch
            elif ch=='(':depth+=1
            elif ch==')':depth-=1
            pos+=1
        if depth or quote:
            raise ValueError('unclosed call')
        argtext=s[start:pos-1]
        # Rewrite keyword argument names such as 'from' without touching strings.
        import io, keyword, tokenize
        replacements = {}
        try:
            tokens=list(tokenize.generate_tokens(io.StringIO(argtext).readline))
            rewritten=[]; index=0
            while index < len(tokens):
                token=tokens[index]
                if (token.string == '$' and index+2 < len(tokens) and tokens[index+1].type == tokenize.NAME
                        and tokens[index+2].string == '='):
                    original='$'+tokens[index+1].string
                    name_token='__agentforge_dollar_'+tokens[index+1].string
                    if name_token in argtext: raise ValueError('reserved placeholder collision')
                    replacements[name_token]=original
                    rewritten.append((tokenize.NAME,name_token)); index+=2; continue
                if (token.type == tokenize.NAME and keyword.iskeyword(token.string)
                        and index+1<len(tokens) and tokens[index+1].string == '='):
                    name_token='__agentforge_keyword_'+token.string
                    if name_token in argtext: raise ValueError('reserved placeholder collision')
                    replacements[name_token]=token.string
                    rewritten.append((tokenize.NAME,name_token))
                else:
                    rewritten.append((token.type,token.string))
                index+=1
            argtext=tokenize.untokenize(rewritten)
            node=ast.parse('f('+argtext+')',mode='eval')
        except (SyntaxError,ValueError,tokenize.TokenError,IndentationError) as exc:
            raise ValueError('invalid arguments') from exc
        if len(list(ast.walk(node)))>300 or not isinstance(node.body,ast.Call) or node.body.args:
            raise ValueError('unsupported arguments')
        args={}
        for keyword in node.body.keywords:
            actual_key = replacements.get(keyword.arg, keyword.arg)
            if actual_key is None or actual_key in args:
                raise ValueError('invalid keyword')
            try:args[actual_key]=ast.literal_eval(keyword.value)
            except (ValueError,TypeError,SyntaxError,MemoryError,RecursionError) as exc:
                raise ValueError('non-literal argument') from exc
        def is_json(value):
            if value is None or type(value) in (bool, int, float, str):
                return True
            if isinstance(value,list):
                return all(is_json(item) for item in value)
            if isinstance(value,dict):
                return all(isinstance(k,str) and is_json(v) for k,v in value.items())
            return False
        if not is_json(args):
            raise ValueError('arguments must be JSON values')
        try: json.dumps(args, allow_nan=False)
        except (TypeError,ValueError,RecursionError) as exc:
            raise ValueError('arguments must be finite JSON values') from exc
        calls.append({'name':name,'arguments':args})
        while pos<len(s) and s[pos].isspace():pos+=1
        if pos<len(s):
            if s[pos]!=',':raise ValueError('missing separator')
            pos+=1
            if not s[pos:].strip():raise ValueError('trailing separator')
    if not calls:raise ValueError('empty call list')
    return calls


def audit_toolace_calls(candidate):
    """Parse and schema-check ToolACE calls; leave unsupported examples quarantined."""
    import jsonschema
    schemas=source_tool_schemas(candidate)
    if schemas is None:
        return {'status':'no_usable_tool_schema','messages_parsed':0,'calls_checked':0,'issues':[]}
    issues=[]; parsed=checked=0
    for index,message in enumerate(candidate.get('messages', [])):
        text=message.get('content','').strip()
        if message.get('role')!='assistant' or not text.startswith('['):continue
        try: calls=parse_toolace_calls(text, allowed_names=schemas)
        except ValueError:
            issues.append({'message_index':index,'reason':'unsupported_call_notation'})
            continue
        parsed+=1
        for call in calls:
            checked+=1;name=call['name']
            if name not in schemas:
                issues.append({'message_index':index,'tool':name,'reason':'unknown_tool'})
                continue
            schema=normalize_schema_types(schemas[name])
            if _has_schema_reference(schema):
                issues.append({'message_index':index,'tool':name,'reason':'schema_reference_disallowed'})
                continue
            try:
                jsonschema.Draft202012Validator.check_schema(schema)
                if list(jsonschema.Draft202012Validator(schema).iter_errors(call['arguments'])):
                    issues.append({'message_index':index,'tool':name,'reason':'invalid_arguments'})
            except (ValueError,TypeError,jsonschema.exceptions.SchemaError):
                issues.append({'message_index':index,'tool':name,'reason':'invalid_schema'})
    return {'status':'checked','messages_parsed':parsed,'calls_checked':checked,'issues':issues,
            'execution_verified':False,'note':'Parsed literals only; no source calls were executed.'}
