"""Exact overlap checks for selected holdout and staged pilot records.

This is not semantic deduplication, source-rights review, or final approval.
"""
import re
import unicodedata

TOOL_FIELDS=('write_tool','status_tool','read_tool','verify_tool','reserve_tool',
             'reserve_status_tool','commit_tool','commit_status_tool')
ID_FIELDS=('id','candidate_id','scenario_id')


def normalize(text):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text)).strip().casefold()


def extract_record(record):
    """Extract structured IDs, named functions and user messages recursively."""
    ids=set();names=set();goals=set()
    def walk(node):
        if isinstance(node,dict):
            for field in ID_FIELDS:
                if isinstance(node.get(field),str) and node[field].strip():ids.add(normalize(node[field]))
            fn=node.get('function')
            if isinstance(fn,dict) and isinstance(fn.get('name'),str):names.add(normalize(fn['name']))
            if node.get('type')=='tool' and isinstance(node.get('name'),str):names.add(normalize(node['name']))
            if node.get('role')=='user' and isinstance(node.get('content'),str) and node['content'].strip():
                goals.add(normalize(node['content']))
            for value in node.values():walk(value)
        elif isinstance(node,list):
            for value in node:walk(value)
    walk(record)
    return ids,names,goals


def audit_exact(selection,pilot_sources):
    """Report aggregate matches without exposing holdout records or IDs."""
    if not isinstance(selection,list) or not selection or not isinstance(pilot_sources,dict) or not pilot_sources:
        raise ValueError('selection and pilot sources required')
    held_ids=set();held_names=set();held_goals=set()
    for entry in selection:
        if not isinstance(entry,dict) or not isinstance(entry.get('case'),dict):raise ValueError('invalid selected case')
        case=entry['case']
        if (not isinstance(case.get('id'),str) or not case['id'].strip()
            or not isinstance(case.get('goal'),str) or not case['goal'].strip()):raise ValueError('missing case ID or goal')
        case_id=normalize(case['id'])
        if not case_id or case_id in held_ids:raise ValueError('duplicate or empty holdout case ID')
        held_ids.add(case_id);held_goals.add(normalize(case['goal']))
        names=[normalize(case[key]) for key in TOOL_FIELDS if isinstance(case.get(key),str) and case[key].strip()]
        if not names:raise ValueError('missing holdout tool names')
        held_names.update(names)
    reports={}
    for name,records in pilot_sources.items():
        if not isinstance(name,str) or not isinstance(records,list) or not records:raise ValueError('invalid pilot source')
        matched={'id':0,'tool_name':0,'goal':0};without_goal=0;without_tool=0
        for record in records:
            if not isinstance(record,dict):raise ValueError('invalid pilot record')
            ids,names,goals=extract_record(record)
            without_goal+=not bool(goals);without_tool+=not bool(names)
            matched['id']+=bool(held_ids & ids);matched['tool_name']+=bool(held_names & names);matched['goal']+=bool(held_goals & goals)
        reports[name]={'records':len(records),'records_without_user_goal':without_goal,
                       'records_without_tool_names':without_tool,'matched_records':matched}
    total=sum(sum(report['matched_records'].values()) for report in reports.values())
    missing=sum(report['records_without_user_goal']+report['records_without_tool_names'] for report in reports.values())
    return {'status':'exact_checks_passed' if not total and not missing else 'review_required',
            'holdout_cases':len(selection),'holdout_tool_names':len(held_names),'sources':reports,
            'limitations':['exact matching only; paraphrases, related tasks and schema semantics are not assessed',
                           'only listed pilot exports are covered; future training sources require re-audit',
                           'this does not approve data, establish blind access or seal the holdout']}
