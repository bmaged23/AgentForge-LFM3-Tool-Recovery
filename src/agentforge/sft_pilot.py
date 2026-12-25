"""Build a conservative, non-training SFT pilot preview from audited candidates."""
import copy
import json
import re
from .sft_quality import audit_arithmetic_sft
from .sft_simulator import replay_simulator_sft

_SOURCE='igidn/tool-failure-recovery'
_REVISION='b0eaebd87dec5771adf333d616ee20984ab3cc7d'
_THINK=re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)


def _public_messages(row):
    messages=copy.deepcopy(row['messages'])
    if not messages or messages[0].get('role')!='system':
        raise ValueError('missing source system message')
    system=messages[0].get('content','')
    marker='\nAvailable tools:\n'
    if system.count(marker)!=1:
        raise ValueError('unsupported source tool schema container')
    prefix, encoded=system.split(marker,1)
    tools, _=json.JSONDecoder().raw_decode(encoded)
    if not isinstance(tools,list) or not tools or any(not isinstance(t,dict) or t.get('type')!='function' or not isinstance(t.get('function'),dict) for t in tools):
        raise ValueError('invalid source tool schema')
    # The source's tool-call syntax instruction conflicts with the LFM3 chat
    # template. Preserve the source system instruction and provide parsed schemas.
    messages[0]['content']=prefix
    for i,message in enumerate(messages):
        if message.get('role') not in ('system','user','assistant','tool'):
            raise ValueError('unexpected source role')
        content=message.get('content')
        if not isinstance(content,str):
            raise ValueError('unsupported content')
        if message['role']=='assistant':
            content=_THINK.sub('',content).strip()
            if re.search(r'</?think>',content,re.IGNORECASE):
                raise ValueError('unbalanced reasoning tags')
            message['content']=content
        for call in message.get('tool_calls') or []:
            fn=call.get('function') if isinstance(call,dict) else None
            if not isinstance(fn,dict) or fn.get('name')!='calculate':
                raise ValueError('unsupported tool call')
            args=fn.get('arguments')
            if isinstance(args,str):
                args=json.loads(args)
            if not isinstance(args,dict):
                raise ValueError('tool arguments must be an object')
            fn['arguments']=args
        message.pop('trainable_target',None)
        message.pop('target_if_approved',None)
    if messages[-1].get('role')!='assistant' or not messages[-1].get('content'):
        raise ValueError('missing final assistant response')
    # Failed source actions remain context and are never prediction targets.
    mask=[i == len(messages)-1 for i in range(len(messages))]
    return messages,tools,mask


def build_sft_pilot(simulator_rows, public_rows, assignments, simulator_manifest, excluded_ids=()):
    """Construct train/dev previews; no holdout, tool-target loss, or approvals.

    Only passed replay simulator demonstrations and independently checked,
    schema-clean harness-synthetic calculator examples are eligible. Returned
    records carry no private simulator scenario or evaluator answer outside the
    actual conversation. All masks are proposed; training remains unauthorized.
    """
    if not isinstance(assignments,dict):
        raise ValueError('missing unified assignments')
    excluded=set(excluded_ids)
    manifests={}
    for row in simulator_manifest:
        sid=row.get('scenario_id')
        if not sid or sid in manifests or row.get('sft_candidate_id')!='sft-simulator:'+sid:
            raise ValueError('invalid simulator manifest')
        split=row.get('proposed_split')
        if split not in ('train','dev','holdout') or assignments.get('simulator:'+sid)!=split:
            raise ValueError('simulator split mismatch')
        manifests[sid]=row
    selected={'train':[],'dev':[]}; seen=set()
    for row in simulator_rows:
        sid=row.get('scenario_id'); cid=row.get('candidate_id')
        if not sid or cid!='sft-simulator:'+sid or cid in seen or sid not in manifests:
            raise ValueError('unknown or duplicate simulator candidate')
        seen.add(cid)
        split=manifests[sid]['proposed_split']
        if split=='holdout' or cid in excluded:
            continue
        if not replay_simulator_sft(row)['passed']:
            raise ValueError('simulator SFT replay failed')
        messages=copy.deepcopy(row['messages'])
        mask=[]
        for msg in messages:
            if msg.get('trainable_target') is not False or msg.get('target_if_approved') != (msg.get('role')=='assistant'):
                raise ValueError('invalid quarantined loss target')
            mask.append(msg.pop('target_if_approved'))
            msg.pop('trainable_target')
        if not any(mask) or any(mask[i] and m['role']!='assistant' for i,m in enumerate(messages)):
            raise ValueError('unsafe simulator loss mask')
        selected[split].append({'id':cid,'source':'agentforge-simulator', 'scenario_id':sid,
            'messages':messages,'tools':copy.deepcopy(row['tools']),'assistant_loss_mask':mask,
            'status':'pilot_preview_not_training_ready','training_approved':False})
    if len(seen)!=len(manifests):
        raise ValueError('missing simulator candidate')
    # Check all assigned public arithmetic records, including excluded sources
    # and holdout, before choosing an individual training example.
    observed_task_splits={}
    for row in public_rows:
        split=assignments.get(row.get('id'))
        if split not in ('train','dev','holdout'):
            continue
        audit=audit_arithmetic_sft(row)
        if audit['status']=='arithmetic_prefilter_passed':
            observed_task_splits.setdefault(audit['distinct_task_key'],set()).add(split)
    # Deduplicate calculator tasks conservatively: one example per expression.
    eligible=[]
    for row in public_rows:
        cid=row.get('id'); split=assignments.get(cid)
        if (row.get('source')!=_SOURCE or row.get('revision')!=_REVISION or
            row.get('source_subcategory')!='harness-synthetic' or cid in excluded or split not in ('train','dev')):
            continue
        audit=audit_arithmetic_sft(row)
        structure=row.get('structural_audit') or {}
        schema=row.get('schema_audit') or {}
        if (audit['status']!='arithmetic_prefilter_passed' or schema.get('status')!='checked' or
            schema.get('violations') or structure.get('errors') or structure.get('warnings') or
            row.get('known_quality_rejection') or (row.get('recorded_replay') or {}).get('issues')):
            continue
        eligible.append((audit['distinct_task_key'],cid,split,row))
    task_splits={}
    for task,_,split,_ in eligible:
        task_splits.setdefault(task,set()).add(split)
    if any(len(observed_task_splits.get(task,()))>1 for task in task_splits):
        raise ValueError('arithmetic task crosses splits')
    used=set()
    for task,cid,split,row in sorted(eligible,key=lambda x:(x[0],x[1])):
        if task in used:
            continue
        try:
            messages,tools,mask=_public_messages(row)
        except (ValueError,KeyError,TypeError,json.JSONDecodeError):
            continue
        selected[split].append({'id':cid,'source':_SOURCE,'source_revision':_REVISION,
            'source_subcategory':'harness-synthetic','task_key':task,'messages':messages,'tools':tools,
            'assistant_loss_mask':mask,'status':'pilot_preview_not_training_ready','training_approved':False,
            'transform':'strip assistant think tags; normalize tool args; only final assistant answer targeted'})
        used.add(task)
    return {'records':selected,'summary':{'status':'pilot_preview_not_training_ready',
        'counts':{split:len(rows) for split,rows in selected.items()},
        'source_counts':{split:{source:sum(x['source']==source for x in rows)
            for source in sorted({x['source'] for x in rows})} for split,rows in selected.items()},
        'arithmetic_unique_tasks':len(used),'holdout_exported':0,'training_approved':False,
        'note':'Assistant-review waiver does not satisfy baseline, final holdout, source-rights or deployment gates.'}}
