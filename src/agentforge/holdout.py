"""Integrity and exact-overlap gates for a future final holdout.

This is a manifest, not encryption or evidence of semantic independence.
"""
import hashlib
import json
import re


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _goal(text):
    return re.sub(r'\s+', ' ', text).strip().casefold()


def seal(holdout, development, config):
    """Check exact ID/family/template/goal isolation and bind contents + config.

    Each case needs id, tool_family, template_id, goal, and fault_type. This
    exact-match gate cannot detect paraphrases or prove a holdout was unseen.
    """
    if not isinstance(holdout, list) or not holdout or not isinstance(development, list) or not development:
        raise ValueError('nonempty holdout and development records required')
    if not isinstance(config, dict) or not config:
        raise ValueError('evaluation configuration required')
    required = ('id', 'tool_family', 'template_id', 'goal', 'fault_type')
    for record in holdout + development:
        if not isinstance(record, dict) or any(not isinstance(record.get(k), str) or not record[k].strip() for k in required):
            raise ValueError('each record needs nonempty identity and coverage fields')
    for label, rows in (('holdout', holdout), ('development', development)):
        ids = [r['id'] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f'duplicate {label} IDs')
    for field in ('id', 'tool_family', 'template_id', 'goal'):
        normalize = _goal if field == 'goal' else lambda s: s.casefold().strip()
        if {normalize(r[field]) for r in holdout} & {normalize(r[field]) for r in development}:
            raise ValueError(f'{field} overlap across splits')
    return {'version':1, 'status':'integrity_manifest_only', 'holdout_count':len(holdout),
            'holdout_sha256':_digest(holdout), 'development_sha256':_digest(development),
            'config_sha256':_digest(config), 'fault_types':sorted({r['fault_type'] for r in holdout}),
            'limitations':['exact matching only; semantic isolation and data quality require independent review',
                           'hashes do not hide holdout contents or prove prior access did not occur']}


def verify(manifest, holdout, development, config):
    """Fail if the bound records or evaluation settings were changed."""
    if seal(holdout, development, config) != manifest:
        raise ValueError('holdout manifest mismatch')
    return True
