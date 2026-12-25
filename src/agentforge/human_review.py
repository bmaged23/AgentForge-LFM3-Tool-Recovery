"""Validate recorded review decisions without inventing human approval."""


def validate_human_reviews(queue, decisions):
    """Compare decisions against the exact review queue; do not infer identity.

    A reviewer declaration is metadata, not authentication or license approval.
    """
    target_ids = [row['candidate_id'] for row in queue]
    if len(target_ids) != len(set(target_ids)):
        raise ValueError('duplicate review target')
    by_id = {}
    for row in decisions:
        candidate_id = row.get('candidate_id')
        if candidate_id not in target_ids or candidate_id in by_id:
            raise ValueError('unknown or duplicate review decision')
        if row.get('decision') not in {'accept', 'reject', 'needs_review'}:
            raise ValueError('invalid review decision')
        if row.get('reviewer_type') != 'human' or not isinstance(row.get('reviewer'), str) or not row['reviewer'].strip():
            raise ValueError('named human reviewer declaration required')
        if not isinstance(row.get('notes'), str) or not row['notes'].strip():
            raise ValueError('review notes required')
        by_id[candidate_id] = row
    pending = [candidate_id for candidate_id in target_ids
               if candidate_id not in by_id or by_id[candidate_id]['decision'] == 'needs_review']
    return {'status':'complete' if not pending and target_ids else 'pending',
            'targets':len(target_ids), 'decisions':len(by_id), 'pending':len(pending),
            'accepted':sum(row['decision'] == 'accept' for row in by_id.values()),
            'rejected':sum(row['decision'] == 'reject' for row in by_id.values()),
            'scope':'Declared human review only; no identity authentication, rights or training approval.'}
