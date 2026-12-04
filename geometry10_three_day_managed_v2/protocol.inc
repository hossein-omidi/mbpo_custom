def restrict_three_day_protocol(body, diagnostic):
    """Keep the original catalogue/splits, mask only the native IID probabilities."""
    train, val = diagnostic['train_days'], diagnostic['eval_days']
    if (not train or not val or len(set(train)) != len(train)
            or len(set(val)) != len(val)):
        raise ValueError('Each diagnostic cohort requires one or more distinct days')
    if not set(train) <= set(body['train_ids']) or not set(val) <= set(body['validation_ids']):
        raise ValueError('Diagnostic dates must belong to original TRAIN and VALIDATION partitions')
    if (set(train) | set(val)) & set(body['test_ids']) or set(train) & set(val):
        raise ValueError('Diagnostic partition leakage')
    train_set = set(train)
    result = dict(body)
    result['train_probabilities'] = [1. / len(train) if sid in train_set else 0. for sid in body['train_ids']]
    result['three_day_diagnostic'] = dict(diagnostic)
    result.pop('protocol_sha256', None)
    result['protocol_sha256'] = canonical_json_sha256(result)
    return result


