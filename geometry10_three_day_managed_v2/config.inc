def read_three_day_diagnostic():
    """Optional literal in the already fingerprinted Geometry10 reference."""
    nodes = [n.value for n in _parse(_REFERENCE).body
             if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and
                 t.id == 'THREE_DAY_DIAGNOSTIC' for t in n.targets)]
    if not nodes:
        return None
    if len(nodes) != 1:
        raise ValueError('Duplicate THREE_DAY_DIAGNOSTIC assignment')
    d = ast.literal_eval(nodes[0])
    if d is None:
        return None
    if not isinstance(d, dict) or set(d) != {'train_days', 'eval_days', 'settings', 'fixed_draw', 'fixed_initial_orientation'}:
        raise ValueError('Invalid THREE_DAY_DIAGNOSTIC configuration')
    from datetime import date
    for k in ('train_days', 'eval_days'):
        ids = d[k]
        if (not isinstance(ids, list) or not ids or
                any(type(x) is not str or date.fromisoformat(x).isoformat() != x for x in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f'{k} must contain one or more distinct ISO dates')
    if set(d['train_days']) & set(d['eval_days']):
        raise ValueError('Training and validation days overlap')
    if d['settings'] not in ('reference', 'current') or type(d['fixed_initial_orientation']) is not bool:
        raise ValueError('Invalid three-day settings or pose option')
    draw = d['fixed_draw']
    if draw is not None and (type(draw) is not int or draw < 0):
        raise ValueError('fixed_draw must be None or a nonnegative integer')
    return d


