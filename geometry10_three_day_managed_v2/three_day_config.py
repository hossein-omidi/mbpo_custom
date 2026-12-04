# Appended to the existing conf_geometry10.py by apply.py.
# Literal configuration; included in existing runtime/checkpoint source hashes.
# V2: each list can contain any nonempty number of distinct dates.
THREE_DAY_DIAGNOSTIC = {
    'train_days': ['2023-04-02', '2020-02-14', '2020-09-03'],
    'eval_days': ['2021-03-02', '2020-12-16', '2020-08-15'],
    'settings': 'reference',  # 'current' uses existing actor/critic and replay settings
    'fixed_draw': 0,          # None restores original random weather realizations
    'fixed_initial_orientation': True,
}
