"""Current managed run-schema contract; no weakening of training seals."""
import json
import pytest
from MBPO_workspace.src.sample_complexity import _load_run


def _metadata(root, schema):
    split = dict(protocol_sha256='fixture', validation_ids=['2020-01-01'],
                 test_ids=['2020-01-02'])
    meta = dict(run_schema=schema, training_status='completed', algorithm='sac',
                scenario_protocol_sha256='fixture',
                validation_scenario_ids=split['validation_ids'],
                test_scenario_ids=split['test_ids'])
    (root / 'scenario_split.json').write_text(json.dumps(split))
    (root / 'run_metadata.json').write_text(json.dumps(meta))
    return meta


def test_current_run_schema_reaches_existing_seal_verification(tmp_path, monkeypatch):
    meta = _metadata(tmp_path, 3)
    from PV_experiments import scientific_checks

    class SealCheckReached(Exception):
        pass

    def check(root, data):
        assert root == tmp_path.resolve() and data == meta
        raise SealCheckReached

    monkeypatch.setattr(scientific_checks, 'verify_completed_run', check)
    with pytest.raises(SealCheckReached):
        _load_run(tmp_path, 'sac')


def test_current_schema_without_seals_is_not_accepted(tmp_path):
    _metadata(tmp_path, 3)
    with pytest.raises(ValueError, match='Unsealed training run'):
        _load_run(tmp_path, 'sac')


def test_legacy_schema_stays_rejected(tmp_path):
    _metadata(tmp_path, 2)
    with pytest.raises(ValueError, match='expected sealed Geometry10 run schema 3'):
        _load_run(tmp_path, 'sac')
