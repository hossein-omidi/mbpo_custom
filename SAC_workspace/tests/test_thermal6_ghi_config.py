# The new mode changes the SAC policy observation only.
from mbpo.geometry10 import ACTION_DIM, MODE, STATE_DIM
from SAC_workspace.src.config import config as reference
from SAC_workspace.src.config.config import TRAINING_BLOCKS, load_config
from SAC_workspace.src.training.experiment_protocol import validate_block_settings
from SB3_workspace.env import THERMAL6_GHI, THERMAL6_GHI_FEATURES, policy_bounds, policy_features


def test_thermal6_ghi_preserves_geometry10_and_active_schedule(monkeypatch):
    monkeypatch.setattr(reference, "POLICY_OBSERVATION_MODE", THERMAL6_GHI)
    cfg = load_config(require_data=False)
    assert cfg.algo["policy_observation_mode"] == THERMAL6_GHI
    assert STATE_DIM == 10 and ACTION_DIM == 2
    assert cfg.train_env["observation_mode"] == MODE == "geometry10"
    assert cfg.eval_env["observation_mode"] == MODE
    assert cfg.train_env["power_model"] == cfg.eval_env["power_model"] == "pvwatts_sapm"
    assert cfg.train_env["weather_source"] == cfg.eval_env["weather_source"] == "nsrdb_multiyear"

    low, high = policy_bounds(THERMAL6_GHI)
    assert low.shape == high.shape == (7,)
    assert policy_features(THERMAL6_GHI) == THERMAL6_GHI_FEATURES
    assert THERMAL6_GHI_FEATURES == (
        "dni_norm", "dhi_norm", "power_norm", "panel_tilt_norm",
        "panel_azimuth_bounded_norm", "cell_temperature_norm", "ghi_norm",
    )

    # Do not replace or rewrite the branch's active three-day schedule.
    if TRAINING_BLOCKS is not None:
        assert cfg.protocol["training_blocks"] == validate_block_settings(TRAINING_BLOCKS)
    else:
        assert cfg.protocol.get("training_blocks") is None
