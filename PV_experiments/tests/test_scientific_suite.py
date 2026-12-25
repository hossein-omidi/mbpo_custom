import numpy as np
import pytest
from PV_experiments.representation.scientific_suite import crossed


def test_common_weather_not_independent_seeds():
    x=np.broadcast_to(np.array([[1.,3.],[5.,7.]]),(3,2,2)).copy()
    s=crossed(x)
    assert s['mean']==4
    assert s['sd_seed_means']==0
    assert s['var_day_given_seed']==4
    assert s['var_draw_given_seed_day']==1
    assert s['mc_se_common_weather']==pytest.approx(np.sqrt(.5))
    assert s['sd_total']**2==pytest.approx(5)


def test_seed_variance_and_missing():
    x=np.arange(12.).reshape(3,2,2)
    s=crossed(x)
    assert s['sd_seed_means']==4
    assert s['var_seed']==pytest.approx(32/3)
    with pytest.raises(ValueError):crossed(x[:1])
    x[0,0,0]=np.nan
    with pytest.raises(ValueError):crossed(x)
