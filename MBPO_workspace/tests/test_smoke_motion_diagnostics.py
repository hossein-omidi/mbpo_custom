"""Pure numerical regressions; no weather dataset, training or GPU required."""
import numpy as np
import pytest
from PV_experiments.representation.motion_diagnostics import (
    signed_azimuth_path, lift_midpoint_azimuth, fit_events)


def test_wrap_and_signed_half_turns():
    d=np.array([20.,180.,-180.,-20.,-180.,-180.])
    expected=350.+np.cumsum(d)
    np.testing.assert_allclose(signed_azimuth_path(expected%360,d,350.),expected)
    with pytest.raises(ValueError,match='disagrees'):
        signed_azimuth_path((expected+5.)%360,d,350.)


def test_midpoint_winding():
    d=np.array([180.,-180.,20.,-20.]); initial=350.
    starts=initial+np.r_[0.,np.cumsum(d)[:-1]]
    # 15-second nodes, signed travel at 2 deg/s, then hold.
    u=(np.arange(20)+.5)*15.
    actual=starts[:,None]+np.sign(d[:,None])*np.minimum(np.abs(d[:,None]),2.*u)
    end=initial+np.cumsum(d)
    np.testing.assert_allclose(lift_midpoint_azimuth(actual%360,end,initial),actual)
    with pytest.raises(ValueError,match='winding'):
        lift_midpoint_azimuth(actual%360,end+360.,initial)


def test_fit_events_do_not_confuse_deferral_and_rejection():
    np.testing.assert_array_equal(fit_events([0,1,1,1],[0,0,1,1],[0,0,0,1]),
                                  ['no_fit_request','fit_deferred','fit_rejected','gate_passed'])
    with pytest.raises(ValueError,match='accounting'):
        fit_events([0],[1],[1])
    with pytest.raises(ValueError,match='accounting'):
        fit_events([1],[0],[1])
