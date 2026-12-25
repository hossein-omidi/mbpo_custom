import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('historical', Path(__file__).resolve().parents[1]/'PV_experiments/representation/historical.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_historical_variance():
    s = module.historical_summary({'a':1., 'b':3.})
    assert s['mean_net_kwh']==2
    assert s['between_day_variance_kwh2']==1
    assert s['between_day_sample_sd_kwh']==pytest.approx(np.sqrt(2))
    assert s['mc_se_mean_fixed_days_kwh'] is None
    assert s['within_day_unbiased_variance_kwh2'] is None

def test_paired_covariance():
    a=np.array([10.,20.,30.]); b=a-1
    s=module.historical_summary(dict(zip('abc',a-b)))
    assert s['mean_net_kwh']==1
    assert s['total_descriptive_sd_kwh']==0

def test_singleton_and_invalid():
    assert module.historical_summary({'a':1})['between_day_sample_sd_kwh'] is None
    with pytest.raises(ValueError): module.historical_summary({'a':float('nan')})
    with pytest.raises(ValueError): module.historical_summary({})

def test_historical_calendar_no_pseudoreplication():
    from PV_experiments.standalone_calendar_report import _calendar_rows, _inference_rows
    days=['2023-01-01','2024-01-01']
    a=np.array([[[1.],[3.]],[[2.],[4.]]])
    row=_calendar_rows(a,days,[0,1],[0],metric='net_kwh',method='sac',calendar='month_day')[0]
    assert row['mean']==2.5
    assert np.isnan(row['rms_within_day_weather_draw_sd'])
    base=_calendar_rows(np.repeat(a[:1],2,axis=0),days,[0,1],[0],metric='net_kwh',method='fixed',calendar='month_day')[0]
    assert base['n_training_seeds']==0
    assert np.isnan(base['sample_sd_across_training_seeds'])
    inf=_inference_rows([1.,2.,3.],[0,1,2],stage='validation',estimand='sac_minus_fixed',unit='kWh',descriptive_only=True)
    assert inf['sample_sd_across_training_seeds']==1
    assert np.isnan(inf['t_95_ci_lower'])
    assert np.isnan(inf['one_sample_t_p_value_vs_zero'])
