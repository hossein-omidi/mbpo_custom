"""Equal-weight descriptive statistics on a fixed historical partition."""
import numpy as np

def historical_summary(values):
    if not values:
        raise ValueError("Empty historical partition")
    x = np.asarray(list(values.values()), dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid historical returns")
    v = float(x.var(ddof=0))
    return dict(n_historical_days=len(x), draws_per_day=1,
                mean_net_kwh=float(x.mean()), between_day_variance_kwh2=v,
                between_day_sample_sd_kwh=float(x.std(ddof=1)) if len(x)>1 else None,
                total_descriptive_sd_kwh=float(np.sqrt(v)),
                within_day_uncertainty_variance_kwh2=None,
                within_day_unbiased_variance_kwh2=None,
                mc_se_mean_fixed_days_kwh=None,
                each_day={str(k):dict(mean=float(y), sd_descriptive=None, mc_se_mean=None) for k,y in values.items()})
