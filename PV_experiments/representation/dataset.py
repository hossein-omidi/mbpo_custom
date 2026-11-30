"""Original NSRDB catalogue only, on the same native post-action UTC grid."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .common import Figures,save_csv,write_json,style,plt
from .statistics import season,finite,clock_grid
from mbpo.env.simulation_clock import CLOCK


def integrate_boundary_samples(values, dt_hours):
    # Integrate point-sampled W/m² values over native interval boundaries.
    x = finite(values)
    dt = float(dt_hours)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected finite 1-D boundary samples and positive dt_hours")
    integrator = getattr(np, 'trapezoid', None)
    if integrator is None:
        integrator = np.trapz
    return float(integrator(x, dx=dt) / 1000.0)


def read_dataset(cfg, split):
    from mbpo.env.nsrdb_weather import (
        load_scenario_manifest, NsrdbYearCache,
        resample_weather_to_episode_times, scenario_episode_date)
    from mbpo.env.stage_a_data_contract import nsrdb_dataset_fingerprint
    from mbpo.env.simulation_clock import CLOCK
    from SAC_workspace.src.training.experiment_protocol import build_scenario_protocol

    if build_scenario_protocol(cfg.sac.manifest, cfg.sac.protocol) != split:
        raise ValueError("Catalogue differs from frozen split")
    manifest = load_scenario_manifest(cfg.sac.manifest)
    cache = NsrdbYearCache(manifest)
    lookup = {sid: role for role in ("train", "validation", "test")
              for sid in split[f"{role}_ids"]}
    rows, profiles = [], []
    columns = ["ghi", "dni", "dhi", "temperature", "wind_speed"]

    for row in sorted(manifest["scenarios"], key=lambda x: x["scenario_id"]):
        sid = row["scenario_id"]
        date = scenario_episode_date(row)
        year_id = int(date.year)
        response_grid = clock_grid(
            str(date.date()), cfg.sac.eval_env["start_time"],
            int(cfg.sac.eval_env["periods"]) - 1)
        if len(response_grid) != CLOCK.horizon:
            raise ValueError(f'Expected {CLOCK.horizon} post-action samples, got {len(response_grid)} for {sid}')
        if ("timestamps" in row
                and not pd.DatetimeIndex(pd.to_datetime(row["timestamps"][1:], utc=True)).equals(response_grid)):
            raise ValueError(f"Manifest timestamp mismatch: {sid}")

        # Include the initial decision boundary; 195 response samples alone
        # are not sufficient for a 195-interval energy integral.
        boundary_grid = response_grid.insert(
            0, response_grid[0] - pd.Timedelta(seconds=CLOCK.control_dt_s))
        if len(boundary_grid) != CLOCK.periods:
            raise ValueError(f'Expected {CLOCK.periods} interval boundaries, got {len(boundary_grid)} for {sid}')
        source_year = cache.get_year(year_id)
        if boundary_grid[-1].year != year_id:
            source_year = pd.concat(
                [source_year, cache.get_year(boundary_grid[-1].year)]
            ).sort_index()
            source_year = source_year[~source_year.index.duplicated(keep="last")]

        aligned_boundary = resample_weather_to_episode_times(source_year, boundary_grid)
        if not aligned_boundary.index.equals(boundary_grid):
            raise ValueError(f"Native UTC boundary grid mismatch: {sid}")
        aligned_response = aligned_boundary.loc[response_grid]
        if not aligned_response.index.equals(response_grid):
            raise ValueError(f"Native UTC response grid mismatch: {sid}")

        boundary_values = finite(aligned_boundary[columns])
        response_values = finite(aligned_response[columns])
        ghi, dni, dhi, temp, wind = response_values.T
        ghi_b, dni_b, dhi_b, temp_b, wind_b = boundary_values.T
        if (boundary_values[:, [0, 1, 2, 4]] < 0).any():
            raise ValueError(f"Negative weather input {sid}")

        dt_h = CLOCK.control_dt_h
        episode_hours = CLOCK.horizon * dt_h
        ghi_kwh = integrate_boundary_samples(ghi_b, dt_h)
        dni_kwh = integrate_boundary_samples(dni_b, dt_h)
        dhi_kwh = integrate_boundary_samples(dhi_b, dt_h)
        integrator = getattr(np, 'trapezoid', None)
        if integrator is None:
            integrator = np.trapz
        temperature_mean = float(integrator(temp_b, dx=dt_h) / episode_hours)
        wind_mean = float(integrator(wind_b, dx=dt_h) / episode_hours)

        clear_sky_ratio = np.nan
        if "clearsky_ghi" in aligned_boundary:
            clear_sky = finite(aligned_boundary["clearsky_ghi"])
            clear_sky_kwh = integrate_boundary_samples(clear_sky, dt_h)
            clear_sky_ratio = ghi_kwh / clear_sky_kwh if clear_sky_kwh > 0 else np.nan

        rows.append(dict(
            scenario_id=sid, source_year=year_id, month=date.month, day=date.day,
            season=season(date.month), role=lookup[sid],
            ghi_kwh_m2=ghi_kwh, dni_kwh_m2=dni_kwh, dhi_kwh_m2=dhi_kwh,
            temperature_c=temperature_mean, wind_m_s=wind_mean,
            diffuse_fraction=dhi_kwh / ghi_kwh if ghi_kwh > 0 else np.nan,
            clearsky_ghi_ratio=clear_sky_ratio,
        ))
        # Preserve the existing 195 post-action profile for the heatmap.
        profiles.append(ghi)

    df = pd.DataFrame(rows)
    if df.scenario_id.duplicated().any() or set(df.scenario_id) != set(lookup):
        raise ValueError("Catalogue coverage mismatch")
    return df, np.asarray(profiles), nsrdb_dataset_fingerprint(cfg.sac.manifest)

def render_dataset(df,profiles,out,fingerprint):
    figs=Figures(out);save_csv(out,'historical_day_weather.csv',df)
    cover=df.groupby(['source_year','month','role']).size().rename('n_days').reset_index();save_csv(out,'scenario_coverage.csv',cover)
    fig,ax=plt.subplots(figsize=(9,4)); tab=cover.groupby(['month','role']).n_days.sum().unstack(fill_value=0);tab.plot.bar(stacked=True,ax=ax);ax.set(xlabel='Calendar month',ylabel='Historical scenarios');style(ax);figs.save(fig,'D01_split_coverage','Are seasonal conditions represented in each partition?','Actual catalogue counts, not probability estimates.','scenario_coverage.csv')
    monthly=[];fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
    for ax,fields,unit in zip(axes,[('ghi_kwh_m2','dni_kwh_m2','dhi_kwh_m2'),('temperature_c',),('wind_m_s',)],['Irradiation (kWh/m² / episode)','Mean ambient temperature (°C)','Mean wind speed (m/s)']):
        for field in fields:
            stats=df.groupby('month')[field].agg(['mean','std','count']);x=stats.index.to_numpy();mean=stats['mean'].to_numpy();sd=stats['std'].to_numpy();ax.plot(x,mean,label=field.replace('_kwh_m2','').upper() if len(fields)>1 else field);ax.fill_between(x,mean-sd,mean+sd,alpha=.12);monthly.extend(dict(month=int(m),quantity=field,mean=v,sd=s,n_days=int(n)) for m,v,s,n in zip(x,mean,sd,stats['count']));ax.set_ylabel(unit);style(ax)
        if len(fields)>1:ax.legend()
    axes[-1].set(xlabel='Month',xticks=range(1,13));save_csv(out,'monthly_weather_statistics.csv',monthly);fig.suptitle('Historical-day mean ± sample SD');figs.save(fig,'D02_seasonal_weather','How does the physical forcing vary seasonally?','Daily integrals or daily average meteorological values; sample SD across historical days.','historical_day_weather.csv')
    fig,ax=plt.subplots(figsize=(9,4)); x=np.asarray(profiles); daykey=pd.to_datetime('2000-'+df.month.astype(str).str.zfill(2)+'-'+df.day.astype(str).str.zfill(2)).dt.dayofyear; mat=np.full((366,x.shape[1]),np.nan)
    for d in np.unique(daykey):mat[d-1]=x[daykey==d].mean(axis=0)
    start_hour,start_minute=map(int,CLOCK.episode_start_utc.split(':'));start_hour+=start_minute/60.0
    im=ax.imshow(mat.T,aspect='auto',origin='lower',interpolation='nearest',extent=[.5,366.5,start_hour+.5*CLOCK.control_dt_h,start_hour+(x.shape[1]+.5)*CLOCK.control_dt_h]);fig.colorbar(im,ax=ax,label='Mean GHI (W/m²)');ax.set(xlabel='Calendar day (leap-year reference; Feb 29 retained)',ylabel='UTC hour (unwrapped)');figs.save(fig,'D03_annual_irradiance_heatmap','How does the daily irradiation envelope change over the year?','Equal historical-day mean at each calendar month/day and post-action UTC step. Missing days blank.','native NSRDB GHI grid')
    save_csv(out,'calendar_ghi_heatmap.csv',pd.DataFrame(mat,columns=[f'step_{i+1}' for i in range(x.shape[1])]).assign(calendar_day=np.arange(1,367)))
    fig,ax=plt.subplots(figsize=(8,4)); data=df.clearsky_ghi_ratio.dropna();field='clearsky_ghi_ratio' if len(data) else 'diffuse_fraction';data=df[field].dropna();ax.hist(data,bins=30);ax.set(xlabel='Integrated GHI / NSRDB clear-sky GHI' if field=='clearsky_ghi_ratio' else 'Integrated DHI / GHI',ylabel='Historical days');style(ax);figs.save(fig,'D04_weather_regime_distribution','How diverse are the historical radiation conditions?','One ratio per original historical episode. No claim of calibrated cloud classes.','historical_day_weather.csv')
    figs.finish();write_json(out/'dataset_manifest.json',dict(fingerprint=fingerprint,n_days=len(df),clock_contract=CLOCK.contract(),irradiation_integration='trapezoid_on_196_native_5min_boundaries_v1',profile_grid='195 post-action response samples',weather_reconstruction_assumption=CLOCK.contract().get('weather_reconstruction'),note='Original unperturbed NSRDB modelled weather; complete 195 five-minute intervals integrated from 196 reconstructed native boundaries. Heatmap retains 195 post-action response samples. Calendar day is episode start date.'))
