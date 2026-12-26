# Geographical transfer of frozen PV tracking policies

This addition lives entirely under PV_experiments/geo. It targets the managed historical solar-relative Weather-GRU SAC experiment sac_v4_hist_dueling_multiseed_100. It uses all configured seeds. It never trains, edits a checkpoint, changes the original experiment manifest or opens the original New York test partition.

## Windows and Linux installation

Run commands in the repository root in the existing project environment. Copy geographic.patch there first. Stop if the check fails. For a Windows checkout, the original training files, dependency manifests, weather and records must retain their exact original bytes, including line endings. A checkout that converted LF to CRLF can fail the frozen source hashes. Use a clean LF checkout with original experiment artifacts in that case. Do not update stored hashes to make verification pass.

    git apply --check geographic.patch
    git apply geographic.patch
    python -m unittest PV_experiments.geo.test_geo
    python -m PV_experiments.geo validate

The patch adds files only. Undo with git apply -R --check geographic.patch followed by git apply -R geographic.patch if those files are still unedited. Evaluation outputs are separate and will remain.

Use a short checkout path on Windows, for example C:\pv. No shell scripts, symlinks, Unix locks, drive-specific paths or new libraries are required. Use the existing scientific environment with stable-baselines3 2.7.1, gymnasium 1.2.2, gym 0.26.2, pvlib 0.13.1, numpy 1.26.4, pandas 2.2.3, matplotlib and a recent PyTorch supporting weights_only. CPU inference is intentional. Test it on the target machine with validate. Use --name NAME on each command for another compatible experiment.

## Inputs

Keep the original data/pv_weather/nsrdb/newyork_multiyear_manifest.json and newyork_YEAR_5min.csv files. The original manifest is hashed as saved. Its Linux absolute paths are never used to open the annual files. Temporary catalogues resolve local paths and are discarded.

Keep outputs/paper_experiments/NAME with its experiment and uncertainty JSON files, convergence certificate, all managed runs, final checkpoints, snapshot seals, complete training histories and sealed validation evaluations. This protocol requires the final epoch to have a sealed actor snapshot. CUDA training runs store the convergence certificate inside the experiment. CPU runs use the repository root certificate.

Place extracted NSRDB SAM CSV files, one per year per site, under these directories. Nested directories are accepted. Use only annual SAM CSVs there. Remove duplicate downloads and combined tables. Filenames are arbitrary.

    data/pv_weather/nsrdb/geographic/phoenix_az/
    data/pv_weather/nsrdb/geographic/seattle_wa/
    data/pv_weather/nsrdb/geographic/miami_fl/
    data/pv_weather/nsrdb/geographic/denver_co/

The code checks the header coordinates against each city center within 0.25 degrees per axis. The actual grid cell coordinates, elevation and ID come from the file. The four IDs must differ from each other and New York. Use the same NSRDB product and release across sites. The reader requires the New York SAM schema, Time Zone 0, a complete UTC year including Feb 29, native five-minute records, DNI, DHI, GHI, temperature, wind speed, recorded albedo and solar zenith angle. The audit checks units, every timestamp, all zenith rows against pvlib within 1 degree and daylight azimuth limits. Inspect quality flags in the plan. Nonzero flags are counted and retained.

## Run an external study

Use 2024 as an example geographic comparison year. The original experiment used month-stratified dates across 2018–2024. The year 2024 is not temporally held out. The uploaded validation set contains 12 dates. Never pool that set with the full external calendar or call it annual New York performance.

For the full calendar, supply 2024 and 2025 at every site. December 31 crosses UTC midnight. The annual reader validates the complete adjacent file, although only its early January rows are needed for energy. When only 2024 is available, append --omit-dec31 to both commands. That excludes the same date at every site and the result is a sampled period.

    python -m PV_experiments.geo plan --year 2024 --tag geo24

Review outputs/paper_experiments/NAME/geographic/plan_geo24/protocol.json before opening the external evaluation. Check sites, date coverage, timestamps, quality counts, file hashes, seeds, control settings and software versions. Freeze the primary comparison and sensitivity settings before reading any performance results.

    python -m PV_experiments.geo run --year 2024 --tag geo24 --confirm-external

For a common hardware increment sensitivity test, use a separate tag. The example uses 0.1 degrees. Replace it with a documented hardware value when available. Predeclare this plan alongside the primary one.

    python -m PV_experiments.geo plan --year 2024 --tag geo24_q01 --quantum 0.1
    python -m PV_experiments.geo run --year 2024 --tag geo24_q01 --quantum 0.1 --confirm-external

A full year involves thousands of physical episodes. Use the same run command to resume an interrupted job. Completed months are reused only after identity and integrity checks. An interrupted month restarts. A hard machine crash may leave an exclusive .lock file. Confirm no process is active and inspect the corresponding temporary directory before clearing a stale lock. Use a new tag for any protocol change. Completed reports cannot be overwritten.

To regenerate an external report from the sealed daily table without simulator calls, use a fresh destination tag.

    python -m PV_experiments.geo replot --tag geo24 --new-tag geo24_figures

## Experimental controls

- Native deterministic SB3 prediction uses the final sealed actor state dictionary on CPU, with an eight-frame Weather-GRU for the supplied experiment. The loader verifies completed training hashes including latest.pt. It uses torch.load with weights_only=True on the actor snapshot and never unpickles the full replay buffer. The original GPU environment identity is preserved separately from the inference environment.
- Every run requires a matching New York validation replay or a verified cached replay keyed by inputs, code and runtime. It compares all four methods, every seed and each date with stored gross, movement and net kWh. Absolute tolerances are 0.00001 kWh for SAC and 0.000000001 kWh for deterministic references. This is a portability check, not bitwise GPU reproduction. The release criteria are engineering tolerances chosen during development.
- The adapter sets one ephemeris-derived UTC start per site, centering the annual span of sampled daylight on a five-minute grid. It rejects insufficient coverage or a lit endpoint. No DST shifts or clock relabeling. Each controller has 195 five-minute decisions, 196 boundaries, and twenty 15-second integration midpoints per action. Time below the geometric horizon can still incur motor cost. Solar checks use true zenith below 90 degrees. Near-horizon diffuse light outside the window is not part of this episode objective.
- The adapter uses the existing prepare_grid and a reset-scoped cache on its own environment instance. It checks grid identity after each step. Changing the upstream private grid API requires revalidation. The simulator, clock singleton and training source files are unmodified. At each decision the code independently checks the current solar-relative components in the last GRU frame and the astronomical target against site solar position. All solar and power calculations use the target grid cell.
- Every day resets to 30 degrees tilt and 180 degrees azimuth. Initial reset and overnight repositioning cost are excluded. Results measure simulated DC energy over independent episode windows, not metered annual AC export. No new location or forecast input enters the policy.
- Astronomical follows the decision-time sun and holds in darkness. Fixed holds the starting orientation. Horizontal slews toward zero tilt and pays that cost. Baseline trajectories are calculated once per site-date and shared across seeds. All controllers have identical weather, motor rates, cost and end stops. Normalized continuous increments are bounded by 5 degrees tilt and 10 degrees azimuth. Those are movement limits. No hardware resolution was documented.
- If quantum is positive it must divide both limits and be at least 0.0001 degrees. Signed requested angular increments round to the nearest common grid with ties to even before mechanical clipping. The same operation applies to every method. Trace action fields are policy requests, command fields are normalized values after quantization, delta fields are actual movements in degrees. The timing and finite-motion energy model stay unchanged.
- The first date of each evaluated month is saved as a trace by design. decision_time_utc and decision solar/weather columns are causal inputs. timestamp_utc, panel pose and unprefixed sun columns refer to the response boundary. Power is the interval average.

## Report interpretation

Outputs live under outputs/paper_experiments/NAME/geographic. Keep the plan, parts and report directories. Each contains integrity checksums for its outputs or subdirectories. These detect accidental changes and are not digital signatures.

- daily.csv contains site, date, seed, method, draw, weather hash, pose, energy, motion and weather diagnostics. Day irradiation uses all 196 samples and trapezoidal integration. Temperature and albedo are boundary means. Daylight hours count 15-second midpoint samples.
- paired.csv contains one row per seed and matched day. Net gain equals SAC gross minus astronomical gross, plus astronomical motor consumption minus SAC motor consumption. The runtime verifies both this identity and mechanical travel costs.
- site.csv, seed.csv, month.csv, season.csv and regime.csv report sampled sums averaged across seeds. Gain is 100 times the paired net difference summed over dates divided by the summed astronomical net energy. Nonpositive denominators are undefined. The seed spread is sample SD in percentage points. For one seed it is undefined. The sample day SD is not a training-seed error bar.
- day_means.csv averages the paired difference across seeds before computing the daily distribution. win_fraction counts these dates once, with a tie band of ±0.000001 kWh. seed_day_win_fraction counts individual seed-day pairs with the same threshold. They answer different questions. No independence or population confidence claim is made. The older historical suite uses a different tie tolerance.
- Regimes use integrated DHI/GHI. Low is at most 0.2 and high is at least 0.8. Zero GHI is undefined. These are diffuse fractions, not observed cloud classes. Climate summaries describe the selected weather windows.
- aggregate.csv separates equal-site gain, energy-weighted gain, worst-site gain and number of positive sites. New York validation is always a separate output.
- G01 shows individual seeds and their mean. G02 separates generation, motor and net changes with independent axes. G03 shows month and weather gain with date counts. G04 shows the empirical distribution of seed-averaged daily differences. PDF and PNG share the same source tables.

Use the actual performance of all frozen seeds, including losses. The external data may support claims for the selected site-years and simulator. Hardware transfer, unseen years and national performance need separate experiments.

## Geographic trajectory reports

For an existing V1 installation apply only the follow-up diff. Run validate and
freeze a fresh plan tag before new evaluations because code hashes have changed.
G05 accumulates paired daily net differences by policy across the ordered dates.
G06 uses all dates, weighting monthly profiles by day count. Its time axis is
elapsed hours within the site-specific window. It is neither local solar time
nor a common UTC instant. profiles.csv holds five-minute interval means and
end poses by site and policy. Raw example traces still cover only the first
date per chunk. A repeated astronomical curve is one deterministic reference.
G07 compares four controllers per calendar season. Counts are dates. SD describes
training policies, not weather or confidence intervals. Replotting legacy reports
can generate G05 and G07 only in addition to the four original figures. G06
requires new rollouts because daily records cannot recover the intraday paths.

Every report includes site_calendar.csv with the UTC episode boundaries and
civil times including the applicable offsets. UTC drives the simulator. Local
calendar dates determine the group labels and are checked against the scenario
IDs. The seasonal groups pool months within the selected year, including
January, February and December for DJF.

Use the same --quantum on plan and run. Zero retains continuous control for all
methods. Positive values are angular increments in degrees on both axes,
applied to commands before physical limits. The quantum must divide both 5 and
10 degrees. Raw actions and post-rounding commands are normalized. Executed
deltas and quantum_deg in the sample traces are in degrees. The policy and
astronomical reference both decide once per five minutes. The 15-second grid
integrates motion and power only. Choose a measured actuator increment or
label the setting as a sensitivity assumption. NYC validation always replays
the original continuous experiment.
