# Cyclone-Resilient Medical Logistics in the GBM Delta

**Research status:** proposal and simulation design; no empirical model results are claimed.

## Overview

This project will develop and evaluate a reproducible simulation for allocating essential medical supplies after a cyclone disrupts roads, electricity, and health services in the Ganges–Brahmaputra–Meghna (GBM) delta. The motivating case is Cyclone Remal (May 2024). The intended supplies include oral rehydration salts, intravenous fluids, water-purification products, and temperature-sensitive vaccines.

The central question is whether decentralized multi-agent reinforcement learning (MARL) can improve medical-supply delivery and service coverage over transparent, non-learning baselines under uncertain demand and infrastructure outages. This is a proposed study: any performance improvements, including cold-chain recovery, are hypotheses to test—not established findings.

## Research questions

1. Under what levels of road disruption, demand uncertainty, and depot-power loss does MARL improve delivery time and unmet medical demand compared with rule-based and centralized optimization baselines?
2. How do coordination, communication constraints, and inventory-sharing policies affect equitable coverage of remote communities?
3. What conditions are required to maintain cold-chain service, and how sensitive are results to backup-power availability and restoration time?

## Scope and separation of studies

The primary project is post-cyclone medical logistics and power-aware cold-chain simulation. The occupational heat-strain causal-inference concept (work/rest schedules, acclimatization, and injury outcomes) is a separate research question and is not part of this repository's primary estimand or simulator. It should be developed as a separate study or added only after a clear scientific rationale and data source are specified.

## Planned methods

### Simulation environment

Represent communities, depots, health facilities, and supply points as nodes in a time-varying transport graph. Simulate road-edge availability and travel time, community-level demand, depot inventories, delivery vehicles, communication limits, and depot power/cold-chain status. Record the provenance, license, spatial resolution, and assumptions for every input dataset.

### Policies to compare

- **Rule-based baseline:** nearest-feasible depot / priority-based dispatch.
- **Centralized baseline:** constrained optimization using known or forecast demand and network state; document solver, objective, and compute limits.
- **IPPO:** independent PPO policy per agent.
- **MAPPO:** centralized training with decentralized execution.

Use the same simulator, action constraints, demand scenarios, and evaluation seeds across policies. Include ablations for communication, coordination, and power-restoration actions where implemented.

### Evaluation outcomes

- Time to first delivery and time to fulfill demand.
- Demand-weighted coverage and unmet demand, reported by community and remoteness group.
- Priority-supply shortages and inventory waste/expiry, if modeled.
- Cold-chain uptime and temperature excursion duration, only if supported by an explicit thermal model.
- Runtime, feasibility rate, and performance under held-out disruption scenarios.

Report paired-seed comparisons, uncertainty intervals, scenario-level results, and limitations. Do not equate simulated coverage with real-world clinical outcomes.

## Data and evidence

The initial event evidence is based on humanitarian situation reports. UNICEF's June 2024 report describes Cyclone Remal impacts and immediate needs; the September 2024 report covers Remal and subsequent floods. Event totals vary by reporting date, geography, and definition, so cite the exact source and avoid combining incompatible counts.

- [UNICEF Bangladesh Humanitarian Situation Report No. 5: Cyclone Remal (9 June 2024)](https://www.unicef.org/media/158136/file/Bangladesh-Humanitarian-SitRep-No.5-(Cyclone-REMAL)-09-June-2024.pdf.pdf)
- [UNICEF Bangladesh Situation Report No. 3: Cyclone Remal and Floods (11 September 2024)](https://www.unicef.org/media/161731/file/BangladeshSituationRepNo.3(CycloneRemalandFloods)11Sep2024.pdf.pdf)

Potential geospatial inputs include OpenStreetMap roads and facilities, satellite-derived flood extent, gridded population, and elevation. Dataset selection is not final: record source URL, access date, license, version, geographic coverage, and known gaps in `docs/data-sources.md` before analysis. Do not imply that any candidate dataset has already been downloaded or validated.

## Reproducibility

The repository will pin software dependencies, store configurations separately from code, fix and record random seeds, and keep large or sensitive source data out of Git. Synthetic/demo inputs should be clearly labeled. Each experiment should save its configuration, code revision, seed, metrics, and logs.

## Planned repository structure

```text
.
├── README.md
├── docs/                 # Research protocol, data sources, assumptions, and limitations
├── configs/              # Scenario and training configurations
├── data/                 # Documented data access instructions; large data kept external
├── src/
│   ├── data/             # Ingestion and preprocessing
│   ├── env/              # Network, demand, inventory, and power simulation
│   ├── agents/           # IPPO and MAPPO implementations
│   ├── baselines/        # Rule-based and centralized optimization policies
│   └── evaluation/       # Metrics, scenario sweeps, and plots
├── tests/                # Unit and reproducibility tests
└── pyproject.toml        # Dependencies and project tooling
```

## Development sequence

1. Finalize the primary research question, assumptions, and measurable outcomes.
2. Document and validate available data, licenses, and spatial coverage.
3. Build a deterministic simulator and test its network, inventory, demand, and outage logic.
4. Implement rule-based and centralized baselines before training MARL.
5. Add IPPO and MAPPO with constrained actions and reproducible training.
6. Evaluate across held-out scenarios, compare paired seeds, and report uncertainty and failure cases.

## Limitations and responsible use

This is a research simulation, not a clinical decision system or operational dispatch tool. Simulated demand and infrastructure damage may not represent affected communities accurately. Model performance depends on data quality, assumptions, and scenario design; results require local validation and consultation before any operational use. Report equity across communities and do not treat missing data as evidence of low need.

## Status

The repository includes a runnable research prototype. It does not claim
empirical model performance or operational calibration to Cyclone Remal.
Geographic positions, demand, infection dynamics, network disruption, and power
parameters in the default simulator are transparent scenario assumptions.

## Runnable prototype

```text
.
├── env.py                 # Gymnasium parallel-action logistics / microgrid environment
├── train_marl.py          # Shared-policy MAPPO variant with centralized value critic
├── evaluate.py            # Paired-seed comparison, metrics, and bar-chart output
├── fetch_data.py          # NASA POWER / OSM requests and data-source catalog generation
├── data_sources.csv       # Public source links, coverage, access type, and intended use
├── data/raw/              # Downloaded data (created by fetch_data.py; not committed)
├── models/                # Trained policy (created by train_marl.py)
├── results/               # Evaluation CSV/JSON and figure (created by evaluate.py)
└── pyproject.toml          # Installable project and runtime dependencies
```

Six agents act simultaneously each hour: three dispatch policies route ORS,
IV fluids, water-purification tablets, and vaccines; three local microgrid
policies manage PV charging, battery use, diesel backup, and cold-chain
temperature. Local observations are noisy and incomplete. The MAPPO-style
trainer shares a categorical actor across agents and learns a centralized value
critic from concatenated agent observations, giving centralized training with
decentralized execution. The comparator is a transparent greedy centralized
dispatch/power heuristic. Both policies use the same simulator and evaluation
seeds; differences in policy actions can still lead to different subsequent
random events.

The simulator exposes configurable environment and scenario assumptions in
`env.py`. It tracks shipment delays and road disruptions, salinity-linked
waterborne disease demand, grid outages, PV/BESS/diesel state, vaccine
temperature excursions, unmet demand, population coverage, and spoilage.
For this prototype, a community counts as covered only after deliveries reach
20% of its initial ORS demand and 20% of its initial water-purification-tablet
demand; this is a simulated service proxy, not a clinical outcome.
Outputs are simulation metrics, not predictions of real clinical outcomes.

## Occupational heat-strain causal framework (separate study)

The occupational study is a separate, observational research framework; it
does not change the medical-logistics simulator's estimand. Its longitudinal
DAG separates NASA weather covariates (air temperature, relative humidity,
solar radiation, and wind) from organizational interventions (work/rest
fraction, shift start, acclimatization, and staffing). Weather, task context,
and prior strain affect current strain and outcomes; current strain also
affects later task assignment and intervention, creating time-varying
confounding. Physiological strain mediates effects on acute illness/injury.

The framework is intentionally transparent about data limits. NASA POWER and
ERA5-HEAT provide ambient gridded exposures, not personal measurements, WBGT,
core temperature, or worker injury records. WHO/ILO publications and NIOSH/ISO
standards provide context and measurement guidance, not a local worker cohort.
`--demo` generates fully synthetic worker, physiology, and injury fields to
exercise the pipeline; those outputs are not empirical findings. Real
estimation requires a locally collected or otherwise valid worker-shift file
containing the required exposure, action, mediator, and binary outcome columns.

### Causal project files

```text
scm_dag.py                  # Longitudinal DAG definition and rendered figure
ltmle_estimator.py          # Group-cross-fitted sequential doubly robust estimator
policy_analysis.py          # MTP dose response, uncertainty, and schedule lookup
fetch_thermal_health_data.py # NASA POWER hourly ingestion and source catalog
causal_data_sources.csv     # Data, API, guidance, and standards provenance
```

### Install and run

```bash
python -m pip install -e .
# Fetch hourly coastal Bangladesh weather and always regenerate the provenance catalog
python fetch_thermal_health_data.py --start 2024-05-20 --end 2024-06-30
# Run one synthetic end-to-end estimate (real weather is used if fetched)
python ltmle_estimator.py --demo --weather data/raw/bangladesh_hourly_weather.csv
# Evaluate work/rest MTPs and write causal results, plots, and optimal schedule CSV
python policy_analysis.py --demo --weather data/raw/bangladesh_hourly_weather.csv
```

To analyze real worker data, supply `--data path/to/worker_shifts.csv` instead
of `--demo`. Required columns are `worker_id`, `timestamp`, `air_temperature_c`,
`relative_humidity_pct`, `solar_radiation_w_m2`, `wind_speed_m_s`,
`work_rest_ratio`, `shift_start_hour`, `acclimatization_status`,
`staffing_density`, `physiological_heat_strain`, `core_temp_c`, `psi`,
`heart_rate_drift`, `dehydration_pct`, and `acute_injury`; `task_intensity` is
also used and defaults only if absent. Work/rest ratio is work minutes divided
by total cycle minutes (45/15 = 0.75; 30/30 = 0.50). The estimator groups
cross-fitting by worker, combines logistic/Lasso, random-forest, and gradient-
boosting nuisance learners, and reports a worker-bootstrap 95% interval for
the sequential DR risk difference. The default MTP shifts starts two hours
earlier, enforces 30/30 cycles above 33°C, increases staffing during strong
solar exposure, and represents an acclimatization program. Its staffing and
capacity constraints are planning assumptions, not validated safe-work limits.

Outputs are written under `results/causal/`, including
`mtp_risk_estimates.csv`, `mtp_dose_response.png`, `scm_dag.png`, and
`optimal_shift_policies.csv`. The schedule table is a research/simulation
lookup, not operational medical or workforce advice. Interpret causal effects
only under consistency, exchangeability, positivity, correct time ordering,
and valid worker-level data assumptions. Inspect adherence and weights for
positivity problems and locally validate all policies before use.

## Coupled hourly IAM benchmark

`iam_engine.py` adds a seeded hourly state shared by resource-allocation and
worker-scheduling policies. It couples scenario-driven surge, tide and rain
inundation; surface salinity and water contamination; road access and grid /
microgrid / vaccine cold-chain state; waterborne illness and medical demand;
and hourly ambient conditions with responder work/rest, strain, core-temperature,
dehydration, and simulated injury fields. Four named community proxies and
three depots are used; locations, hazard profiles, population, disease
transmission, and infrastructure response remain transparent assumptions.
The Remal-like scenarios are not calibrated estimates of measured Remal
inundation or health outcomes.

Both `IAMEngine.state()` and `IAMEngine.observations()` expose the current
simulation state. `benchmark_runner.py` supplies a centralized heuristic, an
SCM/LTMLE-inspired heat-scheduling policy, and an adapter for the repository's
MAPPO actor. Worker records follow the existing LTMLE input schema and are
explicitly marked synthetic; the adaptive schedule is not an estimated causal
policy. Simulation records are not clinical forecasts, dispatch advice, or
observational evidence.

### IAM setup and run

From the repository root, using Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
# Fetch NASA POWER hourly ambient weather and an optional OSM road extract;
# the source catalog is written even when external requests fail.
python fetch_iam_data.py --start 2024-05-20 --end 2024-06-30
# Or generate only the provenance catalog without network access.
python fetch_iam_data.py --catalog-only
# Run baseline, Remal-like compound, and severe grid/road/heat scenarios.
python benchmark_runner.py --horizon 72 --episodes 3 --seed 42
# Train a MAPPO actor on the same IAM, then compare it in the IAM benchmark.
python train_iam_marl.py --episodes 200 --horizon 72 --seed 42
python benchmark_runner.py --horizon 72 --episodes 3 --seed 500 \
  --marl-policy models/iam_mappo_policy.npz
```

Outputs include `iam_data_sources.csv`, optional downloaded files under
`data/raw/`, hourly policy/scenario trajectories in
`results/iam_simulation_results.csv`, aggregated summaries in
`results/iam_simulation_summary.csv`, and explicitly synthetic responder rows
in `results/iam_worker_exposure_synthetic.csv`. The latter can exercise the
existing causal pipeline, for example:

```bash
python ltmle_estimator.py --data results/iam_worker_exposure_synthetic.csv
```

The causal estimator still requires its assumptions and data-quality checks;
synthetic scenario outputs cannot establish real-world causal effects.

### IAM source catalog

`iam_data_sources.csv` records the sources actually used for ambient weather
or event context, along with candidate references that are not yet downloaded
or used as calibrated model inputs.

| Source | Coverage / role | Direct link |
|---|---|---|
| NASA POWER hourly meteorology | Khulna point; weather input when fetched | [NASA POWER API](https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=T2M%2CRH2M%2CALLSKY_SFC_SW_DWN%2CWS10M&community=AG&longitude=89.5&latitude=22.5&start=20240520&end=20240522&format=JSON&time-standard=UTC) |
| OpenStreetMap via Overpass | Current coastal GBM road geometry; optional network-calibration context | [Overpass API](https://overpass-api.de/api/interpreter) |
| HDX Bangladesh roads | Road network and condition attributes; candidate network calibration | [HDX roads](https://data.humdata.org/dataset/2c29f508-b78b-4d84-98f6-04d78219f1cf) |
| HDX / LGED Bangladesh health facilities | Facility locations; candidate depot/facility calibration | [HDX health facilities](https://data.humdata.org/dataset/bangladesh-health-facilities-by-lged) |
| OpenInfraMap Bangladesh | Mapped power plants and lines; candidate grid calibration | [Electricity infrastructure](https://openinframap.org/stats/area/Bangladesh) |
| UN OCHA Bangladesh COD boundaries | Bangladesh administrative-level boundary reference | [HDX dataset resource](https://data.humdata.org/dataset/401d3fae-4262-48c9-891f-461fd776d49b/resource/8989425b-1c58-4407-9d4e-fbd89737295b) |
| WorldPop Bangladesh population counts | 2020, approximately 100 m; candidate population calibration | [WorldPop dataset](https://hub.worldpop.org/geodata/summary?id=25280) |
| Bangladesh Salinity Information System | River salinity by year, district, upazila, and river; calibration reference | [Bangladesh Open Data](https://data.gov.bd/dataset/salinity-information-system/resource/441ba431-1d65-4989-8e94-c3472d1a517e) |
| NOAA IBTrACS v04r01 | Global cyclone best-track archive; track verification reference | [IBTrACS CSV](https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.ALL.list.v04r01.csv) |
| Copernicus EMS Bangladesh flooding report | Bangladesh flood context, May–June 2024; not a downloaded flood footprint | [Copernicus EMS report](https://emergency.copernicus.eu/news/flooding-in-bangladesh-may-to-june-2024/) |
| WHO Global Cholera and AWD Dashboard | Public disease-surveillance reference | [WHO data downloads](https://who-global-cholera-and-awd-dashboard-1-who.hub.arcgis.com/pages/data-download) |
| UNICEF Bangladesh Remal Situation Report No. 5 | Cyclone response context, 9 June 2024 | [UNICEF report](https://www.unicef.org/documents/bangladesh-humanitarian-situation-report-no-5-cyclone-remal-09-june-2024) |

Run `python -m unittest discover -s tests` to execute repository tests,
including IAM determinism, policy interface, provenance schema, and benchmark
output checks.

### Install and run

From the repository root, with Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
python fetch_data.py               # Adds current weather/network context when reachable
python train_marl.py --episodes 200 --horizon 24 --seed 42
python evaluate.py --policy models/mappo_policy.npz --episodes 30 --horizon 24 --seed 500
```

Data ingestion always regenerates `data_sources.csv`; NASA POWER daily weather
and an optional bounded OpenStreetMap road extract are saved under
`data/raw/`. Use `python fetch_data.py --skip-osm` when the Overpass service is
unavailable. The simulator currently retains illustrative route times and
populations: downloaded road geometry is context for future calibration, not a
claim that the evaluation routes on OSM. HDX boundaries, WorldPop, WHO
surveillance, and UNICEF reporting are documented in the source catalog for
transparent spatial/health calibration; the simulator does not infer local
cases or clinical demand from them. Large downloads are not checked into Git.

Training saves the MAPPO policy and `models/training_metrics.csv`. Evaluation
saves per-episode results (`results/evaluation_metrics.csv`), mean metrics
(`results/evaluation_summary.json`), and a latency/coverage/cold-chain
comparison figure (`results/policy_comparison.png`).

## Selected academic references

These publications provide methodological context for the project; they do not
validate its local scenario assumptions, simulated outcomes, or calibration.

- Humanitarian logistics in disaster relief: Kovács, G., & Spens, K. M. (2007).
  “Humanitarian logistics in disaster relief operations.” *International
  Journal of Physical Distribution & Logistics Management*, 37(2), 99–114.
  [https://doi.org/10.1108/09600030710734820](https://doi.org/10.1108/09600030710734820)
- Cooperative multi-agent PPO (including IPPO/MAPPO): Yu, C., et al. (2022).
  “The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games.”
  [arXiv:2103.01955](https://arxiv.org/abs/2103.01955)
- Longitudinal targeted learning with time-dependent confounding: van der Laan,
  M. J., & Gruber, S. (2012). “Targeted minimum loss based estimation of causal
  effects of multiple time point interventions.” *The International Journal of
  Biostatistics*, 8(1).
  [https://doi.org/10.1515/1557-4679.1370](https://doi.org/10.1515/1557-4679.1370)
- Marginal structural models and causal inference: Robins, J. M., Hernán, M. A.,
  & Brumback, B. (2000). “Marginal structural models and causal inference in
  epidemiology.” *Epidemiology*, 11(5), 550–560.
  [https://doi.org/10.1097/00001648-200009000-00011](https://doi.org/10.1097/00001648-200009000-00011)
