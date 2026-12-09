# Abstract pipeline run report

## Status and interpretation

Completed a seeded end-to-end simulation run. **Every result below is synthetic and exploratory, not an empirical estimate or forecast.** The Remal-like and severe cases are scenario assumptions; this repository does not include historical spatial damage records for calibration or a local occupational cohort. In particular, the 82% conventional-care deprivation in the Remal-like scenario is configured from the abstract and is not an output inferred from data. No statistical-significance or proof claim is made.

The four named community proxies have inland distances up to 47 km. This distance describes the model's spatial proxy extent, not observed inundation. Care coverage is operationalized as the share of communities receiving at least 20% of initial ORS and water-tablet demand, per the repository's existing service proxy; it is not clinical care coverage.

## Run configuration

- Random seed: 42
- Horizon: 12 hourly steps
- Independent evaluation episodes per scenario/policy: 1
- MAPPO training episodes: 1
- Scenarios: baseline, Remal-like compound, severe grid/road/heat stress
- Causal cohort: generated synthetic worker-shift data with 12 workers and 24 shifts
- Causal estimation: group cross-fitting (2 folds), cross-fitted nuisance learners (regularized regression, random forest, gradient boosting), and worker bootstrap (5 replicates)
- Thermal weather constituents retained separately: air temperature, relative humidity, solar radiation, and wind speed
- Heat-strain mediator and acute injury outcome: physiological heat-strain fields and synthetic binary injury outcomes
- MAPPO supplies: ORS, IV fluids, water-purification tablets, vaccines; microgrid cold-chain evaluated at 2--8 °C

## Remal-like comparison

Means across evaluation episodes. Delivery latency is delivered-unit-weighted; cold-chain uptime is the share of depot-hours in range. Three-hour restoration is the first hour of any three consecutive hours in which all depots are in range.

| Policy | Mean delivery latency (h) | Care-coverage proxy | Cold-chain uptime | 3-h restoration | Infection-state total |
|---|---:|---:|---:|---:|---:|
| centralized_heuristic | nan | 0.000 | 1.000 | not disrupted | 25.63 |
| scm_ltmle_heat_schedule | nan | 0.000 | 1.000 | not disrupted | 25.63 |
| mappo_plus_heat_schedule | nan | 0.000 | 1.000 | not disrupted | 25.63 |

`results/metrics_summary.csv` contains all policy/scenario aggregates, including flood depth, salinity, road isolation, assumed care deprivation, delivery, unmet demand, vaccine spoilage, and worker strain.

## Synthetic longitudinal MTP estimates

| MTP domain | Risk difference | 95% worker-bootstrap interval | Observed policy adherence |
|---|---:|---:|---:|
| work_rest_ratio | +0.0000 | [+0.0000, +0.0000] | 1.000 |
| shift_start_time | +0.0000 | [+0.0000, +0.0000] | 0.417 |
| acclimatization_status | +0.0000 | [+0.0000, +0.0000] | 0.333 |
| staffing_density | +0.0000 | [+0.0000, +0.0000] | 1.000 |

These are method-pipeline checks under the synthetic data-generating process, not estimates of effects among South Asian outdoor laborers. Interpretability depends on the estimator's assumptions; real estimation needs a valid worker-shift dataset and positivity/diagnostic assessment.

## Generated files

- `results/metrics_summary.csv`
- `results/causal_mtp_effects.csv`
- `poster_out/fig1_hazard_outbreak.png`
- `poster_out/fig2_ltmle_heat_strain.png`
- `poster_out/fig3_marl_coldchain_latency.png`
- `poster_out/fig4_care_coverage_comparison.png`
- `poster_out/gbm_marl_poster.tex`

Compile the poster with `cd poster_out && pdflatex gbm_marl_poster.tex` (requires a LaTeX installation with `tikzposter`).
