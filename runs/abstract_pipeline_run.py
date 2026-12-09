"""Execute the synthetic GBM IAM, heat-strain MTP, and poster workflow."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark_runner import run_benchmark
from iam_engine import IAMEngine
from ltmle_estimator import (
    ACTION_COLUMNS,
    SequentialDREstimator,
    make_demo_cohort,
)
from scenarios import scenario_suite
from train_iam_marl import train as train_marl


class OrganizationalMTP:
    """A single-action intervention with its own observed-policy adherence rule."""

    descriptions = {
        "work_rest_ratio": "Cap hot-shift work fraction at 0.50 (30/30 work-rest)",
        "shift_start_time": "Move shift start two hours earlier, no earlier than 04:00",
        "acclimatization_status": "Set acclimatization-program status to 1",
        "staffing_density": "Raise staffing density to at least 1.20 in high solar load",
    }

    def __init__(self, domain: str):
        if domain not in self.descriptions:
            raise ValueError(f"Unknown organizational MTP domain: {domain}")
        self.domain = domain
        self.label = f"mtp_{domain}"

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        target = frame.loc[:, ACTION_COLUMNS].astype(float).copy()
        if self.domain == "work_rest_ratio":
            hot = frame["air_temperature_c"].to_numpy() > 33.0
            target["work_rest_ratio"] = np.where(
                hot, np.minimum(target["work_rest_ratio"], 0.5), target["work_rest_ratio"]
            )
        elif self.domain == "shift_start_time":
            target["shift_start_hour"] = np.maximum(
                4.0, target["shift_start_hour"] - 2.0
            )
        elif self.domain == "acclimatization_status":
            target["acclimatization_status"] = 1.0
        elif self.domain == "staffing_density":
            high_solar = frame["solar_radiation_w_m2"].to_numpy() >= 650.0
            target["staffing_density"] = np.where(
                high_solar,
                np.maximum(target["staffing_density"], 1.2),
                target["staffing_density"],
            )
        return target

    def adherence(self, frame: pd.DataFrame) -> np.ndarray:
        if self.domain == "work_rest_ratio":
            hot = frame["air_temperature_c"].to_numpy() > 33.0
            return (
                (~hot) | (frame["work_rest_ratio"].to_numpy() <= 0.525)
            ).astype(int)
        if self.domain == "shift_start_time":
            return (frame["shift_start_hour"].to_numpy() <= 6.0).astype(int)
        if self.domain == "acclimatization_status":
            return (frame["acclimatization_status"].to_numpy() >= 0.5).astype(int)
        high_solar = frame["solar_radiation_w_m2"].to_numpy() >= 650.0
        return (
            (~high_solar) | (frame["staffing_density"].to_numpy() >= 1.2)
        ).astype(int)


def _episode_metrics(rows: list[dict[str, Any]], horizon: int) -> dict[str, float]:
    rows = sorted(rows, key=lambda row: int(row["hour"]))
    last = rows[-1]
    restored_run = 0
    restoration_hour = math.nan
    cold_chain_disrupted = False
    for row in rows:
        if float(row["regional_cold_chain_in_range"]) < 1:
            cold_chain_disrupted = True
            restored_run = 0
        elif cold_chain_disrupted:
            restored_run += 1
            if restored_run == 3:
                restoration_hour = float(int(row["hour"]) - 2)
                break
    raw_latency = last["mean_delivery_latency_hours"]
    mean_latency = (
        float(raw_latency)
        if float(last["delivery_latency_observed"]) >= 1
        else math.nan
    )
    return {
        "mean_flood_depth_m": float(
            np.mean([float(row["mean_flood_depth_m"]) for row in rows])
        ),
        "max_flood_depth_m": float(
            max(float(row["max_flood_depth_m"]) for row in rows)
        ),
        "proxy_coastal_inland_reach_km": float(
            max(row["proxy_coastal_inland_reach_km"] for row in rows)
        ),
        "mean_salinity_ppt": float(
            np.mean([float(row["mean_salinity_ppt"]) for row in rows])
        ),
        "mean_road_access": float(
            np.mean([float(row["mean_road_access"]) for row in rows])
        ),
        "modeled_road_isolation_fraction": float(
            np.mean([float(row["isolated_union_fraction"]) for row in rows])
        ),
        "assumed_care_deprivation_fraction": float(
            last["assumed_care_deprivation_fraction"]
        ),
        "care_coverage_proxy_fraction": float(last["care_coverage_proxy_fraction"]),
        "mean_grid_available_fraction": float(
            np.mean([float(row["grid_available_fraction"]) for row in rows])
        ),
        "cold_chain_uptime_fraction": float(last["cold_chain_uptime"]),
        "cold_chain_disrupted": float(
            any(float(row["regional_cold_chain_in_range"]) < 1 for row in rows)
        ),
        "hours_to_3h_regional_cold_chain_restoration": restoration_hour,
        "mean_delivery_latency_hours": mean_latency,
        "modeled_infections_at_horizon": float(last["infections"]),
        "unmet_demand_units_at_horizon": float(last["unmet_demand"]),
        "delivered_units_at_horizon": float(last["total_delivered_units"]),
        "vaccine_spoilage_units_at_horizon": float(last["vaccine_spoilage"]),
        "mean_worker_heat_strain_at_horizon": float(last["mean_worker_strain"]),
        "horizon_hours": float(horizon),
    }


def _run_marl_benchmark(
    seed: int,
    horizon: int,
    episodes: int,
    training_episodes: int,
) -> pd.DataFrame:
    with tempfile.TemporaryDirectory(prefix="gbm_abstract_pipeline_") as temporary:
        temporary_path = Path(temporary)
        policy_path = train_marl(
            episodes=training_episodes,
            horizon_hours=horizon,
            seed=seed,
            output=temporary_path / "iam_mappo_policy.npz",
        )
        raw_path, _, _ = run_benchmark(
            scenarios=scenario_suite(horizon, seed),
            seed=seed + 500,
            episodes=episodes,
            horizon_hours=horizon,
            marl_policy_path=policy_path,
            output_dir=temporary_path / "benchmark",
        )
        with raw_path.open(newline="", encoding="utf-8") as file:
            raw_rows = list(csv.DictReader(file))

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = (row["scenario"], row["policy"], int(row["episode"]))
        grouped.setdefault(key, []).append(row)
    episode_rows = []
    for (scenario, policy, episode), rows in grouped.items():
        metrics = _episode_metrics(rows, horizon)
        episode_rows.append(
            {"scenario": scenario, "policy": policy, "episode": episode, **metrics}
        )

    detail = pd.DataFrame(episode_rows)
    metric_names = [name for name in detail.columns if name not in ("scenario", "policy", "episode")]
    summary = (
        detail.groupby(["scenario", "policy"], as_index=False)[metric_names]
        .mean(numeric_only=True)
        .rename(
            columns={
                "mean_flood_depth_m": "mean_flood_depth_m",
                "mean_salinity_ppt": "mean_surface_salinity_ppt",
                "mean_delivery_latency_hours": "mean_delivery_latency_hours",
                "care_coverage_proxy_fraction": "care_coverage_proxy_fraction",
                "cold_chain_uptime_fraction": "cold_chain_uptime_fraction",
            }
        )
    )
    episode_counts = (
        detail.groupby(["scenario", "policy"])["episode"]
        .nunique()
        .reset_index(name="episodes")
    )
    summary = summary.merge(episode_counts, on=["scenario", "policy"])
    summary["synthetic_simulation"] = True
    return summary


def _run_causal_mtp(
    output: Path, seed: int, workers: int, periods: int, folds: int, bootstrap: int
) -> pd.DataFrame:
    cohort = make_demo_cohort(seed=seed, workers=workers, periods=periods)
    estimator = SequentialDREstimator(folds=folds, seed=seed)
    records = []
    domains = (
        "work_rest_ratio",
        "shift_start_time",
        "acclimatization_status",
        "staffing_density",
    )
    for domain in domains:
        policy = OrganizationalMTP(domain)
        result = estimator.estimate(cohort, policy, bootstrap=bootstrap)
        records.append(
            {
                "mtp_domain": domain,
                "policy": result["policy"],
                "intervention": OrganizationalMTP.descriptions[domain],
                "estimated_policy_injury_risk": result["risk"],
                "observed_worker_injury_risk": result["observed_risk"],
                "risk_difference": result["risk_difference"],
                "risk_difference_ci_lower": result["risk_difference_ci_lower"],
                "risk_difference_ci_upper": result["risk_difference_ci_upper"],
                "risk_reduction": result["risk_reduction"],
                "workers": result["n_workers"],
                "worker_shifts": result["n_shifts"],
                "policy_adherence_rate": result["adherence_rate"],
                "maximum_cumulative_weight": result["max_weight"],
                "crossfit_folds": folds,
                "worker_bootstrap_replicates": bootstrap,
                "synthetic_data": result["synthetic_data"],
                "interpretation": "Synthetic cohort estimate; not an empirical causal effect",
            }
        )
    effects = pd.DataFrame(records)
    effects.to_csv(output, index=False)
    return effects


def _save_charts(metrics: pd.DataFrame, effects: pd.DataFrame, poster_dir: Path) -> None:
    palette = {
        "centralized_heuristic": "#64748b",
        "scm_ltmle_heat_schedule": "#0f766e",
        "mappo_plus_heat_schedule": "#b45309",
    }
    scenarios = ["baseline", "remal_like_compound", "severe_grid_road_heat_stress"]
    scenario_labels = ["Baseline", "Remal-like", "Severe stress"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    central = metrics[metrics["policy"] == "centralized_heuristic"].set_index("scenario")
    flood_values = [central.loc[name, "mean_flood_depth_m"] for name in scenarios]
    infection_values = [
        central.loc[name, "modeled_infections_at_horizon"] for name in scenarios
    ]
    axes[0].bar(scenario_labels, flood_values, color="#2563eb")
    axes[0].set_ylabel("Mean modeled flood depth (m)")
    axes[0].set_title("Compound hazard")
    axes[1].bar(scenario_labels, infection_values, color="#dc2626")
    axes[1].set_ylabel("Modeled infection-state total (synthetic)")
    axes[1].set_title("Waterborne outbreak proxy")
    fig.suptitle("Scenario hazard and outbreak proxies — simulation only")
    fig.tight_layout()
    fig.savefig(poster_dir / "fig1_hazard_outbreak.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ordered = effects.sort_values("risk_difference")
    y = np.arange(len(ordered))
    point = ordered["risk_difference"].to_numpy()
    lower = point - ordered["risk_difference_ci_lower"].to_numpy()
    upper = ordered["risk_difference_ci_upper"].to_numpy() - point
    ax.errorbar(point, y, xerr=np.vstack([lower, upper]), fmt="o", capsize=4, color="#a43c36")
    ax.axvline(0, color="#475569", linestyle="--", linewidth=1)
    ax.set_yticks(y, ordered["mtp_domain"].str.replace("_", " "))
    ax.set_xlabel("Risk difference in synthetic worker cohort (95% worker-bootstrap CI)")
    ax.set_title("Cross-fitted longitudinal sequential DR estimates\n(single-domain organizational MTPs)")
    fig.tight_layout()
    fig.savefig(poster_dir / "fig2_ltmle_heat_strain.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    remal = metrics[metrics["scenario"] == "remal_like_compound"]
    policies = list(palette)
    labels = ["Centralized", "Heat schedule", "MAPPO + heat schedule"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    x = np.arange(len(policies))
    width = 0.36
    latency = [float(remal.loc[remal["policy"] == p, "mean_delivery_latency_hours"].iloc[0]) for p in policies]
    uptime = [float(remal.loc[remal["policy"] == p, "cold_chain_uptime_fraction"].iloc[0]) for p in policies]
    axes[0].bar(x, latency, color=[palette[p] for p in policies])
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].set_ylabel("Delivered-unit-weighted latency (hours)")
    axes[0].set_title("Delivery latency")
    axes[1].bar(x, uptime, color=[palette[p] for p in policies])
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1].set_ylabel("Share of depot-hours in 2–8 °C")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Cold-chain uptime")
    fig.suptitle("Remal-like compound scenario — simulated policy comparison")
    fig.tight_layout()
    fig.savefig(poster_dir / "fig3_marl_coldchain_latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(scenarios))
    width = 0.24
    for index, policy in enumerate(policies):
        values = (
            metrics[metrics["policy"] == policy]
            .set_index("scenario")
            .loc[scenarios, "care_coverage_proxy_fraction"]
        )
        ax.bar(x + (index - 1) * width, values, width, label=labels[index], color=palette[policy])
    ax.set_xticks(x, scenario_labels)
    ax.set_ylabel("Communities meeting the 20% ORS + water-tablet service threshold")
    ax.set_ylim(0, 1.05)
    ax.set_title("Community care-coverage proxy (not a clinical outcome)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(poster_dir / "fig4_care_coverage_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _poster_table(metrics: pd.DataFrame) -> str:
    subset = metrics[
        (metrics["scenario"] == "remal_like_compound")
        & metrics["policy"].isin(
            ["centralized_heuristic", "mappo_plus_heat_schedule"]
        )
    ].set_index("policy")
    rows = []
    for policy, label in (
        ("centralized_heuristic", "Centralized heuristic"),
        ("mappo_plus_heat_schedule", "MAPPO + heat schedule"),
    ):
        row = subset.loc[policy]
        restoration = row["hours_to_3h_regional_cold_chain_restoration"]
        if row["cold_chain_disrupted"] < 0.5:
            restoration_text = "not disrupted"
        else:
            restoration_text = "not restored" if pd.isna(restoration) else f"{restoration:.1f} h"
        rows.append(
            f"{label} & {row['mean_delivery_latency_hours']:.2f} h & "
            f"{100 * row['care_coverage_proxy_fraction']:.1f}\\% & "
            f"{100 * row['cold_chain_uptime_fraction']:.1f}\\% & "
            f"{restoration_text} \\\\"
        )
    return "\n".join(rows)


def _write_poster(poster_path: Path, metrics: pd.DataFrame) -> None:
    metric_table = _poster_table(metrics)
    text = r"""\documentclass[a0paper,portrait]{tikzposter}
\usepackage[utf8]{inputenc}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{textcomp}
\usetheme{Rays}
\usecolorstyle{Australia}
\title{Coupled Simulation of Cyclone Response, Heat-Strain Policies, and Medical Cold-Chain Logistics in the GBM Delta}
\author{Research simulation — synthetic model outputs}
\institute{Ganges--Brahmaputra--Meghna (GBM) Delta | Cyclone Remal-inspired scenario}
\begin{document}
\maketitle
\block{Study question and scope}{
Can a coupled hourly Integrated Assessment Model (IAM), longitudinal heat-strain causal framework, and multi-agent medical logistics simulator help evaluate response options for compound cyclone, monsoon, tide, heat, and infrastructure disruption?

\textbf{Status:} Reproducible simulation exercise only. All displayed outcomes are synthetic model outputs or explicit scenario assumptions. The available repository does not include historical spatial damage calibration data or a local worker cohort; no empirical effects, statistical proof, clinical predictions, or operational recommendations are claimed.
}
\begin{columns}
\column{0.49}
\block{Hazard and disease model}{
\includegraphics[width=\linewidth]{fig1_hazard_outbreak.png}
The IAM evolves surge/tide/rain inundation, surface salinity, water contamination, road access, grid outages, disease-state totals, and demands for ORS, IV fluids, water-purification tablets, and vaccines. The generic waterborne-infection state is motivated by Vibrio cholerae and acute watery diarrhea (AWD), but has no pathogen-specific transmission or clinical calibration. The Remal-like scenario assumes 82\% conventional-care deprivation; this is an input assumption, not a simulator estimate. Community-location proxies span up to 47 km inland; this is not a measured inundation footprint.
}
\block{Causal heat-strain design}{
\includegraphics[width=\linewidth]{fig2_ltmle_heat_strain.png}
Weather is represented by distinct exogenous constituents: air temperature, relative humidity, solar radiation, and wind. Organizational interventions are evaluated separately for work/rest ratio, shift start, acclimatization, and staffing density; physiological heat strain mediates effects on acute injury. Estimates use group cross-fitting and worker-level bootstrap intervals on a generated cohort. Intervals quantify resampling variation under the synthetic data-generating process, not real-worker uncertainty.
}
\column{0.49}
\block{Medical logistics and microgrids}{
\includegraphics[width=\linewidth]{fig3_marl_coldchain_latency.png}
MAPPO is compared with a centralized heuristic and a schedule-aware heuristic across baseline, Remal-like compound, and severe stress-test scenarios. Supply coverage is a service proxy: a community qualifies after receiving at least 20\% of initial ORS and water-tablet demand. Cold-chain uptime is the share of depot-hours within 2--8\,\textdegree C; restoration is the first hour of three consecutive hours when every depot is in range.
}
\block{Key Remal-like simulation results}{
\begin{center}
\renewcommand{\arraystretch}{1.35}
\begin{tabular}{lrrrr}
\toprule
Policy & Delivery latency & Coverage proxy & Cold-chain uptime & 3-h restoration \\
\midrule
__METRIC_TABLE__
\bottomrule
\end{tabular}
\end{center}
\includegraphics[width=\linewidth]{fig4_care_coverage_comparison.png}
}
\block{Interpretation and limitations}{
These descriptive outputs are generated by explicit, simplified scenario assumptions; they are not calibrated to historical damage records or validated disease, worker-injury, access, or grid data. MAPPO training and evaluation use the same simulator family and a limited seed set, so performance is exploratory and may be optimistic. No claim of statistically significant improvement or “proof” is supported. Local data, independent validation, uncertainty analysis, and community consultation are prerequisites for any real-world interpretation.
}
\block{Reproducibility}{
Run from the repository root: \texttt{python runs/abstract\_pipeline\_run.py}. Poster source: \texttt{poster\_out/gbm\_marl\_poster.tex}; compile from \texttt{poster\_out/} with \texttt{pdflatex gbm\_marl\_poster.tex}. Metrics and run assumptions are in \texttt{results/metrics\_summary.csv}, \texttt{results/causal\_mtp\_effects.csv}, and \texttt{results/run\_report.md}.
}
\end{columns}
\end{document}
"""
    poster_path.write_text(text.replace("__METRIC_TABLE__", metric_table), encoding="utf-8")


def _write_report(
    report_path: Path,
    metrics: pd.DataFrame,
    effects: pd.DataFrame,
    seed: int,
    horizon: int,
    episodes: int,
    training_episodes: int,
) -> None:
    remal = metrics[metrics["scenario"] == "remal_like_compound"].set_index("policy")
    rows = []
    for policy in (
        "centralized_heuristic",
        "scm_ltmle_heat_schedule",
        "mappo_plus_heat_schedule",
    ):
        row = remal.loc[policy]
        restoration = row["hours_to_3h_regional_cold_chain_restoration"]
        if row["cold_chain_disrupted"] < 0.5:
            restored = "not disrupted"
        else:
            restored = "not restored" if pd.isna(restoration) else f"{restoration:.2f} h"
        rows.append(
            f"| {policy} | {row['mean_delivery_latency_hours']:.2f} | "
            f"{row['care_coverage_proxy_fraction']:.3f} | "
            f"{row['cold_chain_uptime_fraction']:.3f} | {restored} | "
            f"{row['modeled_infections_at_horizon']:.2f} |"
        )
    causal_rows = [
        f"| {row.mtp_domain} | {row.risk_difference:+.4f} | "
        f"[{row.risk_difference_ci_lower:+.4f}, {row.risk_difference_ci_upper:+.4f}] | "
        f"{row.policy_adherence_rate:.3f} |"
        for row in effects.itertuples()
    ]
    report = f"""# Abstract pipeline run report

## Status and interpretation

Completed a seeded end-to-end simulation run. **Every result below is synthetic and exploratory, not an empirical estimate or forecast.** The Remal-like and severe cases are scenario assumptions; this repository does not include historical spatial damage records for calibration or a local occupational cohort. In particular, the 82% conventional-care deprivation in the Remal-like scenario is configured from the abstract and is not an output inferred from data. No statistical-significance or proof claim is made.

The four named community proxies have inland distances up to 47 km. This distance describes the model's spatial proxy extent, not observed inundation. Care coverage is operationalized as the share of communities receiving at least 20% of initial ORS and water-tablet demand, per the repository's existing service proxy; it is not clinical care coverage.

The IAM's generic waterborne-infection state is a scenario proxy motivated by *Vibrio cholerae* and acute watery diarrhea (AWD); pathogen-specific transmission, clinical outcomes, and outbreak calibration are not represented.

## Run configuration

- Random seed: {seed}
- Horizon: {horizon} hourly steps
- Independent evaluation episodes per scenario/policy: {episodes}
- MAPPO training episodes: {training_episodes}
- Scenarios: baseline, Remal-like compound, severe grid/road/heat stress
- Causal cohort: generated synthetic worker-shift data with {int(effects['workers'].iloc[0])} workers and {int(effects['worker_shifts'].iloc[0])} shifts
- Causal estimation: group cross-fitting ({int(effects['crossfit_folds'].iloc[0])} folds), cross-fitted nuisance learners (regularized regression, random forest, gradient boosting), and worker bootstrap ({int(effects['worker_bootstrap_replicates'].iloc[0])} replicates)
- Thermal weather constituents retained separately: air temperature, relative humidity, solar radiation, and wind speed
- Heat-strain mediator and acute injury outcome: physiological heat-strain fields and synthetic binary injury outcomes
- MAPPO supplies: ORS, IV fluids, water-purification tablets, vaccines; microgrid cold-chain evaluated at 2--8 °C

## Remal-like comparison

Means across evaluation episodes. Delivery latency is delivered-unit-weighted; cold-chain uptime is the share of depot-hours in range. Three-hour restoration is the first hour of any three consecutive hours in which all depots are in range.

| Policy | Mean delivery latency (h) | Care-coverage proxy | Cold-chain uptime | 3-h restoration | Infection-state total |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

`results/metrics_summary.csv` contains all policy/scenario aggregates, including flood depth, salinity, road isolation, assumed care deprivation, delivery, unmet demand, vaccine spoilage, and worker strain.

## Synthetic longitudinal MTP estimates

| MTP domain | Risk difference | 95% worker-bootstrap interval | Observed policy adherence |
|---|---:|---:|---:|
{chr(10).join(causal_rows)}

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
"""
    report_path.write_text(report, encoding="utf-8")


def run_pipeline(
    seed: int = 42,
    horizon: int = 72,
    episodes: int = 5,
    training_episodes: int = 12,
    workers: int = 48,
    periods: int = 6,
    folds: int = 3,
    bootstrap: int = 100,
) -> None:
    if min(horizon, episodes, training_episodes, workers, periods, folds) < 1:
        raise ValueError("Run sizes must be positive.")
    results_dir = ROOT / "results"
    poster_dir = ROOT / "poster_out"
    results_dir.mkdir(parents=True, exist_ok=True)
    poster_dir.mkdir(parents=True, exist_ok=True)

    metrics = _run_marl_benchmark(seed, horizon, episodes, training_episodes)
    metrics.to_csv(results_dir / "metrics_summary.csv", index=False)
    metrics = pd.read_csv(results_dir / "metrics_summary.csv")
    effects = _run_causal_mtp(
        results_dir / "causal_mtp_effects.csv",
        seed,
        workers,
        periods,
        folds,
        bootstrap,
    )
    effects = pd.read_csv(results_dir / "causal_mtp_effects.csv")
    _save_charts(metrics, effects, poster_dir)
    _write_poster(poster_dir / "gbm_marl_poster.tex", metrics)
    _write_report(
        results_dir / "run_report.md",
        metrics,
        effects,
        seed,
        horizon,
        episodes,
        training_episodes,
    )
    print(f"Saved metrics: {results_dir / 'metrics_summary.csv'}")
    print(f"Saved causal MTP effects: {results_dir / 'causal_mtp_effects.csv'}")
    print(f"Saved run report: {results_dir / 'run_report.md'}")
    print(f"Saved poster figures and A0 LaTeX source in {poster_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=72)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--training-episodes", type=int, default=12)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--periods", type=int, default=6)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=100)
    args = parser.parse_args()
    run_pipeline(
        seed=args.seed,
        horizon=args.horizon,
        episodes=args.episodes,
        training_episodes=args.training_episodes,
        workers=args.workers,
        periods=args.periods,
        folds=args.folds,
        bootstrap=args.bootstrap,
    )


if __name__ == "__main__":
    main()
