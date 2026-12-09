"""Dose-response and Modified Treatment Policy analysis for the heat-strain SCM."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ltmle_estimator import (
    ACTION_COLUMNS,
    ModifiedTreatmentPolicy,
    SequentialDREstimator,
    load_worker_data,
    make_demo_cohort,
)
from scm_dag import draw_dag


def _capacity_proxy(
    temperature: float,
    humidity: float,
    work_fraction: float,
    start_hour: float,
    staffing_density: float,
    acclimatized: float,
    wind_speed: float,
) -> float:
    """Transparent planning proxy, not a validated fatigue-safe capacity limit."""
    heat_penalty = max(0.0, temperature - 28.0) * 0.012
    humidity_penalty = max(0.0, humidity - 50.0) * 0.0007
    wind_credit = min(max(wind_speed, 0.0), 6.0) * 0.006
    schedule_penalty = max(0.0, work_fraction - 0.5) * 0.22
    late_start_penalty = max(0.0, start_hour - 5.0) * 0.012
    staffing_credit = min(max(staffing_density - 1.0, 0.0), 0.8) * 0.08
    acclimatization_credit = 0.06 * acclimatized
    return float(
        np.clip(
            1 - heat_penalty - humidity_penalty - schedule_penalty - late_start_penalty
            + staffing_credit + acclimatization_credit + wind_credit,
            0,
            1,
        )
    )


def analyze_policies(
    data: pd.DataFrame,
    output_dir: str | Path = "results/causal",
    seed: int = 42,
    bootstrap: int = 300,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    estimator = SequentialDREstimator(folds=5, seed=seed)
    policies = [
        ModifiedTreatmentPolicy(work_fraction_cap=ratio, label=f"30-30_cap_{ratio:.2f}")
        for ratio in np.linspace(0.5, 0.8, 7)
    ]
    policy_results = []
    worker_effects = {}
    for policy in policies:
        result = estimator.estimate(data, policy, bootstrap=bootstrap)
        worker_effects[policy.label] = result.pop("_worker_effects")
        result.pop("_worker_scores", None)
        policy_results.append(result)
    results = pd.DataFrame(policy_results)
    results.to_csv(output / "mtp_risk_estimates.csv", index=False)

    figure, ax = plt.subplots(figsize=(8, 5))
    ax.plot(results["policy"], results["risk"], marker="o", color="#a43c36", label="Estimated policy risk")
    ax.fill_between(
        np.arange(len(results)),
        results["risk_difference_ci_lower"] + results["observed_risk"],
        results["risk_difference_ci_upper"] + results["observed_risk"],
        color="#a43c36",
        alpha=0.16,
        label="95% worker-bootstrap CI for risk difference (shifted by observed risk)",
    )
    ax.axhline(results["observed_risk"].mean(), color="gray", linestyle="--", label="Observed risk")
    ax.set_xticks(np.arange(len(results)), results["policy"], rotation=30, ha="right")
    ax.set_ylabel("Estimated acute injury risk")
    ax.set_xlabel("Maximum work fraction on hot shifts")
    ax.set_title("Cross-fitted longitudinal sequential DR policy dose-response")
    ax.legend(fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(output / "mtp_dose_response.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    schedule_rows = []
    for temperature in (30.0, 32.0, 33.0, 35.0, 38.0, 40.0):
        for humidity in (50.0, 70.0, 90.0):
            for wind in (1.0, 3.0, 5.0):
                for solar in (200.0, 500.0, 700.0, 900.0):
                    candidates = []
                    for ratio in (0.5, 0.6, 0.7, 0.8):
                        for start_hour in (4.0, 5.0, 6.0):
                            staffing = 1.25 if solar >= 650 else 1.0
                            capacity = _capacity_proxy(
                                temperature, humidity, ratio, start_hour, staffing, 1.0, wind
                            )
                            risk_row = results.iloc[
                                (
                                    results["policy"].str.split("_").str[-1].astype(float)
                                    - ratio
                                ).abs().argmin()
                            ]
                            candidates.append(
                                {
                                    "air_temperature_c": temperature,
                                    "relative_humidity_pct": humidity,
                                    "solar_radiation_w_m2": solar,
                                    "wind_speed_m_s": wind,
                                    "work_rest_ratio": ratio,
                                    "work_minutes_per_60": int(round(ratio * 60)),
                                    "rest_minutes_per_60": int(round((1 - ratio) * 60)),
                                    "shift_start_hour_local": start_hour,
                                    "staffing_density_relative": staffing,
                                    "acclimatization_program": 1,
                                    "sample_average_policy_risk": float(risk_row["risk"]),
                                    "estimated_risk_difference": float(risk_row["risk_difference"]),
                                    "risk_difference_ci_lower": float(
                                        risk_row["risk_difference_ci_lower"]
                                    ),
                                    "risk_difference_ci_upper": float(
                                        risk_row["risk_difference_ci_upper"]
                                    ),
                                    "capacity_proxy": capacity,
                                    "minimum_capacity_proxy": 0.65,
                                    "synthetic_data": bool(results["synthetic_data"].all()),
                                }
                            )
                    feasible = [row for row in candidates if row["capacity_proxy"] >= 0.65]
                    schedule_rows.append(
                        min(
                            feasible or candidates,
                            key=lambda row: row["sample_average_policy_risk"],
                        )
                    )
    schedule = pd.DataFrame(schedule_rows)
    schedule.to_csv(output / "optimal_shift_policies.csv", index=False)
    draw_dag(output / "scm_dag.png")
    return results, schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Worker-shift CSV.")
    parser.add_argument("--demo", action="store_true", help="Use a generated synthetic cohort.")
    parser.add_argument("--weather", type=Path, help="Optional fetched NASA POWER weather CSV for demo.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/causal"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=300)
    arguments = parser.parse_args()
    if arguments.demo == bool(arguments.data):
        parser.error("Choose exactly one of --demo or --data.")
    data = make_demo_cohort(arguments.weather, seed=arguments.seed) if arguments.demo else load_worker_data(arguments.data)
    results, schedule = analyze_policies(data, arguments.output_dir, arguments.seed, arguments.bootstrap)
    print(f"Saved {len(results)} MTP estimates and {len(schedule)} schedule rows to {arguments.output_dir}")
    print("Interpret all estimates under observational assumptions; synthetic demo output is not empirical evidence.")


if __name__ == "__main__":
    main()
