"""Run reproducible policy comparisons on shared hourly IAM scenarios."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from iam_engine import (
    COMMUNITIES,
    DEPOTS,
    DEPOT_COMMUNITY_HOURS,
    IAMEngine,
)
from scenarios import IAMScenario, scenario_suite

Policy = Callable[[IAMEngine], dict[str, Any]]
PRIORITY = np.array([1.45, 1.65, 1.35, 0.45])
SHIPMENT_SIZES = (1, 2, 4, 8)


def centralized_actions(engine: IAMEngine) -> dict[str, Any]:
    """Greedy demand-, access-, priority-, and distance-weighted allocation."""
    shipments = np.zeros((3, 4, 4), dtype=float)
    remaining = engine.demand.copy()
    for depot in range(3):
        scores = (
            remaining
            * PRIORITY[None, :]
            * engine.road_access[depot, :, None]
            / (DEPOT_COMMUNITY_HOURS[depot, :, None] + 1.0)
        )
        scores *= (engine.inventory[depot] > 0)[None, :]
        community, commodity = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[community, commodity] <= 0:
            continue
        available = min(
            remaining[community, commodity], engine.inventory[depot, commodity]
        )
        size = max((value for value in SHIPMENT_SIZES if value <= max(available, 1)), default=1)
        shipments[depot, community, commodity] = min(size, available)
        remaining[community, commodity] -= shipments[depot, community, commodity]

    power_modes = np.zeros(3, dtype=int)
    for depot in range(3):
        if engine.cold_room_c[depot] > 6.2:
            power_modes[depot] = 2 if engine.battery_kwh[depot] >= 0.7 else 3
        elif engine.hour % 24 in range(8, 17) and engine.battery_kwh[depot] < 11.5:
            power_modes[depot] = 1
    return {
        "shipments": shipments,
        "power_modes": power_modes,
        "work_rest_ratio": np.full(3, 0.75),
        "staffing_density": np.ones(3),
        "shift_start_hour": np.full(3, 8.0),
    }


def scm_ltmle_schedule_actions(engine: IAMEngine) -> dict[str, Any]:
    """Pair centralized logistics with an adaptive, simulation-only heat schedule."""
    actions = centralized_actions(engine)
    temperature = engine.last_weather["air_temperature_c"]
    ratios = np.full(3, 0.75 if temperature < 32.0 else 0.5)
    staffing = np.full(3, 1.0 if temperature < 32.0 else 1.15)
    actions["shift_start_hour"] = np.full(3, 7.0 if temperature < 32.0 else 6.0)
    depot_strain = engine.worker_strain.reshape(len(DEPOTS), -1).max(axis=1)
    ratios = np.where(depot_strain > 0.35, np.minimum(ratios, 0.45), ratios)
    actions["work_rest_ratio"] = ratios
    actions["staffing_density"] = staffing
    return actions


def mappo_policy_actions(engine: IAMEngine, policy: Any) -> dict[str, Any]:
    """Adapt the repository's trained MAPPO actor to the IAM shared state."""
    observations = engine.observations()
    agent_names = [f"dispatch_{depot}" for depot in DEPOTS] + [
        f"microgrid_{depot}" for depot in DEPOTS
    ]
    batch = np.stack([observations[name] for name in agent_names])
    actions, _ = policy.act(batch, deterministic=True)
    return decode_mappo_actions(engine, actions)


def decode_mappo_actions(engine: IAMEngine, actions: np.ndarray) -> dict[str, Any]:
    """Translate six repository MAPPO action vectors into IAM policy controls."""
    if actions.shape != (6, 3):
        raise ValueError("MAPPO policy returned an action array with an incompatible shape")
    shipments = np.zeros((3, 4, 4), dtype=float)
    for depot, action in enumerate(actions[:3]):
        community, commodity_action, size_index = (int(value) for value in action)
        if commodity_action > 0:
            commodity = commodity_action - 1
            shipments[depot, community, commodity] = SHIPMENT_SIZES[size_index]
    return {
        "shipments": shipments,
        "power_modes": actions[3:, 1].astype(int),
        "work_rest_ratio": np.full(
            3,
            0.45
            if engine.last_weather["air_temperature_c"] >= 32
            or engine.worker_strain.mean() > 0.35
            else 0.75,
        ),
        "staffing_density": np.full(
            3, 1.15 if engine.last_weather["air_temperature_c"] >= 32 else 1.0
        ),
        "shift_start_hour": np.full(
            3, 6.0 if engine.last_weather["air_temperature_c"] >= 32 else 7.0
        ),
    }


def _policy_set(marl_policy_path: Path | None) -> dict[str, Policy]:
    policies: dict[str, Policy] = {
        "centralized_heuristic": centralized_actions,
        "scm_ltmle_heat_schedule": scm_ltmle_schedule_actions,
    }
    if marl_policy_path is not None:
        if not marl_policy_path.is_file():
            raise FileNotFoundError(f"MAPPO policy not found: {marl_policy_path}")
        from train_marl import MAPPO

        model = MAPPO.load(marl_policy_path)
        expected = 2 + 4 + 5 + len(COMMUNITIES) * 7
        if model.weights.shape[1] != expected:
            raise ValueError(
                f"MAPPO observation size {model.weights.shape[1]} does not match IAM size {expected}"
            )
        policies["mappo_plus_heat_schedule"] = lambda engine: mappo_policy_actions(
            engine, model
        )
    return policies


def run_benchmark(
    scenarios: tuple[IAMScenario, ...] | None = None,
    seed: int = 42,
    episodes: int = 1,
    horizon_hours: int = 72,
    weather_path: Path | None = None,
    marl_policy_path: Path | None = None,
    output_dir: Path = Path("results"),
) -> tuple[Path, Path, Path]:
    """Save hourly metrics, aggregated policy summaries, and synthetic worker rows."""
    if episodes < 1:
        raise ValueError("episodes must be at least one")
    scenarios = scenarios or scenario_suite(horizon_hours, seed)
    if not scenarios:
        raise ValueError("at least one scenario is required")
    policies = _policy_set(marl_policy_path)
    metric_rows: list[dict[str, Any]] = []
    worker_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for episode in range(episodes):
            episode_seed = seed + episode
            for policy_name, policy in policies.items():
                episode_scenario = IAMScenario(
                    **{**scenario.__dict__, "seed": episode_seed}
                )
                engine = IAMEngine(episode_scenario, weather_path)
                for _ in range(episode_scenario.horizon_hours):
                    engine.step(policy(engine))
                for row in engine.trajectory:
                    metric_rows.append(
                        {
                            "scenario": scenario.name,
                            "policy": policy_name,
                            "episode": episode + 1,
                            "seed": episode_seed,
                            **row,
                        }
                    )
                worker_rows.extend(
                    {
                        "scenario": scenario.name,
                        "policy": policy_name,
                        "episode": episode + 1,
                        "seed": episode_seed,
                        **row,
                        "worker_id": (
                            f"{scenario.name}_{policy_name}_ep{episode + 1}_"
                            f"{row['worker_id']}"
                        ),
                    }
                    for row in engine.worker_records
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "iam_simulation_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metric_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(metric_rows)
    summary_rows = _summarize(metric_rows)
    summary_path = output_dir / "iam_simulation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)
    worker_path = output_dir / "iam_worker_exposure_synthetic.csv"
    if worker_rows:
        with worker_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(worker_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(worker_rows)
    print(f"Saved hourly simulation trajectories: {results_path}")
    print(f"Saved policy/scenario summaries: {summary_path}")
    print(f"Saved explicitly synthetic worker rows: {worker_path}")
    return results_path, summary_path, worker_path


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("scenario", "policy")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in keys), []).append(row)
    time_average_metrics = (
        "mean_flood_depth_m",
        "mean_salinity_ppt",
        "mean_road_access",
        "grid_available_fraction",
        "cold_chain_uptime",
        "mean_worker_strain",
        "mean_worker_core_temp_c",
    )
    final_metrics = (
        "infections",
        "unmet_demand",
        "total_delivered_units",
        "vaccine_spoilage",
        "worker_heat_exposure_hours",
    )
    summaries = []
    for (scenario, policy), values in grouped.items():
        episodes: dict[int, list[dict[str, Any]]] = {}
        for row in values:
            episodes.setdefault(int(row["episode"]), []).append(row)
        episode_summaries = []
        for episode_rows in episodes.values():
            episode_rows.sort(key=lambda row: int(row["hour"]))
            episode_summaries.append(
                {
                    **{
                        metric: float(np.mean([row[metric] for row in episode_rows]))
                        for metric in time_average_metrics
                    },
                    **{metric: float(episode_rows[-1][metric]) for metric in final_metrics},
                }
            )
        summaries.append(
            {
                "scenario": scenario,
                "policy": policy,
                "episodes": len(episodes),
                "hours": len(values),
                **{
                    metric: float(np.mean([episode[metric] for episode in episode_summaries]))
                    for metric in (*time_average_metrics, *final_metrics)
                },
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=72)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weather", type=Path, default=Path("data/raw/bangladesh_hourly_weather.csv"))
    parser.add_argument("--marl-policy", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_benchmark(
        seed=args.seed,
        episodes=args.episodes,
        horizon_hours=args.horizon,
        weather_path=args.weather if args.weather.is_file() else None,
        marl_policy_path=args.marl_policy,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
