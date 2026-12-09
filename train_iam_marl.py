"""Train the shared MAPPO actor on the same hourly IAM used for benchmarking."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmark_runner import decode_mappo_actions
from iam_engine import DEPOTS, IAMEngine
from scenarios import IAMScenario
from train_marl import MAPPO


def train(
    episodes: int = 200,
    horizon_hours: int = 72,
    seed: int = 42,
    output: Path = Path("models/iam_mappo_policy.npz"),
    weather_path: Path | None = None,
) -> Path:
    if episodes < 1:
        raise ValueError("episodes must be at least one")
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be positive")
    observation_size = 39
    policy = MAPPO(
        observation_size=observation_size,
        state_size=observation_size * 6,
        seed=seed,
    )
    rows = []
    agent_names = [f"dispatch_{depot}" for depot in DEPOTS] + [
        f"microgrid_{depot}" for depot in DEPOTS
    ]
    for episode in range(episodes):
        scenario = IAMScenario(
            name="iam_mappo_training",
            horizon_hours=horizon_hours,
            seed=seed + episode,
            surge_m=1.6,
            wind_m_s=30.0,
            rainfall_mm_hr=38.0,
            rainfall_multiplier=0.65,
            heatwave_c=2.0,
            grid_outage_probability=0.48,
            road_outage_multiplier=1.15,
        )
        engine = IAMEngine(scenario, weather_path)
        trajectory = []
        total_reward = 0.0
        while engine.hour < horizon_hours:
            observation_map = engine.observations()
            observation_batch = np.stack([observation_map[name] for name in agent_names])
            state = observation_batch.reshape(-1).copy()
            actions, log_probabilities = policy.act(observation_batch)
            before_delivered = engine.total_delivered
            before_demand = float(engine.demand.sum())
            before_spoilage = engine.vaccine_spoilage
            controls = decode_mappo_actions(engine, actions)
            engine.step(controls)
            delivery_reward = engine.total_delivered - before_delivered
            demand_change = float(engine.demand.sum()) - before_demand
            cold_chain_reward = 0.25 * float(
                np.mean((engine.cold_room_c >= 2.0) & (engine.cold_room_c <= 8.0))
            )
            spoilage_penalty = 0.04 * (engine.vaccine_spoilage - before_spoilage)
            worker_penalty = 0.05 * float(engine.worker_strain.mean())
            reward = (
                0.16 * delivery_reward
                - 0.012 * max(0.0, demand_change)
                + cold_chain_reward
                - spoilage_penalty
                - worker_penalty
            )
            total_reward += reward
            trajectory.append(
                {
                    "observations": observation_batch,
                    "state": state,
                    "actions": actions,
                    "log_probabilities": log_probabilities,
                    "reward": reward,
                    "value": policy.value(state),
                }
            )
        metrics = engine.metrics()
        policy.update(trajectory)
        rows.append(
            {
                "episode": episode + 1,
                "seed": seed + episode,
                "reward": total_reward,
                **metrics,
            }
        )
        if (episode + 1) % max(1, episodes // 10) == 0:
            print(
                f"Episode {episode + 1}/{episodes}: reward={total_reward:.2f}, "
                f"delivered={metrics['total_delivered_units']:.1f}"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    policy.save(output)
    metrics_path = output.parent / "iam_mappo_training_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved IAM MAPPO actor: {output}")
    print(f"Saved training metrics: {metrics_path}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=72)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("models/iam_mappo_policy.npz"))
    parser.add_argument("--weather", type=Path, default=Path("data/raw/bangladesh_hourly_weather.csv"))
    args = parser.parse_args()
    train(
        episodes=args.episodes,
        horizon_hours=args.horizon,
        seed=args.seed,
        output=args.output,
        weather_path=args.weather if args.weather.is_file() else None,
    )


if __name__ == "__main__":
    main()
