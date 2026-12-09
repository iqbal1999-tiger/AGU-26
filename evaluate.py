"""Compare a trained MAPPO policy with a transparent centralized heuristic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from env import BASE_TRAVEL_HOURS, COMMODITIES, HUBS, create_env
from train_marl import MAPPO


class CentralizedBaseline:
    """Greedy demand-, priority-, and distance-weighted dispatch controller."""

    def actions(self, env) -> dict[str, np.ndarray]:
        actions = {
            agent: np.array([0, 0, 0], dtype=np.int64) for agent in env.possible_agents
        }
        remaining_demand = env.demand.copy()
        priority = np.array([1.45, 1.65, 1.35, 0.45], dtype=np.float32)
        sizes = (1, 2, 4, 8)
        for hub, name in enumerate(HUBS):
            scores = (
                remaining_demand
                * priority[None, :]
                / (BASE_TRAVEL_HOURS[hub, :, None] + 1.0)
            )
            scores *= np.where(env.covered[:, None], 1.0, 1.8)
            scores *= (env.inventory[hub] > 0)[None, :]
            community, commodity = np.unravel_index(np.argmax(scores), scores.shape)
            if scores[community, commodity] > 0.05:
                available = min(
                    float(remaining_demand[community, commodity]),
                    float(env.inventory[hub, commodity]),
                )
                size_index = max(
                    (index for index, size in enumerate(sizes) if size <= max(available, 1)),
                    default=0,
                )
                amount = sizes[size_index]
                while amount > env.inventory[hub, commodity] and size_index > 0:
                    size_index -= 1
                    amount = sizes[size_index]
                actions[f"dispatch_{name}"] = np.array(
                    [community, commodity + 1, size_index], dtype=np.int64
                )
                remaining_demand[community, commodity] = max(
                    0.0, remaining_demand[community, commodity] - amount
                )

            if env.temperature[hub] > 6.5:
                if env.battery[hub] >= 0.7:
                    mode = 2
                elif env.diesel_fuel[hub] >= 0.5:
                    mode = 3
                else:
                    mode = 4
            elif env.hour % 24 in range(8, 17) and env.battery[hub] < 11.5:
                mode = 1
            elif not env.powered[hub] and env.battery[hub] >= 0.7:
                mode = 2
            else:
                mode = 0
            actions[f"microgrid_{name}"] = np.array([0, mode, 3], dtype=np.int64)
        return actions


def _run_episode(env, policy: MAPPO | None, seed: int) -> dict[str, float]:
    observations, _ = env.reset(seed=seed)
    baseline = CentralizedBaseline()
    while True:
        if policy is None:
            actions = baseline.actions(env)
        else:
            batch = np.stack([observations[agent] for agent in env.possible_agents])
            action_batch, _ = policy.act(batch, deterministic=True)
            actions = {
                agent: action_batch[index]
                for index, agent in enumerate(env.possible_agents)
            }
        observations, _, terminations, _, infos = env.step(actions)
        if all(terminations.values()):
            return dict(infos[env.possible_agents[0]]["episode"])


def evaluate(
    policy_path: Path, episodes: int, horizon: int, seed: int, output_dir: Path
) -> tuple[dict[str, dict[str, float]], Path]:
    if episodes < 1:
        raise ValueError("episodes must be at least one")
    policy = MAPPO.load(policy_path) if policy_path.is_file() else None
    if policy is None:
        raise FileNotFoundError(
            f"Policy not found: {policy_path}. Train it first with train_marl.py."
        )
    env = create_env(horizon=horizon, seed=seed)
    rows = []
    for episode in range(episodes):
        episode_seed = seed + episode
        for name, controller in (("MAPPO", policy), ("Centralized baseline", None)):
            metrics = _run_episode(env, controller, episode_seed)
            rows.append({"episode": episode + 1, "seed": episode_seed, "policy": name, **metrics})

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "evaluation_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metric_names = (
        "delivery_latency_hours",
        "population_coverage",
        "cold_chain_uptime",
        "unmet_demand",
        "vaccine_spoilage",
    )
    summary = {
        policy_name: {
            metric: float(
                np.mean(
                    [
                        float(row[metric])
                        for row in rows
                        if row["policy"] == policy_name
                    ]
                )
            )
            for metric in metric_names
        }
        for policy_name in ("MAPPO", "Centralized baseline")
    }
    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    plots = (
        ("delivery_latency_hours", "Mean delivery latency (hours)"),
        ("population_coverage", "Population coverage"),
        ("cold_chain_uptime", "Cold-chain uptime"),
    )
    colors = ("#2878B5", "#F28E2B")
    for axis, (metric, title) in zip(axes, plots):
        names = list(summary)
        means = [summary[name][metric] for name in names]
        axis.bar(names, means, color=colors)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=18)
        axis.grid(axis="y", alpha=0.25)
        if metric != "delivery_latency_hours":
            axis.set_ylim(0, 1)
    fig.tight_layout()
    figure_path = output_dir / "policy_comparison.png"
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved comparison figure: {figure_path}")
    return summary, figure_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("models/mappo_policy.npz"))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    evaluate(args.policy, args.episodes, args.horizon, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
