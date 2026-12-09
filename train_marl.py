"""Train shared decentralized actors with a centralized-critic MAPPO variant."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from env import GBMMedicalLogisticsEnv, create_env


ACTION_DIMS = (4, 5, 4)


class MAPPO:
    """Linear shared categorical actors and a linear centralized value critic."""

    def __init__(
        self,
        observation_size: int,
        state_size: int,
        seed: int = 42,
        actor_lr: float = 0.008,
        critic_lr: float = 0.0004,
        clip_ratio: float = 0.2,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0.0, 0.02, (3, observation_size, max(ACTION_DIMS)))
        self.bias = np.zeros((3, max(ACTION_DIMS)), dtype=np.float64)
        self.critic_weights = np.zeros(state_size, dtype=np.float64)
        self.critic_bias = 0.0
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.clip_ratio = clip_ratio
        self.rng = rng

    def probabilities(self, observation: np.ndarray) -> list[np.ndarray]:
        probabilities = []
        for head, action_size in enumerate(ACTION_DIMS):
            logits = observation @ self.weights[head, :, :action_size]
            logits += self.bias[head, :action_size]
            logits -= logits.max()
            exponents = np.exp(logits)
            probabilities.append(exponents / exponents.sum())
        return probabilities

    def act(
        self, observations: np.ndarray, deterministic: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        actions, log_probabilities = [], []
        for observation in observations:
            probabilities = self.probabilities(observation)
            action = np.array(
                [
                    int(np.argmax(probabilities[head]))
                    if deterministic
                    else int(self.rng.choice(len(probabilities[head]), p=probabilities[head]))
                    for head in range(3)
                ],
                dtype=np.int64,
            )
            actions.append(action)
            log_probabilities.append(
                np.log(
                    np.maximum(
                        [probabilities[head][action[head]] for head in range(3)],
                        1e-12,
                    )
                )
            )
        return np.stack(actions), np.stack(log_probabilities)

    def value(self, state: np.ndarray) -> float:
        return float(np.dot(self.critic_weights, state) + self.critic_bias)

    def update(self, trajectory: list[dict[str, np.ndarray]], epochs: int = 4) -> None:
        if not trajectory:
            return
        rewards = np.array([transition["reward"] for transition in trajectory])
        values = np.array([transition["value"] for transition in trajectory])
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for index in reversed(range(len(trajectory))):
            next_value = values[index + 1] if index + 1 < len(values) else 0.0
            delta = rewards[index] + 0.97 * next_value - values[index]
            gae = delta + 0.97 * 0.94 * gae
            advantages[index] = gae
        targets = advantages + values
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(epochs):
            grad_weights = np.zeros_like(self.weights)
            grad_bias = np.zeros_like(self.bias)
            samples = 0
            for index, transition in enumerate(trajectory):
                obs = transition["observations"]
                actions = transition["actions"]
                old_logp = transition["log_probabilities"].sum(axis=1)
                advantage = float(advantages[index])
                for agent_index, observation in enumerate(obs):
                    probs = self.probabilities(observation)
                    new_logp = float(
                        sum(
                            np.log(max(probs[head][actions[agent_index, head]], 1e-12))
                            for head in range(3)
                        )
                    )
                    ratio = float(np.exp(np.clip(new_logp - old_logp[agent_index], -20, 20)))
                    active = (
                        ratio <= 1.0 + self.clip_ratio
                        if advantage >= 0
                        else ratio >= 1.0 - self.clip_ratio
                    )
                    if not active:
                        continue
                    coefficient = ratio * advantage
                    for head, action in enumerate(actions[agent_index]):
                        gradient = -probs[head].copy()
                        gradient[action] += 1.0
                        grad_weights[head, :, : len(gradient)] += coefficient * np.outer(
                            observation, gradient
                        )
                        grad_bias[head, : len(gradient)] += coefficient * gradient
                    samples += 1
            if samples:
                scale = self.actor_lr / samples
                self.weights += scale * grad_weights
                self.bias += scale * grad_bias
                np.clip(self.weights, -5.0, 5.0, out=self.weights)
                np.clip(self.bias, -5.0, 5.0, out=self.bias)

            grad_value = np.zeros_like(self.critic_weights)
            grad_value_bias = 0.0
            for index, transition in enumerate(trajectory):
                state = transition["state"]
                error = self.value(state) - targets[index]
                grad_value += 2.0 * error * state
                grad_value_bias += 2.0 * error
            scale = self.critic_lr / len(trajectory)
            self.critic_weights -= scale * grad_value
            self.critic_bias -= scale * grad_value_bias

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self.weights,
            bias=self.bias,
            critic_weights=self.critic_weights,
            critic_bias=np.asarray(self.critic_bias),
            action_dims=np.asarray(ACTION_DIMS),
        )

    @classmethod
    def load(cls, path: Path) -> "MAPPO":
        with np.load(path, allow_pickle=False) as data:
            policy = cls(
                observation_size=data["weights"].shape[1],
                state_size=data["critic_weights"].shape[0],
            )
            policy.weights = data["weights"].copy()
            policy.bias = data["bias"].copy()
            policy.critic_weights = data["critic_weights"].copy()
            policy.critic_bias = float(data["critic_bias"])
        return policy


def train(episodes: int, horizon: int, seed: int, output: Path) -> Path:
    if episodes < 1:
        raise ValueError("episodes must be at least one")
    env: GBMMedicalLogisticsEnv = create_env(horizon=horizon, seed=seed)
    policy = MAPPO(
        observation_size=env.obs_size,
        state_size=env.obs_size * env.n_agents,
        seed=seed,
    )
    agent_names = env.possible_agents
    rows = []
    for episode in range(episodes):
        observations, infos = env.reset(seed=seed + episode)
        trajectory = []
        episode_reward = 0.0
        while True:
            observation_batch = np.stack([observations[agent] for agent in agent_names])
            state = infos[agent_names[0]]["state"]
            actions, log_probabilities = policy.act(observation_batch)
            action_dict = {
                agent: actions[index]
                for index, agent in enumerate(agent_names)
            }
            next_observations, rewards, terminations, _, next_infos = env.step(action_dict)
            reward = float(rewards[agent_names[0]])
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
            episode_reward += reward
            if all(terminations.values()):
                metrics = next_infos[agent_names[0]]["episode"]
                break
            observations, infos = next_observations, next_infos
        policy.update(trajectory)
        rows.append(
            {
                "episode": episode + 1,
                "reward": episode_reward,
                **metrics,
            }
        )
        if (episode + 1) % max(1, episodes // 10) == 0:
            print(
                f"Episode {episode + 1}/{episodes}: "
                f"reward={episode_reward:.2f}, coverage={metrics['population_coverage']:.1%}"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    policy.save(output)
    metrics_path = output.parent / "training_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved MAPPO policy to {output}")
    print(f"Saved episode metrics to {metrics_path}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("models/mappo_policy.npz"))
    args = parser.parse_args()
    train(args.episodes, args.horizon, args.seed, args.output)


if __name__ == "__main__":
    main()
