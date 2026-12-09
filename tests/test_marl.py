import unittest

import numpy as np

from env import GBMMedicalLogisticsEnv
from train_marl import MAPPO


class EnvironmentTests(unittest.TestCase):
    def test_seeded_reset_and_episode_metrics(self):
        env = GBMMedicalLogisticsEnv(horizon=2, seed=13)
        first_observations, first_infos = env.reset(seed=13)
        second_observations, _ = env.reset(seed=13)
        for agent in env.possible_agents:
            np.testing.assert_array_equal(
                first_observations[agent], second_observations[agent]
            )
        self.assertEqual(
            first_infos[env.possible_agents[0]]["state"].shape,
            (env.obs_size * env.n_agents,),
        )

        actions = {
            agent: np.zeros(3, dtype=np.int64) for agent in env.possible_agents
        }
        for step in range(2):
            _, rewards, terminations, truncations, infos = env.step(actions)
            self.assertTrue(all(np.isfinite(list(rewards.values()))))
            self.assertFalse(any(truncations.values()))
            self.assertEqual(all(terminations.values()), step == 1)
        metrics = infos[env.possible_agents[0]]["episode"]
        self.assertTrue(0.0 <= metrics["population_coverage"] <= 1.0)
        self.assertTrue(0.0 <= metrics["cold_chain_uptime"] <= 1.0)
        self.assertGreaterEqual(metrics["unmet_demand"], 0.0)

    def test_shared_actor_actions_fit_environment_spaces(self):
        env = GBMMedicalLogisticsEnv(horizon=1, seed=3)
        observations, _ = env.reset(seed=3)
        policy = MAPPO(
            observation_size=env.obs_size,
            state_size=env.obs_size * env.n_agents,
            seed=3,
        )
        batch = np.stack([observations[agent] for agent in env.possible_agents])
        actions, log_probabilities = policy.act(batch)
        self.assertEqual(actions.shape, (env.n_agents, 3))
        self.assertTrue(np.all(np.isfinite(log_probabilities)))
        for index, agent in enumerate(env.possible_agents):
            self.assertTrue(env.action_space[agent].contains(actions[index]))

    def test_delivery_latency_includes_pending_delay(self):
        env = GBMMedicalLogisticsEnv(horizon=3, seed=7)
        env.reset(seed=7)
        env.pending = [
            {
                "community": 0,
                "commodity": 0,
                "amount": 1.0,
                "arrival": 0.5,
                "departed": 0.0,
                "latency": 0.5,
            }
        ]
        reward = env._advance_shipments()
        self.assertEqual(env.delivery_hours, [1.0])
        self.assertAlmostEqual(reward, 0.145)


if __name__ == "__main__":
    unittest.main()
