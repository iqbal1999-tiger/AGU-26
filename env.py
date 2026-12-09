"""Synthetic, partially observed multi-agent GBM medical logistics environment.

The demo geography and disease, demand, disruption, and power parameters are
scenario assumptions. NASA POWER / OpenStreetMap inputs are optional context;
this simulator is a research prototype, not an operational dispatch system.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


COMMODITIES = ("ors", "iv_fluids", "water_tablets", "vaccines")
HUBS = ("khulna", "satkhira", "bagerhat")
COMMUNITIES = ("koyra", "shyamnagar", "dacope", "mongla")
POPULATIONS = np.array([14_000, 12_500, 9_000, 11_000], dtype=np.float32)
BASE_TRAVEL_HOURS = np.array(
    [[3.5, 5.0, 3.0, 2.5], [4.5, 2.5, 5.5, 6.0], [5.0, 6.0, 3.0, 4.0]],
    dtype=np.float32,
)


class GBMMedicalLogisticsEnv(gym.Env):
    """Parallel-action multi-agent environment implemented with Gymnasium spaces.

    Every agent acts once per simulated hour. The three dispatch agents select
    a destination, commodity, and shipment size; the three microgrid agents
    select local backup-power modes. All agents receive local, noisy reports,
    while ``info["state"]`` exposes their concatenated observations to a
    centralized training critic.
    """

    metadata = {"render_modes": []}

    def __init__(self, horizon: int = 24, seed: int | None = None) -> None:
        super().__init__()
        if horizon < 1:
            raise ValueError("horizon must be a positive number of hours")
        self.horizon = int(horizon)
        self.agents = tuple(
            [f"dispatch_{hub}" for hub in HUBS] + [f"microgrid_{hub}" for hub in HUBS]
        )
        self.possible_agents = self.agents
        self.n_agents = len(self.agents)
        self.obs_size = 2 + len(COMMODITIES) + 5 + len(COMMUNITIES) * 7
        self.action_space = spaces.Dict(
            {
                agent: spaces.MultiDiscrete(
                    [len(COMMUNITIES), len(COMMODITIES) + 1, 4]
                )
                for agent in self.agents
            }
        )
        self.observation_space = spaces.Dict(
            {
                agent: spaces.Box(
                    low=0.0, high=1.0, shape=(self.obs_size,), dtype=np.float32
                )
                for agent in self.agents
            }
        )
        self.np_random, _ = gym.utils.seeding.np_random(seed)
        self._seed = seed
        self.weather = self._load_weather_context()
        self.reset(seed=seed)

    @staticmethod
    def _load_weather_context() -> list[tuple[float, float]]:
        """Read optional daily NASA POWER rain (mm) and solar (kWh/m²/day)."""
        source = Path(__file__).resolve().parent / "data" / "raw" / "nasa_power_remal.json"
        if not source.is_file():
            return []
        try:
            document = json.loads(source.read_text(encoding="utf-8"))
            parameters = document["properties"]["parameter"]
            rainfall = parameters["PRECTOTCORR"]
            solar = parameters["ALLSKY_SFC_SW_DWN"]
            days = sorted(set(rainfall).intersection(solar))
            start = next((index for index, day in enumerate(days) if day >= "20240527"), 0)
            weather = []
            for day in days[start:]:
                rain_value = float(rainfall[day])
                solar_value = float(solar[day])
                if rain_value >= 0 and solar_value >= 0:
                    weather.append((rain_value, solar_value))
            return weather
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            return []

    def _weather_today(self) -> tuple[float, float]:
        if not self.weather:
            return 5.0, 4.5
        index = min(self.hour // 24, len(self.weather) - 1)
        return self.weather[index]

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        super().reset(seed=seed)
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
            self._seed = seed
        self.agents = self.possible_agents
        self.hour = 0
        self.inventory = np.tile(np.array([42, 24, 55, 12], dtype=np.float32), (3, 1))
        self.battery = np.array([7.0, 6.0, 7.5], dtype=np.float32)
        self.diesel_fuel = np.array([14.0, 12.0, 15.0], dtype=np.float32)
        self.temperature = np.full(3, 5.0, dtype=np.float32)
        self.powered = np.ones(3, dtype=bool)
        self.demand = np.zeros((len(COMMUNITIES), len(COMMODITIES)), dtype=np.float32)
        self.demand[:, 0] = self.np_random.uniform(7, 13, len(COMMUNITIES))
        self.demand[:, 1] = self.np_random.uniform(3, 7, len(COMMUNITIES))
        self.demand[:, 2] = self.np_random.uniform(10, 18, len(COMMUNITIES))
        self.demand[:, 3] = self.np_random.uniform(1, 3, len(COMMUNITIES))
        self.coverage_targets = np.column_stack(
            (self.demand[:, 0] * 0.2, self.demand[:, 2] * 0.2)
        )
        self.infections = self.np_random.uniform(2, 8, len(COMMUNITIES)).astype(np.float32)
        self.salinity = self.np_random.uniform(0.55, 0.9, len(COMMUNITIES)).astype(
            np.float32
        )
        self.edge_damage = self.np_random.uniform(0.35, 0.75, (3, 4)).astype(
            np.float32
        )
        self.pending: list[dict[str, Any]] = []
        self.delivery_hours: list[float] = []
        self.delivered = np.zeros((4, 4), dtype=np.float32)
        self.covered = np.zeros(4, dtype=bool)
        self.cold_chain_hours = 0
        self.cold_chain_total_hours = 0
        self.vaccine_spoilage = 0.0
        self.unmet_demand = 0.0
        self.total_delivered = 0.0
        self._last_observations = self._observe()
        return self._last_observations, self._infos()

    def step(
        self, actions: dict[str, np.ndarray]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if not self.agents:
            raise RuntimeError("step() called after the episode ended; call reset()")
        if set(actions) != set(self.agents):
            raise ValueError("actions must contain exactly one action per active agent")
        parsed: dict[str, np.ndarray] = {}
        for agent, action in actions.items():
            action = np.asarray(action, dtype=np.int64)
            if not self.action_space[agent].contains(action):
                raise ValueError(f"invalid action for {agent}: {action}")
            parsed[agent] = action

        reward = 0.0
        for hub_index, hub in enumerate(HUBS):
            reward += self._dispatch(hub_index, parsed[f"dispatch_{hub}"])
            self._manage_power(hub_index, parsed[f"microgrid_{hub}"])

        reward += self._advance_outages_and_cold_chain()
        reward += self._advance_shipments()
        self._advance_disease_and_demand()
        reward -= 0.012 * float(self.demand.sum())
        self.hour += 1
        terminated = self.hour >= self.horizon
        if terminated:
            self.unmet_demand = float(self.demand.sum())
            critical_population = float(POPULATIONS.sum())
            critical_coverage = float(POPULATIONS[self.covered].sum() / critical_population)
            reward += 18.0 * critical_coverage - 0.025 * self.unmet_demand
            reward += 0.08 * self.cold_chain_hours
            reward -= 2.5 * self.vaccine_spoilage
            self.agents = ()

        final_observations = self._observe()
        self._last_observations = final_observations
        observations = final_observations if self.agents else {}
        rewards = {agent: float(reward) for agent in self.possible_agents}
        terminations = {agent: terminated for agent in self.possible_agents}
        truncations = {agent: False for agent in self.possible_agents}
        infos = self._infos()
        if terminated:
            infos["dispatch_khulna"]["episode"] = self.metrics()
            for agent in self.possible_agents[1:]:
                infos[agent]["episode"] = infos["dispatch_khulna"]["episode"]
        return observations, rewards, terminations, truncations, infos

    def _dispatch(self, hub: int, action: np.ndarray) -> float:
        community, commodity_action, size_action = (int(value) for value in action)
        if commodity_action == 0:
            return 0.0
        commodity = commodity_action - 1
        amount = float((1, 2, 4, 8)[size_action])
        available = min(amount, float(self.inventory[hub, commodity]))
        if available <= 0.0:
            return -0.025
        self.inventory[hub, commodity] -= available
        travel_time = float(BASE_TRAVEL_HOURS[hub, community])
        flood = float(self.edge_damage[hub, community])
        rainfall, _ = self._weather_today()
        delay = self.np_random.gamma(
            shape=1.5, scale=0.7 + 1.8 * flood + 0.04 * min(rainfall, 30)
        )
        failure_probability = min(0.9, 0.08 + 0.42 * flood + 0.008 * min(rainfall, 30))
        if self.np_random.random() < failure_probability:
            delay += self.np_random.uniform(1.0, 4.0)
        arrival = self.hour + max(1.0, travel_time + delay)
        self.pending.append(
            {
                "community": community,
                "commodity": commodity,
                "amount": available,
                "arrival": arrival,
                "departed": float(self.hour),
                "latency": arrival - self.hour,
            }
        )
        return -0.018 * available * max(1.0, travel_time)

    def _manage_power(self, hub: int, action: np.ndarray) -> None:
        mode, level = int(action[1]), int(action[2]) + 1
        if mode == 1:  # Prioritize local PV and charge the BESS.
            self.battery[hub] = min(12.0, self.battery[hub] + 0.55 * level)
            self.powered[hub] = True
        elif mode == 2 and self.battery[hub] >= 0.7 * level:
            self.battery[hub] -= 0.7 * level
            self.powered[hub] = True
        elif mode == 3 and self.diesel_fuel[hub] >= 0.5 * level:
            self.diesel_fuel[hub] -= 0.5 * level
            self.powered[hub] = True
        elif mode == 4:
            self.powered[hub] = False

    def _advance_outages_and_cold_chain(self) -> float:
        reward = 0.0
        rainfall, daily_solar = self._weather_today()
        solar_factor = max(
            0.0,
            float(np.sin(np.pi * (self.hour % 24) / 24))
            * float(np.clip(daily_solar / 5.5, 0.15, 1.2)),
        )
        for hub in range(3):
            outage_probability = min(
                0.9,
                0.32 + 0.35 * float(self.edge_damage[hub].mean()) + 0.003 * min(rainfall, 30),
            )
            grid_available = self.np_random.random() > outage_probability
            solar_power = 0.45 * solar_factor
            if not grid_available and not self.powered[hub] and solar_power < 0.2:
                self.temperature[hub] += 0.9
            elif grid_available or self.powered[hub] or solar_power >= 0.2:
                self.temperature[hub] += (5.0 - self.temperature[hub]) * 0.35
                if self.temperature[hub] > 5.5:
                    self.temperature[hub] -= solar_power * 0.1
            in_range = 2.0 <= float(self.temperature[hub]) <= 8.0
            self.cold_chain_total_hours += 1
            self.cold_chain_hours += int(in_range)
            if not in_range:
                loss = min(float(self.inventory[hub, 3]), 0.15 * float(self.inventory[hub, 3]))
                self.inventory[hub, 3] -= loss
                self.vaccine_spoilage += loss
                reward -= 0.3 + 0.1 * loss
        return reward

    def _advance_shipments(self) -> float:
        reward = 0.0
        remaining: list[dict[str, Any]] = []
        for shipment in self.pending:
            community = int(shipment["community"])
            commodity = int(shipment["commodity"])
            if shipment["arrival"] <= self.hour + 1:
                amount = min(
                    float(shipment["amount"]), float(self.demand[community, commodity])
                )
                self.demand[community, commodity] -= amount
                self.delivered[community, commodity] += amount
                self.total_delivered += amount
                actual_latency = float(self.hour + 1) - float(shipment["departed"])
                self.delivery_hours.append(actual_latency)
                newly_covered = not self.covered[community] and (
                    self.delivered[community, 0] >= self.coverage_targets[community, 0]
                    and self.delivered[community, 2] >= self.coverage_targets[community, 1]
                )
                if newly_covered:
                    self.covered[community] = True
                    reward += 4.0 * float(POPULATIONS[community] / POPULATIONS.sum())
                reward += 0.16 * amount - 0.015 * amount * actual_latency
                if commodity == 3:
                    reward += 0.08 * amount
            else:
                shipment["arrival"] = float(shipment["arrival"]) + 0.15
                remaining.append(shipment)
        self.pending = remaining
        return reward

    def _advance_disease_and_demand(self) -> None:
        for community in range(4):
            incidence = (
                0.035 * self.salinity[community]
                + self.np_random.uniform(0.0, 0.055)
            ) * (1.0 + self.infections[community] / 180.0)
            self.infections[community] = min(
                float(POPULATIONS[community] * 0.025),
                float(self.infections[community] + incidence),
            )
            surge = float(self.infections[community])
            self.demand[community, 0] += 0.08 + 0.12 * surge
            self.demand[community, 1] += 0.025 + 0.035 * surge
            self.demand[community, 2] += 0.08 + 0.09 * self.salinity[community]
            if self.hour % 6 == 0:
                self.demand[community, 3] += 0.2
        random_damage = self.np_random.normal(0.0, 0.035, self.edge_damage.shape)
        self.edge_damage = np.clip(self.edge_damage + random_damage, 0.05, 0.98)

    def _observe(self) -> dict[str, np.ndarray]:
        observations = {}
        for index, agent in enumerate(self.possible_agents):
            hub = index % 3
            grid_agent = index >= 3
            noise = self.np_random.uniform(0.85, 1.15, self.demand.shape)
            observed_demand = np.clip(self.demand * noise, 0, 80).reshape(-1) / 80.0
            local = [
                self.hour / max(1, self.horizon),
                float(grid_agent),
                *(self.inventory[hub] / np.array([60, 35, 80, 20], dtype=np.float32)),
                self.battery[hub] / 12.0,
                self.diesel_fuel[hub] / 20.0,
                self.temperature[hub] / 12.0,
                float(self.powered[hub]),
                self.salinity.mean(),
            ]
            community_features = []
            for community in range(4):
                community_features.extend(
                    [
                        POPULATIONS[community] / 50_000.0,
                        *observed_demand[community * 4 : community * 4 + 4],
                        BASE_TRAVEL_HOURS[hub, community] / 10.0,
                        self.edge_damage[hub, community],
                    ]
                )
            vector = np.clip(
                np.asarray([*local, *community_features], dtype=np.float32), 0.0, 1.0
            )
            observations[agent] = vector
        return observations

    def _infos(self) -> dict[str, dict[str, Any]]:
        state = np.concatenate(
            [self._last_observations[a] for a in self.possible_agents]
        ).astype(np.float32)
        return {
            agent: {
                "state": state.copy(),
                "hour": self.hour,
                "agent_type": "microgrid" if agent.startswith("microgrid") else "dispatch",
            }
            for agent in self.possible_agents
        }

    def metrics(self) -> dict[str, float]:
        coverage = float(POPULATIONS[self.covered].sum() / POPULATIONS.sum())
        latency = float(np.mean(self.delivery_hours)) if self.delivery_hours else float(self.horizon)
        return {
            "delivery_latency_hours": latency,
            "population_coverage": coverage,
            "cold_chain_uptime": (
                float(self.cold_chain_hours / self.cold_chain_total_hours)
                if self.cold_chain_total_hours
                else 1.0
            ),
            "unmet_demand": float(self.demand.sum()),
            "vaccine_spoilage": float(self.vaccine_spoilage),
            "total_delivered_units": float(self.total_delivered),
        }


def create_env(horizon: int = 24, seed: int | None = None) -> GBMMedicalLogisticsEnv:
    """Factory shared by training and evaluation scripts."""
    return GBMMedicalLogisticsEnv(horizon=horizon, seed=seed)
