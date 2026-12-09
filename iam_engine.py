"""Hourly coupled post-cyclone environment for coastal Bangladesh research.

Hazard, disease, infrastructure, and responder physiology values are transparent
scenario assumptions unless supplied by the optional ambient-weather input.
Outputs are synthetic simulation records, not operational or clinical forecasts.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from scenarios import IAMScenario


COMMODITIES = ("ors", "iv_fluids", "water_tablets", "vaccines")
DEPOTS = ("khulna", "satkhira", "bagerhat")
COMMUNITIES = ("koyra", "shyamnagar", "dacope", "mongla")
POPULATIONS = np.array([14_000, 12_500, 9_000, 11_000], dtype=np.float64)
INLAND_KM = np.array([18.0, 42.0, 35.0, 47.0])
ELEVATION_M = np.array([1.2, 1.8, 1.6, 2.0])
DEPOT_COMMUNITY_HOURS = np.array(
    [[3.5, 5.0, 3.0, 2.5], [4.5, 2.5, 5.5, 6.0], [5.0, 6.0, 3.0, 4.0]],
    dtype=np.float64,
)
WORKER_HOME_DEPOT = np.repeat(np.arange(len(DEPOTS)), 4)
WORKER_IDS = tuple(
    f"{DEPOTS[depot]}_responder_{worker + 1:02d}"
    for depot in range(len(DEPOTS))
    for worker in range(4)
)


class IAMEngine:
    """Seeded hourly simulator with common state/action interfaces for policies.

    Policy actions may contain ``shipments`` (depot x community x commodity
    amounts), ``power_modes`` (one mode per depot: 0 auto, 1 charge, 2 battery,
    3 diesel, 4 shed), and per-depot ``work_rest_ratio``, ``staffing_density``,
    and ``shift_start_hour`` values.
    """

    def __init__(
        self,
        scenario: IAMScenario | None = None,
        weather_path: str | Path | None = None,
    ) -> None:
        self.scenario = scenario or IAMScenario()
        self.weather = self._read_weather(weather_path)
        self.reset(self.scenario.seed)

    @staticmethod
    def _read_weather(path: str | Path | None) -> list[dict[str, float]]:
        if path is None or not Path(path).is_file():
            return []
        rows: list[dict[str, float]] = []
        with Path(path).open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                try:
                    values = {
                        "air_temperature_c": float(row["air_temperature_c"]),
                        "relative_humidity_pct": float(row["relative_humidity_pct"]),
                        "solar_radiation_w_m2": float(row["solar_radiation_w_m2"]),
                        "wind_speed_m_s": float(row["wind_speed_m_s"]),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
                if all(np.isfinite(value) for value in values.values()):
                    rows.append(values)
        return rows

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset the environment and return its initial shared state."""
        self.rng = np.random.default_rng(self.scenario.seed if seed is None else seed)
        self.hour = 0
        self.inventory = np.tile(
            np.array([42.0, 24.0, 55.0, 12.0]), (len(DEPOTS), 1)
        )
        self.battery_kwh = np.array([7.0, 6.0, 7.5])
        self.diesel_fuel = np.array([14.0, 12.0, 15.0])
        self.cold_room_c = np.full(len(DEPOTS), 5.0)
        self.grid_available = np.ones(len(DEPOTS), dtype=bool)
        self.road_access = np.ones((len(DEPOTS), len(COMMUNITIES)))
        self.flood_depth_m = np.zeros(len(COMMUNITIES))
        self.surface_salinity_ppt = np.full(len(COMMUNITIES), 0.3)
        self.water_contamination = np.zeros(len(COMMUNITIES))
        self.infections = self.rng.uniform(2.0, 8.0, len(COMMUNITIES))
        self.demand = np.column_stack(
            (
                self.rng.uniform(7, 13, len(COMMUNITIES)),
                self.rng.uniform(3, 7, len(COMMUNITIES)),
                self.rng.uniform(10, 18, len(COMMUNITIES)),
                self.rng.uniform(1, 3, len(COMMUNITIES)),
            )
        )
        self.initial_demand = self.demand.copy()
        self.pending: list[dict[str, float | int]] = []
        self.delivered = np.zeros_like(self.demand)
        self.delivery_latency_weighted_hours = 0.0
        self.delivery_latency_weighted_units = 0.0
        self.worker_core_temp_c = np.full(len(WORKER_IDS), 37.0)
        self.worker_strain = np.zeros(len(WORKER_IDS))
        self.worker_dehydration_pct = np.zeros(len(WORKER_IDS))
        self.worker_heat_exposure_hours = np.zeros(len(WORKER_IDS))
        self.worker_records: list[dict[str, Any]] = []
        self.trajectory: list[dict[str, Any]] = []
        self.cold_chain_in_range_hours = 0
        self.vaccine_spoilage = 0.0
        self.isolated_union_hours = 0
        self.total_delivered = 0.0
        self.last_weather = self._weather_at(0)
        self._advance_hazards()
        return self.state()

    def _weather_at(self, hour: int) -> dict[str, float]:
        if self.weather:
            return self.weather[hour % len(self.weather)].copy()
        daytime = np.sin(np.pi * ((hour % 24) - 6) / 12)
        return {
            "air_temperature_c": 29.0 + 3.8 * max(0.0, float(daytime))
            + self.scenario.heatwave_c,
            "relative_humidity_pct": 78.0,
            "solar_radiation_w_m2": 520.0 * max(0.0, float(daytime)),
            "wind_speed_m_s": 3.0 + self.scenario.wind_m_s,
        }

    def _advance_hazards(self) -> None:
        hour = self.hour
        weather = self._weather_at(hour)
        self.last_weather = weather
        decay = float(np.exp(-hour / 60.0))
        tide = 0.45 + 0.45 * np.sin(2 * np.pi * hour / 12.42)
        surge = self.scenario.surge_m * decay
        rain_peak = self.scenario.rainfall_mm_hr * np.exp(-((hour - 12) / 20) ** 2)
        rain_runoff_m = min(0.55, rain_peak * 0.0015 * (1 + self.scenario.rainfall_multiplier))
        coastal_exposure = np.clip(1.0 - INLAND_KM / 110.0, 0.3, 1.0)
        self.flood_depth_m = np.maximum(
            0.0,
            (surge * coastal_exposure + 0.7 * tide * coastal_exposure
             + rain_runoff_m - ELEVATION_M * 0.12),
        )
        rain_pressure = min(1.0, rain_peak / 100.0)
        flood_pressure = np.clip(self.flood_depth_m / 1.8, 0.0, 1.0)
        intrusion = 0.025 + 0.035 * flood_pressure + 0.012 * rain_pressure
        self.surface_salinity_ppt = np.clip(
            self.surface_salinity_ppt * 0.985 + intrusion, 0.1, 12.0
        )
        self.water_contamination = np.clip(
            0.05 + 0.55 * flood_pressure + 0.25 * rain_pressure
            + self.surface_salinity_ppt / 30.0,
            0.0,
            1.0,
        )
        base_damage = (
            0.10
            + 0.48 * flood_pressure[None, :]
            + 0.12 * min(1.0, (self.scenario.wind_m_s + weather["wind_speed_m_s"]) / 50)
        )
        inland_penalty = np.clip(INLAND_KM[None, :] / 65.0, 0.0, 0.72)
        damage = np.clip(
            (base_damage + inland_penalty) * self.scenario.road_outage_multiplier,
            0.0,
            0.98,
        )
        self.road_access = np.broadcast_to(
            np.clip(1.0 - damage, 0.02, 1.0), (len(DEPOTS), len(COMMUNITIES))
        ).copy()

    def state(self) -> dict[str, Any]:
        """Return a copy of the complete current state shared by all model families."""
        return {
            "hour": self.hour,
            "scenario": self.scenario.name,
            "communities": COMMUNITIES,
            "depots": DEPOTS,
            "flood_depth_m": self.flood_depth_m.copy(),
            "surface_salinity_ppt": self.surface_salinity_ppt.copy(),
            "water_contamination": self.water_contamination.copy(),
            "road_access": self.road_access.copy(),
            "grid_available": self.grid_available.copy(),
            "cold_room_c": self.cold_room_c.copy(),
            "inventory": self.inventory.copy(),
            "infections": self.infections.copy(),
            "demand": self.demand.copy(),
            "weather": self.last_weather.copy(),
            "worker_core_temp_c": self.worker_core_temp_c.copy(),
            "worker_strain": self.worker_strain.copy(),
            "worker_heat_exposure_hours": self.worker_heat_exposure_hours.copy(),
        }

    def observations(self) -> dict[str, np.ndarray]:
        """Return six bounded local observations for the existing shared MAPPO actor."""
        result: dict[str, np.ndarray] = {}
        for hub, depot in enumerate(DEPOTS):
            for agent_type in ("dispatch", "microgrid"):
                features = [
                    self.hour / max(1, self.scenario.horizon_hours),
                    float(agent_type == "microgrid"),
                    *(self.inventory[hub] / np.array([60.0, 35.0, 80.0, 20.0])),
                    self.battery_kwh[hub] / 12.0,
                    self.diesel_fuel[hub] / 20.0,
                    self.cold_room_c[hub] / 12.0,
                    float(self.grid_available[hub]),
                    float(self.surface_salinity_ppt.mean() / 12.0),
                ]
                for community in range(len(COMMUNITIES)):
                    features.extend(
                        [
                            POPULATIONS[community] / 50_000.0,
                            *(self.demand[community] / 80.0),
                            DEPOT_COMMUNITY_HOURS[hub, community] / 10.0,
                            1.0 - self.road_access[hub, community],
                        ]
                    )
                result[f"{agent_type}_{depot}"] = np.clip(
                    np.asarray(features, dtype=np.float32), 0.0, 1.0
                )
        return result

    def step(self, actions: dict[str, Any] | None = None) -> dict[str, Any]:
        """Advance one hour and return the new shared state."""
        if self.hour >= self.scenario.horizon_hours:
            raise RuntimeError("episode has ended; call reset() before stepping")
        actions = actions or {}
        shipments = np.asarray(
            actions.get("shipments", np.zeros((3, 4, 4))), dtype=np.float64
        )
        power_modes = np.asarray(actions.get("power_modes", np.zeros(3)), dtype=int)
        work_rest = np.asarray(actions.get("work_rest_ratio", np.full(3, 0.75)), dtype=float)
        staffing = np.asarray(actions.get("staffing_density", np.ones(3)), dtype=float)
        shift_start = np.asarray(actions.get("shift_start_hour", np.full(3, 8.0)), dtype=float)
        if shipments.shape != (3, 4, 4) or np.any(~np.isfinite(shipments)) or np.any(shipments < 0):
            raise ValueError("shipments must be finite nonnegative amounts with shape (3, 4, 4)")
        if power_modes.shape != (3,) or np.any((power_modes < 0) | (power_modes > 4)):
            raise ValueError("power_modes must contain three integers from 0 to 4")
        if work_rest.shape != (3,) or np.any(~np.isfinite(work_rest)) or np.any((work_rest < 0) | (work_rest > 1)):
            raise ValueError("work_rest_ratio must contain three values in [0, 1]")
        if staffing.shape != (3,) or np.any(~np.isfinite(staffing)) or np.any(staffing <= 0):
            raise ValueError("staffing_density must contain three positive finite values")
        if shift_start.shape != (3,) or np.any(~np.isfinite(shift_start)) or np.any((shift_start < 0) | (shift_start > 24)):
            raise ValueError("shift_start_hour must contain three values in [0, 24]")

        self._advance_power(power_modes)
        self._dispatch(shipments)
        self._advance_shipments()
        self._advance_disease()
        self._advance_workers(work_rest, staffing, shift_start)
        self.hour += 1
        self._advance_hazards()
        row = self.metrics()
        row.update(
            {
                "hour": self.hour,
                "scenario": self.scenario.name,
                "air_temperature_c": self.last_weather["air_temperature_c"],
                "relative_humidity_pct": self.last_weather["relative_humidity_pct"],
                "solar_radiation_w_m2": self.last_weather["solar_radiation_w_m2"],
                "wind_speed_m_s": self.last_weather["wind_speed_m_s"],
            }
        )
        self.trajectory.append(row)
        return self.state()

    def _advance_power(self, modes: np.ndarray) -> None:
        outage_probability = np.clip(
            self.scenario.grid_outage_probability
            + 0.30 * (1.0 - self.road_access.mean(axis=1)),
            0.0,
            0.98,
        )
        self.grid_available = self.rng.random(3) >= outage_probability
        for depot, mode in enumerate(modes):
            solar = self.last_weather["solar_radiation_w_m2"] / 1000.0
            if mode == 1:
                self.battery_kwh[depot] = min(12.0, self.battery_kwh[depot] + 0.5 * solar)
            elif mode == 2 and self.battery_kwh[depot] >= 0.7:
                self.battery_kwh[depot] -= 0.7
                self.grid_available[depot] = True
            elif mode == 3 and self.diesel_fuel[depot] >= 0.5:
                self.diesel_fuel[depot] -= 0.5
                self.grid_available[depot] = True
            elif mode == 4:
                self.grid_available[depot] = False
            if self.grid_available[depot]:
                self.cold_room_c[depot] += (5.0 - self.cold_room_c[depot]) * 0.35
            else:
                self.cold_room_c[depot] += 0.65
            if 2.0 <= self.cold_room_c[depot] <= 8.0:
                self.cold_chain_in_range_hours += 1
            elif self.inventory[depot, 3] > 0:
                loss = min(self.inventory[depot, 3], 0.08 * self.inventory[depot, 3])
                self.inventory[depot, 3] -= loss
                self.vaccine_spoilage += loss

    def _dispatch(self, shipments: np.ndarray) -> None:
        for depot in range(3):
            for community in range(4):
                for commodity in range(4):
                    amount = min(shipments[depot, community, commodity], self.inventory[depot, commodity])
                    if amount <= 0:
                        continue
                    self.inventory[depot, commodity] -= amount
                    access = max(0.02, self.road_access[depot, community])
                    eta = DEPOT_COMMUNITY_HOURS[depot, community] / (1.0 + 1.7 * access)
                    failure_probability = min(0.8, 0.08 + 0.65 * (1 - access))
                    if self.rng.random() < failure_probability:
                        eta += self.rng.uniform(2.0, 8.0)
                    self.pending.append(
                        {
                            "community": community,
                            "commodity": commodity,
                            "amount": amount,
                            "eta": max(1.0, eta),
                            "dispatch_hour": self.hour,
                        }
                    )

    def _advance_shipments(self) -> None:
        remaining: list[dict[str, float | int]] = []
        for shipment in self.pending:
            community = int(shipment["community"])
            access = float(self.road_access[:, community].max())
            shipment["eta"] = float(shipment["eta"]) - max(0.2, access)
            if float(shipment["eta"]) <= 0:
                commodity = int(shipment["commodity"])
                amount = min(float(shipment["amount"]), self.demand[community, commodity])
                self.demand[community, commodity] -= amount
                self.delivered[community, commodity] += amount
                self.total_delivered += amount
                if amount > 0:
                    elapsed_hours = max(
                        1.0, self.hour - int(shipment["dispatch_hour"]) + 1.0
                    )
                    self.delivery_latency_weighted_hours += amount * elapsed_hours
                    self.delivery_latency_weighted_units += amount
            else:
                remaining.append(shipment)
        self.pending = remaining

    def _advance_disease(self) -> None:
        exposure = self.water_contamination + self.surface_salinity_ppt / 20.0
        new_cases = (
            0.015 + 0.08 * exposure
        ) * (1 + self.infections / 100.0) * (1 + self.flood_depth_m)
        self.infections = np.minimum(POPULATIONS * 0.02, self.infections + new_cases)
        self.demand[:, 0] += 0.03 + 0.11 * self.infections
        self.demand[:, 1] += 0.02 + 0.035 * self.infections
        self.demand[:, 2] += 0.05 + 0.12 * self.water_contamination + 0.025 * self.surface_salinity_ppt
        if self.hour % 6 == 0:
            self.demand[:, 3] += 0.15

    def _advance_workers(
        self, work_rest: np.ndarray, staffing: np.ndarray, shift_start: np.ndarray
    ) -> None:
        weather = self.last_weather
        heat_load = max(0.0, weather["air_temperature_c"] - 26.0)
        humidity_load = weather["relative_humidity_pct"] / 100.0
        for index, worker_id in enumerate(WORKER_IDS):
            depot = WORKER_HOME_DEPOT[index]
            ratio = float(work_rest[depot])
            task_intensity = 0.85 + 0.1 * (index % 4)
            strain_delta = max(
                0.0,
                (
                    heat_load * 0.0025
                    + humidity_load * 0.004
                    + ratio * 0.012
                )
                * task_intensity
                / staffing[depot],
            )
            self.worker_strain[index] = max(
                0.0, self.worker_strain[index] * 0.94 + strain_delta
            )
            self.worker_core_temp_c[index] += (
                (37.0 + min(2.5, self.worker_strain[index] * 0.7))
                - self.worker_core_temp_c[index]
            ) * 0.12
            self.worker_dehydration_pct[index] = min(
                12.0,
                self.worker_dehydration_pct[index]
                + max(0.0, heat_load * ratio * 0.018 - 0.025),
            )
            if heat_load >= 5 and ratio >= 0.65:
                self.worker_heat_exposure_hours[index] += 1
            injury_probability = min(
                0.08, max(0.0, self.worker_strain[index] - 0.35) * 0.002
            )
            self.worker_records.append(
                {
                    "worker_id": worker_id,
                    "timestamp": (
                        datetime(2024, 5, 26, tzinfo=timezone.utc)
                        + timedelta(hours=self.hour)
                    ).isoformat(),
                    "air_temperature_c": weather["air_temperature_c"],
                    "relative_humidity_pct": weather["relative_humidity_pct"],
                    "solar_radiation_w_m2": weather["solar_radiation_w_m2"],
                    "wind_speed_m_s": weather["wind_speed_m_s"],
                    "work_rest_ratio": ratio,
                    "shift_start_hour": float(shift_start[depot]),
                    "acclimatization_status": int(self.hour >= 24 or index % 4 == 0),
                    "staffing_density": float(staffing[depot]),
                    "task_intensity": task_intensity,
                    "physiological_heat_strain": float(self.worker_strain[index]),
                    "core_temp_c": float(self.worker_core_temp_c[index]),
                    "psi": float(np.clip(self.worker_strain[index] * 2.0, 0, 10)),
                    "heart_rate_drift": float(self.worker_strain[index] * 8.0),
                    "dehydration_pct": float(self.worker_dehydration_pct[index]),
                    "acute_injury": int(self.rng.random() < injury_probability),
                    "synthetic_data": True,
                }
            )

    def metrics(self) -> dict[str, Any]:
        access = self.road_access.mean(axis=0)
        essential_supply_covered = (
            (self.delivered[:, 0] >= 0.2 * self.initial_demand[:, 0])
            & (self.delivered[:, 2] >= 0.2 * self.initial_demand[:, 2])
        )
        regional_cold_chain_in_range = bool(
            np.all((self.cold_room_c >= 2.0) & (self.cold_room_c <= 8.0))
        )
        delivery_latency_observed = self.delivery_latency_weighted_units > 0
        mean_delivery_latency = (
            self.delivery_latency_weighted_hours / self.delivery_latency_weighted_units
            if delivery_latency_observed
            else 0.0
        )
        return {
            "mean_flood_depth_m": float(self.flood_depth_m.mean()),
            "max_flood_depth_m": float(self.flood_depth_m.max()),
            "proxy_coastal_inland_reach_km": float(INLAND_KM.max()),
            "mean_salinity_ppt": float(self.surface_salinity_ppt.mean()),
            "contaminated_union_fraction": float(np.mean(self.water_contamination >= 0.4)),
            "mean_road_access": float(access.mean()),
            "isolated_union_fraction": float(np.mean(access < 0.2)),
            "assumed_care_deprivation_fraction": float(
                self.scenario.care_deprivation_fraction
            ),
            "care_coverage_proxy_fraction": float(essential_supply_covered.mean()),
            "grid_available_fraction": float(self.grid_available.mean()),
            "cold_chain_uptime": float(
                self.cold_chain_in_range_hours / max(1, self.hour * 3)
            ),
            "regional_cold_chain_in_range": float(regional_cold_chain_in_range),
            "mean_delivery_latency_hours": float(mean_delivery_latency),
            "delivery_latency_observed": float(delivery_latency_observed),
            "infections": float(self.infections.sum()),
            "unmet_demand": float(self.demand.sum()),
            "total_delivered_units": float(self.total_delivered),
            "vaccine_spoilage": float(self.vaccine_spoilage),
            "mean_worker_strain": float(self.worker_strain.mean()),
            "mean_worker_core_temp_c": float(self.worker_core_temp_c.mean()),
            "worker_heat_exposure_hours": float(self.worker_heat_exposure_hours.sum()),
        }
