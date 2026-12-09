"""Reproducible baseline and compound-hazard scenarios for the GBM IAM."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class IAMScenario:
    """Explicit, editable scenario assumptions; not fitted event parameters."""

    name: str = "baseline"
    horizon_hours: int = 72
    seed: int = 42
    surge_m: float = 1.2
    wind_m_s: float = 18.0
    rainfall_mm_hr: float = 22.0
    rainfall_multiplier: float = 0.4
    heatwave_c: float = 0.0
    grid_outage_probability: float = 0.30
    road_outage_multiplier: float = 1.0
    care_deprivation_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.horizon_hours < 1:
            raise ValueError("horizon_hours must be positive")
        if any(
            value < 0
            for value in (
                self.surge_m,
                self.wind_m_s,
                self.rainfall_mm_hr,
                self.rainfall_multiplier,
                self.heatwave_c,
                self.road_outage_multiplier,
            )
        ):
            raise ValueError("hazard and outage multipliers must be nonnegative")
        if not 0 <= self.grid_outage_probability <= 1:
            raise ValueError("grid_outage_probability must be in [0, 1]")
        if not 0 <= self.care_deprivation_fraction <= 1:
            raise ValueError("care_deprivation_fraction must be in [0, 1]")


def scenario_suite(horizon_hours: int = 72, seed: int = 42) -> tuple[IAMScenario, ...]:
    """Return mild baseline, Remal-like compound, and severe stress-test cases."""
    baseline = IAMScenario(
        name="baseline",
        horizon_hours=horizon_hours,
        seed=seed,
        surge_m=0.55,
        wind_m_s=12.0,
        rainfall_mm_hr=10.0,
        rainfall_multiplier=0.15,
        heatwave_c=0.0,
        grid_outage_probability=0.12,
        road_outage_multiplier=0.75,
    )
    remal = IAMScenario(
        name="remal_like_compound",
        horizon_hours=horizon_hours,
        seed=seed,
        surge_m=1.6,
        wind_m_s=30.0,
        rainfall_mm_hr=38.0,
        rainfall_multiplier=0.65,
        heatwave_c=2.0,
        grid_outage_probability=0.48,
        road_outage_multiplier=1.15,
        care_deprivation_fraction=0.82,
    )
    severe = replace(
        remal,
        name="severe_grid_road_heat_stress",
        surge_m=2.1,
        wind_m_s=38.0,
        rainfall_mm_hr=55.0,
        rainfall_multiplier=0.9,
        heatwave_c=4.0,
        grid_outage_probability=0.72,
        road_outage_multiplier=1.55,
        care_deprivation_fraction=0.90,
    )
    return baseline, remal, severe
