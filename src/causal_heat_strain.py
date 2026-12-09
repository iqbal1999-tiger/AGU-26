"""Causal heat-strain analysis for outdoor relief and grid-repair workers.

The structural model keeps air temperature, relative humidity, solar radiation,
and wind speed as distinct exogenous parents of physiological heat strain.
Organizational treatments affect strain, and strain mediates their effect on
acute injury. Previous strain also influences later task assignment, making
the generated data longitudinal with treatment-confounder feedback.

This is a research utility, not a clinical or operational decision system.
Install numpy, pandas, matplotlib, scikit-learn, and econml to run the analysis.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCM_DAG = {
    "ambient_temperature": ("physiological_heat_strain",),
    "relative_humidity": ("physiological_heat_strain",),
    "solar_radiation": ("physiological_heat_strain",),
    "wind_speed": ("physiological_heat_strain",),
    "work_rest_ratio": ("physiological_heat_strain",),
    "shift_start_hour": ("physiological_heat_strain",),
    "acclimatization_status": ("physiological_heat_strain",),
    "staffing_density": ("physiological_heat_strain",),
    "prior_heat_strain": ("task_intensity", "work_rest_ratio", "physiological_heat_strain"),
    "task_intensity": ("physiological_heat_strain", "acute_injury"),
    "physiological_heat_strain": ("acute_injury",),
}

WEATHER_COLUMNS = (
    "ambient_temperature",
    "relative_humidity",
    "solar_radiation",
    "wind_speed",
)
TREATMENT_COLUMNS = (
    "work_rest_ratio",
    "shift_start_hour",
    "acclimatization_status",
    "staffing_density",
)
OUTCOME_COLUMN = "acute_injury"
FEATURE_COLUMNS = (
    *WEATHER_COLUMNS,
    "prior_heat_strain",
    "task_intensity",
)

_WEATHER_ALIASES = {
    "ambient_temperature": (
        "temperature",
        "temp",
        "t2m",
        "temperature_2m",
        "temp_c",
        "temperature_c",
    ),
    "relative_humidity": ("humidity", "rh", "rh2m", "relative_humidity_2m", "rh_percent"),
    "solar_radiation": (
        "solar_rad",
        "solar",
        "shortwave_radiation",
        "allsky_sfc_sw_dwn",
        "ssrd",
        "surface_solar_radiation",
    ),
    "wind_speed": ("wind", "ws10m", "wind_speed_10m", "ws", "wind_m_s"),
}
_TIME_ALIASES = ("datetime", "timestamp", "date_time", "shift_datetime", "valid_time", "shift_date", "time", "date")
_LOG_ALIASES = {
    "work_rest_ratio": ("work_rest", "work_fraction", "work_ratio"),
    "shift_start_hour": ("start_hour", "shift_start", "shift_start_time", "start_time_hour"),
    "acclimatization_status": ("acclimatized", "acclimatization", "acclimation_status"),
    "staffing_density": ("staff_density", "crew_density", "staffing_level"),
    "task_intensity": ("task_load", "task_demand", "physical_task_intensity"),
    "prior_heat_strain": ("previous_heat_strain", "lagged_heat_strain", "prior_strain"),
    "physiological_heat_strain": ("heat_strain", "strain", "physiological_strain"),
    "acute_injury": ("injury", "injury_occurred", "acute_injury_event"),
}


def _ensure_directories(project_root: str | Path | None = None) -> tuple[Path, Path, Path]:
    root = Path(project_root).expanduser().resolve() if project_root else Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    figures_dir = root / "results" / "figures"
    for directory in (raw_dir, processed_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return raw_dir, processed_dir, figures_dir


def _sigmoid(value: float | np.ndarray) -> float | np.ndarray:
    value = np.clip(value, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-value))


def _thermal_load(
    temp: float,
    humidity: float,
    solar_rad: float,
    wind_speed: float,
    shift_start_hour: float,
) -> float:
    """Approximate heat load while retaining each meteorological input."""
    humidity_effect = max(0.0, humidity - 40.0) * 0.055
    solar_effect = max(0.0, solar_rad) * 0.003
    wind_cooling = min(max(wind_speed, 0.0), 8.0) * 0.25
    later_shift_effect = max(0.0, shift_start_hour - 5.0) * 0.35
    return temp + humidity_effect + solar_effect - wind_cooling + later_shift_effect


def _heat_strain(
    temp: float,
    humidity: float,
    solar_rad: float,
    wind_speed: float,
    work_rest_ratio: float,
    shift_start_hour: float,
    acclimatized: float,
    staffing_density: float,
    task_intensity: float = 0.55,
    prior_strain: float = 0.0,
) -> float:
    load = _thermal_load(temp, humidity, solar_rad, wind_speed, shift_start_hour)
    logit = (
        -3.1
        + 0.20 * (load - 30.0)
        + 2.0 * (work_rest_ratio - 0.5)
        + 0.8 * (task_intensity - 0.5)
        - 0.65 * acclimatized
        - 0.25 * math.log(max(staffing_density, 0.1))
        + 0.30 * prior_strain
    )
    return float(_sigmoid(logit))


def _validate_helper_inputs(
    temp: float,
    humidity: float,
    solar_rad: float,
    wind_speed: float,
    work_rest_ratio: float,
    shift_start_hour: float,
    acclimatized: float,
    staffing_density: float,
) -> tuple[float, ...]:
    values = (temp, humidity, solar_rad, wind_speed, work_rest_ratio, shift_start_hour, acclimatized, staffing_density)
    try:
        numeric = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError("Worker-efficiency inputs must be finite numeric values.") from error
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("Worker-efficiency inputs must be finite numeric values.")
    temp, humidity, solar_rad, wind_speed, work_rest_ratio, shift_start_hour, acclimatized, staffing_density = numeric
    if not 0.0 <= humidity <= 100.0:
        raise ValueError("humidity must be relative humidity in percent (0 to 100).")
    if solar_rad < 0.0 or wind_speed < 0.0 or staffing_density <= 0.0:
        raise ValueError("solar_rad and wind_speed must be nonnegative; staffing_density must be positive.")
    if not 0.0 <= acclimatized <= 1.0:
        raise ValueError("acclimatized must be between 0 and 1.")
    return (
        temp,
        humidity,
        solar_rad,
        wind_speed,
        float(np.clip(work_rest_ratio, 0.5, 0.9)),
        float(np.clip(shift_start_hour, 5.0, 10.0)),
        acclimatized,
        staffing_density,
    )


def get_worker_efficiency(
    temp: float,
    humidity: float,
    solar_rad: float,
    wind_speed: float,
    work_rest_ratio: float,
    shift_start_hour: float,
    acclimatized: int | float = 1,
    staffing_density: float = 1.0,
) -> tuple[float, float]:
    """Return effective capacity and acute-injury probability, each in [0, 1].

    Temperature is in degrees Celsius, humidity in percent, solar radiation in
    W/m², wind speed in m/s, and shift start in local decimal hours. The
    work/rest input is the fraction of each work cycle spent working; values
    outside the feasible 0.50–0.90 interval are clipped.
    """
    (
        temp,
        humidity,
        solar_rad,
        wind_speed,
        work_rest_ratio,
        shift_start_hour,
        acclimatized,
        staffing_density,
    ) = _validate_helper_inputs(
        temp,
        humidity,
        solar_rad,
        wind_speed,
        work_rest_ratio,
        shift_start_hour,
        acclimatized,
        staffing_density,
    )
    strain = _heat_strain(
        temp,
        humidity,
        solar_rad,
        wind_speed,
        work_rest_ratio,
        shift_start_hour,
        acclimatized,
        staffing_density,
    )
    capacity = float(np.clip(1.0 - 0.55 * strain - 0.18 * (work_rest_ratio - 0.5), 0.0, 1.0))
    injury_probability = float(_sigmoid(-5.0 + 5.0 * strain + 0.35 * (work_rest_ratio - 0.5)))
    return capacity, injury_probability


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [
        str(column).strip().lower().replace("-", "_").replace(" ", "_")
        for column in result.columns
    ]
    return result


def _rename_aliases(frame: pd.DataFrame, aliases: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    result = _normalize_columns(frame)
    rename: dict[str, str] = {}
    for target, options in aliases.items():
        if target not in result.columns:
            for option in options:
                normalized = option.strip().lower().replace("-", "_").replace(" ", "_")
                if normalized in result.columns:
                    rename[normalized] = target
                    break
    return result.rename(columns=rename)


def _find_time_column(frame: pd.DataFrame) -> str:
    for name in _TIME_ALIASES:
        if name in frame.columns:
            return name
    raise ValueError(
        "Input data needs a date/time column (for example timestamp, datetime, or date)."
    )


def _parse_observation_time(frame: pd.DataFrame, fallback_column: str | None = None) -> pd.Series:
    for year_column, month_column, day_column in (("year", "mo", "dy"), ("year", "month", "day")):
        if all(column in frame for column in (year_column, month_column, day_column)):
            parts: dict[str, pd.Series] = {
                "year": pd.to_numeric(frame[year_column], errors="coerce"),
                "month": pd.to_numeric(frame[month_column], errors="coerce"),
                "day": pd.to_numeric(frame[day_column], errors="coerce"),
            }
            for hour_column in ("hr", "hour"):
                if hour_column in frame:
                    parts["hour"] = pd.to_numeric(frame[hour_column], errors="coerce")
                    break
            return pd.to_datetime(parts, errors="coerce")
    if fallback_column is None:
        fallback_column = _find_time_column(frame)
    return pd.to_datetime(frame[fallback_column], errors="coerce")


def _parse_shift_hour(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    text = values.astype("string").str.strip()
    parsed = text.str.extract(r"(?i)^(\d{1,2}):(\d{2})(?::\d{2})?\s*(am|pm)?$")
    hours = pd.to_numeric(parsed[0], errors="coerce")
    minutes = pd.to_numeric(parsed[1], errors="coerce")
    meridiem = parsed[2].str.lower()
    hours = hours.where(meridiem != "pm", hours % 12 + 12)
    hours = hours.where(meridiem != "am", hours % 12)
    return numeric.fillna(hours + minutes.fillna(0.0) / 60.0)


def _load_weather(path: Path) -> pd.DataFrame:
    weather = _rename_aliases(pd.read_csv(path), _WEATHER_ALIASES)
    missing = [column for column in WEATHER_COLUMNS if column not in weather]
    if missing:
        raise ValueError(f"{path} is missing meteorological columns: {', '.join(missing)}")
    time_column = next((name for name in _TIME_ALIASES if name in weather), None)
    weather["observation_time"] = _parse_observation_time(weather, time_column)
    if weather["observation_time"].isna().all():
        raise ValueError(f"No valid date/time values found in {path}.")
    for column in WEATHER_COLUMNS:
        weather[column] = pd.to_numeric(weather[column], errors="coerce")
    weather = weather.dropna(subset=["observation_time"])
    weather = weather.groupby("observation_time", as_index=False)[list(WEATHER_COLUMNS)].mean()
    if weather["ambient_temperature"].median() > 100.0:
        weather["ambient_temperature"] -= 273.15
    observation_spacing = weather["observation_time"].diff().dt.total_seconds().median()
    if weather["solar_radiation"].median() <= 35.0 and observation_spacing >= 20.0 * 3600.0:
        weather["solar_radiation"] *= 1000.0 / 24.0
    elif weather["solar_radiation"].median() > 1000.0:
        weather["solar_radiation"] /= 3600.0
    for column in WEATHER_COLUMNS:
        weather[column] = weather[column].fillna(weather[column].median())
    return weather.sort_values("observation_time").reset_index(drop=True)


def _load_shift_logs(path: Path) -> pd.DataFrame:
    logs = _rename_aliases(pd.read_csv(path), _LOG_ALIASES)
    time_column = next((name for name in _TIME_ALIASES if name in logs), None)
    logs["shift_date"] = _parse_observation_time(logs, time_column)
    if logs["shift_date"].isna().all():
        raise ValueError(f"No valid date/time values found in {path}.")
    if "shift_start_hour" not in logs:
        inferred_hour = logs["shift_date"].dt.hour.astype(float)
        logs["shift_start_hour"] = inferred_hour.mask(inferred_hour == 0.0, 6.0)
    logs["shift_start_hour"] = _parse_shift_hour(logs["shift_start_hour"])
    for column, default in (
        ("work_rest_ratio", 0.70),
        ("acclimatization_status", 0.0),
        ("staffing_density", 1.0),
        ("task_intensity", 0.55),
        ("prior_heat_strain", 0.0),
    ):
        if column not in logs:
            logs[column] = default
        logs[column] = pd.to_numeric(logs[column], errors="coerce").fillna(default)
    if OUTCOME_COLUMN not in logs:
        raise ValueError(
            f"{path} must contain an acute injury outcome column "
            "(acute_injury, injury, or injury_occurred); outcomes are not inferred for real records."
        )
    logs[OUTCOME_COLUMN] = pd.to_numeric(logs[OUTCOME_COLUMN], errors="coerce")
    logs = logs.dropna(subset=["shift_date", "shift_start_hour", OUTCOME_COLUMN])
    return logs.reset_index(drop=True)


def _synthetic_weather(seed: int, days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2024-05-01", periods=days * 24, freq="h")
    day_of_year = hours.dayofyear.to_numpy()
    hour = hours.hour.to_numpy()
    daily_heat = 31.0 + 3.8 * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0)
    seasonal_heat = 1.2 * np.sin(2.0 * np.pi * day_of_year / 365.0)
    temperature = daily_heat + seasonal_heat + rng.normal(0.0, 0.8, len(hours))
    humidity = np.clip(76.0 - 0.42 * (temperature - 30.0) + rng.normal(0.0, 5.0, len(hours)), 48.0, 98.0)
    daylight = np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 12.0))
    solar = np.clip(850.0 * daylight * rng.uniform(0.55, 1.0, len(hours)), 0.0, 950.0)
    wind = np.clip(rng.normal(2.4, 0.9, len(hours)) + 0.4 * np.sin(2.0 * np.pi * hour / 24.0), 0.2, 7.0)
    return pd.DataFrame(
        {
            "timestamp": hours,
            "ambient_temperature": temperature,
            "relative_humidity": humidity,
            "solar_radiation": solar,
            "wind_speed": wind,
        }
    )


def _make_synthetic_logs(weather: pd.DataFrame, seed: int, workers: int = 120, shifts: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    available_dates = pd.to_datetime(weather["timestamp"]).dt.normalize().drop_duplicates().to_numpy()
    records: list[dict[str, Any]] = []
    for worker in range(workers):
        acclimatized = int(rng.random() < 0.48)
        prior_strain = float(rng.uniform(0.05, 0.25))
        chosen_dates = np.sort(rng.choice(available_dates, size=shifts, replace=False))
        for shift_index, date in enumerate(chosen_dates):
            date = pd.Timestamp(date)
            # Recent strain shifts the next assignment toward lighter tasks and
            # more rest, while high-demand days constrain those adjustments.
            demand_pressure = float(rng.uniform(0.0, 1.0))
            task_intensity = float(np.clip(0.72 + 0.18 * demand_pressure - 0.45 * prior_strain + rng.normal(0, 0.08), 0.2, 1.0))
            work_rest_ratio = float(np.clip(0.82 - 0.23 * prior_strain + 0.08 * demand_pressure + rng.normal(0, 0.035), 0.5, 0.9))
            shift_start_hour = float(rng.choice([5.0, 6.0, 7.0, 8.0, 9.0, 10.0], p=[0.13, 0.22, 0.24, 0.18, 0.14, 0.09]))
            staffing_density = float(np.clip(rng.lognormal(mean=-0.05 + 0.15 * demand_pressure, sigma=0.22), 0.55, 1.8))
            observation_time = date + pd.Timedelta(hours=shift_start_hour)
            weather_row = weather.iloc[(weather["timestamp"] - observation_time).abs().argmin()]
            strain = _heat_strain(
                float(weather_row["ambient_temperature"]),
                float(weather_row["relative_humidity"]),
                float(weather_row["solar_radiation"]),
                float(weather_row["wind_speed"]),
                work_rest_ratio,
                shift_start_hour,
                acclimatized,
                staffing_density,
                task_intensity,
                prior_strain,
            )
            injury_probability = float(
                _sigmoid(-5.0 + 5.0 * strain + 0.75 * (task_intensity - 0.5) + 0.25 * prior_strain)
            )
            injury = int(rng.random() < injury_probability)
            records.append(
                {
                    "worker_id": f"worker_{worker + 1:03d}",
                    "timestamp": observation_time,
                    "work_rest_ratio": work_rest_ratio,
                    "shift_start_hour": shift_start_hour,
                    "acclimatization_status": acclimatized,
                    "staffing_density": staffing_density,
                    "task_intensity": task_intensity,
                    "prior_heat_strain": prior_strain,
                    "physiological_heat_strain": strain,
                    "acute_injury": injury,
                    "synthetic_data": True,
                }
            )
            prior_strain = float(np.clip(0.55 * prior_strain + 0.45 * strain + rng.normal(0.0, 0.04), 0.0, 1.0))
    return pd.DataFrame.from_records(records)


def _write_sample_inputs(raw_dir: Path, seed: int) -> tuple[Path, Path]:
    weather_path = raw_dir / "weather_heat_data.csv"
    logs_path = raw_dir / "worker_shift_logs.csv"
    if not weather_path.exists():
        _synthetic_weather(seed).to_csv(weather_path, index=False)
    if not logs_path.exists():
        weather = _load_weather(weather_path).rename(columns={"observation_time": "timestamp"})
        _make_synthetic_logs(weather, seed).to_csv(logs_path, index=False)
    return weather_path, logs_path


def load_longitudinal_data(
    project_root: str | Path | None = None,
    weather_path: str | Path | None = None,
    worker_logs_path: str | Path | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load real weather and shift CSVs, generating only missing sample inputs."""
    raw_dir, _, _ = _ensure_directories(project_root)
    selected_weather = Path(weather_path).expanduser().resolve() if weather_path else raw_dir / "weather_heat_data.csv"
    selected_logs = Path(worker_logs_path).expanduser().resolve() if worker_logs_path else raw_dir / "worker_shift_logs.csv"
    if not selected_weather.exists() or not selected_logs.exists():
        if selected_weather.parent == raw_dir and selected_logs.parent == raw_dir:
            _write_sample_inputs(raw_dir, seed)
        else:
            raise FileNotFoundError(
                "Both weather and worker shift CSVs are required when using custom paths. "
                "Default-path sample data are generated only for missing files."
            )
    weather = _load_weather(selected_weather)
    logs = _load_shift_logs(selected_logs)
    logs["weather_match_time"] = logs["shift_date"].dt.normalize() + pd.to_timedelta(
        logs["shift_start_hour"], unit="h"
    )
    weather = weather.rename(columns={"observation_time": "weather_time"}).sort_values("weather_time")
    logs = logs.sort_values("weather_match_time")
    combined = pd.merge_asof(
        logs,
        weather,
        left_on="weather_match_time",
        right_on="weather_time",
        direction="nearest",
        tolerance=pd.Timedelta("36h"),
    )
    if combined[list(WEATHER_COLUMNS)].isna().any(axis=None):
        raise ValueError(
            "Some worker shifts could not be matched to weather observations within 36 hours; "
            "check timestamps or provide closer weather records."
        )
    for column in TREATMENT_COLUMNS:
        combined[column] = pd.to_numeric(combined[column], errors="coerce")
    combined["acclimatization_status"] = combined["acclimatization_status"].clip(0, 1)
    combined["work_rest_ratio"] = combined["work_rest_ratio"].clip(0.5, 0.9)
    combined["shift_start_hour"] = combined["shift_start_hour"].clip(5, 10)
    combined["staffing_density"] = combined["staffing_density"].clip(lower=0.1)
    combined["task_intensity"] = pd.to_numeric(combined["task_intensity"], errors="coerce").fillna(0.55).clip(0, 1)
    combined["prior_heat_strain"] = pd.to_numeric(combined["prior_heat_strain"], errors="coerce").fillna(0).clip(0, 1)
    combined[OUTCOME_COLUMN] = combined[OUTCOME_COLUMN].astype(int).clip(0, 1)
    if combined[FEATURE_COLUMNS].isna().any(axis=None) or combined[list(TREATMENT_COLUMNS)].isna().any(axis=None):
        raise ValueError("Worker records contain missing values in required model fields.")
    return combined.reset_index(drop=True)


def _fit_econml_dml(data: pd.DataFrame, seed: int) -> Any:
    try:
        from econml.dml import LinearDML
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    except ImportError as error:
        raise ImportError(
            "Causal estimation requires econml and scikit-learn. Install econml, scikit-learn, "
            "numpy, pandas, and matplotlib, then rerun the script."
        ) from error
    if len(data) < 18:
        raise ValueError("At least 18 worker-shift records are required for cross-fitted DML.")
    estimator = LinearDML(
        model_y=HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, random_state=seed),
        model_t=ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5, random_state=seed, n_jobs=-1),
        discrete_treatment=False,
        cv=3,
        random_state=seed,
    )
    estimator.fit(
        data[OUTCOME_COLUMN].to_numpy(dtype=float),
        data[list(TREATMENT_COLUMNS)].to_numpy(dtype=float),
        X=data[list(FEATURE_COLUMNS)].to_numpy(dtype=float),
    )
    return estimator


def _policy_effects(model: Any, data: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    x = data[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    observed = data[list(TREATMENT_COLUMNS)].to_numpy(dtype=float)
    policy = observed.copy()
    policy[:, 0] = np.minimum(policy[:, 0], 0.70)
    policy[:, 1] = np.minimum(policy[:, 1], 6.0)
    policy_effect = np.asarray(model.effect(X=x, T0=observed, T1=policy)).reshape(len(data), -1).mean(axis=1)
    effect_rows = pd.DataFrame(
        {
            "worker_id": data["worker_id"] if "worker_id" in data else np.arange(len(data)),
            "timestamp": data["shift_date"],
            "observed_injury": data[OUTCOME_COLUMN].to_numpy(),
            "policy_injury_risk_change": policy_effect,
            "estimated_injury_risk_reduction": -policy_effect,
            "policy_work_rest_ratio": policy[:, 0],
            "policy_shift_start_hour": policy[:, 1],
            "policy_acclimatization_status": policy[:, 2],
            "policy_staffing_density": policy[:, 3],
        }
    )
    effect_rows.to_csv(output_path, index=False)
    return effect_rows


def _plot_policy_curve(
    model: Any,
    data: pd.DataFrame,
    effects: pd.DataFrame,
    output_path: Path,
) -> None:
    x = data[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    baseline = data[list(TREATMENT_COLUMNS)].to_numpy(dtype=float)
    observed_risk = float(data[OUTCOME_COLUMN].mean())
    ratios = np.linspace(0.5, 0.9, 9)
    counterfactual_risks: list[float] = []
    capacities: list[float] = []
    for ratio in ratios:
        intervention = baseline.copy()
        intervention[:, 0] = ratio
        intervention[:, 1] = np.minimum(intervention[:, 1], 6.0)
        changes = np.asarray(model.effect(X=x, T0=baseline, T1=intervention)).reshape(len(data), -1).mean(axis=1)
        counterfactual_risks.append(float(np.clip(observed_risk + changes.mean(), 0.0, 1.0)))
        capacities.append(
            float(
                np.mean(
                    [
                        get_worker_efficiency(
                            row.ambient_temperature,
                            row.relative_humidity,
                            row.solar_radiation,
                            row.wind_speed,
                            ratio,
                            min(row.shift_start_hour, 6.0),
                            row.acclimatization_status,
                            row.staffing_density,
                        )[0]
                        for row in data.itertuples(index=False)
                    ]
                )
            )
        )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(ratios, counterfactual_risks, marker="o", color="#b33b32")
    axes[0].axhline(observed_risk, color="gray", linestyle="--", label="Observed average")
    axes[0].set(title="Counterfactual injury risk", xlabel="Work fraction per cycle", ylabel="Estimated injury probability")
    axes[0].set_ylim(0, min(1.0, max(0.15, max(counterfactual_risks + [observed_risk]) * 1.25)))
    axes[0].legend(frameon=False)
    axes[1].plot(ratios, capacities, marker="o", color="#287a5a")
    axes[1].set(title="Estimated worker capacity", xlabel="Work fraction per cycle", ylabel="Effective capacity (0–1)")
    axes[1].set_ylim(0, 1)
    figure.suptitle(
        f"Rest/early-start policy mean estimated injury-risk change: "
        f"{effects['policy_injury_risk_change'].mean():+.3f}"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_analysis(
    project_root: str | Path | None = None,
    weather_path: str | Path | None = None,
    worker_logs_path: str | Path | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit cross-fitted EconML DML, estimate feasible policies, and save outputs."""
    _, processed_dir, figures_dir = _ensure_directories(project_root)
    data = load_longitudinal_data(project_root, weather_path, worker_logs_path, seed)
    model = _fit_econml_dml(data, seed)
    effects = _policy_effects(model, data, processed_dir / "causal_heat_effects.csv")
    _plot_policy_curve(model, data, effects, figures_dir / "causal_heat_strain.png")
    return data, effects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--weather", type=Path, default=None, help="Weather CSV; defaults to data/raw/weather_heat_data.csv")
    parser.add_argument("--worker-logs", type=Path, default=None, help="Shift CSV; defaults to data/raw/worker_shift_logs.csv")
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    data, effects = run_analysis(
        project_root=arguments.project_root,
        weather_path=arguments.weather,
        worker_logs_path=arguments.worker_logs,
        seed=arguments.seed,
    )
    print(
        f"Analyzed {len(data)} worker shifts. Mean estimated injury-risk change under "
        f"the feasible rest/early-start policy: {effects['policy_injury_risk_change'].mean():+.4f}. "
        "Interpret estimates as observational and assumption-dependent."
    )


if __name__ == "__main__":
    main()
