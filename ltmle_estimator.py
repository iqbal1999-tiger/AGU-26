"""Cross-fitted longitudinal sequential doubly robust policy evaluation.

The demo cohort is wholly synthetic. Real analyses require worker/shift-level
exposure, intervention, mediator, and outcome records; weather alone is not
sufficient to estimate physiological or injury effects.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WEATHER_COLUMNS = ("air_temperature_c", "relative_humidity_pct", "solar_radiation_w_m2", "wind_speed_m_s")
ACTION_COLUMNS = ("work_rest_ratio", "shift_start_hour", "acclimatization_status", "staffing_density")
MEDIATOR_COLUMNS = ("physiological_heat_strain", "core_temp_c", "psi", "heart_rate_drift", "dehydration_pct")
OUTCOME_COLUMN = "acute_injury"
REQUIRED_COLUMNS = ("worker_id", "timestamp", *WEATHER_COLUMNS, *ACTION_COLUMNS, *MEDIATOR_COLUMNS, OUTCOME_COLUMN)


@dataclass(frozen=True)
class ModifiedTreatmentPolicy:
    """Work/rest ratio cap and the organizational MTP applied at each shift."""

    work_fraction_cap: float = 0.5
    label: str = "mandatory_30_30_early_staffed"

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        target = frame.loc[:, ACTION_COLUMNS].astype(float).copy()
        hot = frame["air_temperature_c"].to_numpy() > 33.0
        high_solar = frame["solar_radiation_w_m2"].to_numpy() >= 650.0
        target["work_rest_ratio"] = np.where(
            hot,
            np.minimum(target["work_rest_ratio"], self.work_fraction_cap),
            target["work_rest_ratio"],
        )
        target["shift_start_hour"] = np.maximum(4.0, target["shift_start_hour"] - 2.0)
        target["acclimatization_status"] = 1.0
        target["staffing_density"] = np.where(
            high_solar,
            np.maximum(target["staffing_density"], 1.2),
            target["staffing_density"],
        )
        return target

    def adherence(self, frame: pd.DataFrame) -> np.ndarray:
        hot = frame["air_temperature_c"].to_numpy() > 33.0
        high_solar = frame["solar_radiation_w_m2"].to_numpy() >= 650.0
        ratio_ok = (~hot) | (frame["work_rest_ratio"].to_numpy() <= self.work_fraction_cap + 0.025)
        start_ok = frame["shift_start_hour"].to_numpy() <= 6.0
        acclimatized = frame["acclimatization_status"].to_numpy() >= 0.5
        staffing_ok = (~high_solar) | (frame["staffing_density"].to_numpy() >= 1.2)
        return (ratio_ok & start_ok & acclimatized & staffing_ok).astype(int)


def make_demo_cohort(
    weather_path: str | Path | None = None,
    seed: int = 42,
    workers: int = 100,
    periods: int = 6,
) -> pd.DataFrame:
    """Create explicitly synthetic worker/shift rows, optionally using real weather."""
    if workers < 12 or periods < 2:
        raise ValueError("The demo needs at least 12 workers and 2 shifts per worker.")
    rng = np.random.default_rng(seed)
    if weather_path and Path(weather_path).exists():
        weather = pd.read_csv(weather_path)
        aliases = {
            "air_temperature_c": ("T2M", "temperature_c"),
            "relative_humidity_pct": ("RH2M", "relative_humidity"),
            "solar_radiation_w_m2": ("ALLSKY_SFC_SW_DWN", "solar_radiation"),
            "wind_speed_m_s": ("WS10M", "wind_speed"),
        }
        weather.columns = [str(column).strip().lower() for column in weather.columns]
        for normalized, options in aliases.items():
            if normalized not in weather:
                match = next((name.lower() for name in options if name.lower() in weather), None)
                if match is None:
                    raise ValueError(f"Weather data missing {normalized} or a supported alias.")
                weather[normalized] = weather[match]
        weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True, errors="coerce")
        weather = weather.dropna(subset=["timestamp", *WEATHER_COLUMNS])
        if weather.empty:
            raise ValueError("Weather input contains no complete timestamped observations.")
    else:
        timestamps = pd.date_range("2024-05-20", periods=periods * 24, freq="h", tz="UTC")
        hour = timestamps.hour.to_numpy()
        temperature = 30.5 + 4.2 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.7, len(hour))
        solar = np.maximum(0, 780 * np.sin(np.pi * (hour - 6) / 12))
        weather = pd.DataFrame(
            {
                "timestamp": timestamps,
                "air_temperature_c": temperature,
                "relative_humidity_pct": np.clip(78 - (temperature - 30) * 1.4 + rng.normal(0, 4, len(hour)), 45, 98),
                "solar_radiation_w_m2": solar,
                "wind_speed_m_s": np.clip(rng.normal(2.2, 0.7, len(hour)), 0.1, 6),
            }
        )
    weather = weather.sort_values("timestamp").reset_index(drop=True)
    rows: list[dict[str, object]] = []
    for worker in range(workers):
        prior_strain = float(rng.uniform(0.1, 0.35))
        worker_acclimatized = int(rng.random() < 0.45)
        start_date = pd.Timestamp("2024-05-20", tz="UTC") + pd.Timedelta(days=int(rng.integers(0, 8)))
        for period in range(periods):
            hour = float(rng.choice([5, 6, 7, 8, 9]))
            shift_timestamp = start_date + pd.Timedelta(days=period, hours=hour)
            weather_index = int(np.argmin(np.abs((weather["timestamp"] - shift_timestamp).dt.total_seconds().to_numpy())))
            w = weather.iloc[weather_index]
            task_intensity = float(np.clip(0.72 - 0.25 * prior_strain + rng.normal(0, 0.1), 0.25, 1.0))
            staffing = float(np.clip(rng.lognormal(0.0 + 0.12 * task_intensity, 0.25), 0.5, 1.8))
            work_fraction = float(np.clip(0.78 - 0.18 * prior_strain + rng.normal(0, 0.08), 0.5, 0.95))
            shift_start = float(np.clip(hour + rng.choice([-1, 0, 1]), 4, 10))
            acclimatized = int(worker_acclimatized or rng.random() < 0.04)
            load = (
                float(w["air_temperature_c"])
                + max(0, float(w["relative_humidity_pct"]) - 40) * 0.045
                + float(w["solar_radiation_w_m2"]) * 0.0028
                - float(w["wind_speed_m_s"]) * 0.22
            )
            strain_probability = 1 / (
                1
                + np.exp(
                    -np.clip(
                        -4.1 + 0.12 * (load - 30) + 2.0 * work_fraction + task_intensity
                        - 0.8 * acclimatized - 0.35 * np.log(max(staffing, 0.1))
                        + 0.75 * prior_strain,
                        -20,
                        20,
                    )
                )
            )
            strain = float(np.clip(strain_probability + rng.normal(0, 0.05), 0.02, 0.98))
            injury_risk = 1 / (
                1 + np.exp(-np.clip(-5.3 + 4.5 * strain + 0.55 * task_intensity + 0.4 * prior_strain, -20, 20))
            )
            injury = int(rng.random() < injury_risk)
            rows.append(
                {
                    "worker_id": f"demo_{worker:04d}",
                    "timestamp": shift_timestamp,
                    **{column: float(w[column]) for column in WEATHER_COLUMNS},
                    "task_intensity": task_intensity,
                    "work_rest_ratio": work_fraction,
                    "shift_start_hour": shift_start,
                    "acclimatization_status": acclimatized,
                    "staffing_density": staffing,
                    "physiological_heat_strain": strain,
                    "core_temp_c": 36.8 + 1.2 * strain + rng.normal(0, 0.08),
                    "psi": 1.0 + 8.5 * strain + rng.normal(0, 0.4),
                    "heart_rate_drift": 3.0 + 25.0 * strain + rng.normal(0, 2.0),
                    "dehydration_pct": 0.4 + 2.4 * strain + rng.normal(0, 0.25),
                    "acute_injury": injury,
                    "synthetic_data": True,
                }
            )
            prior_strain = float(np.clip(0.55 * prior_strain + 0.45 * strain + rng.normal(0, 0.05), 0, 1))
    return pd.DataFrame(rows)


def _validate_data(data: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Worker-shift data missing required columns: {', '.join(missing)}")
    frame = data.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    numeric = [*WEATHER_COLUMNS, *ACTION_COLUMNS, *MEDIATOR_COLUMNS, OUTCOME_COLUMN, "task_intensity"]
    if "task_intensity" not in frame:
        frame["task_intensity"] = 0.5
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[["worker_id", "timestamp", *numeric]].isna().any(axis=None):
        raise ValueError("Required worker-shift fields contain missing or non-numeric values.")
    if not frame[OUTCOME_COLUMN].isin([0, 1]).all():
        raise ValueError("acute_injury must be a binary incident outcome (0 or 1).")
    if not frame["relative_humidity_pct"].between(0, 100).all():
        raise ValueError("relative_humidity_pct must be between 0 and 100.")
    if not frame["work_rest_ratio"].between(0, 1).all():
        raise ValueError("work_rest_ratio must be a work fraction between 0 and 1.")
    if not frame["shift_start_hour"].between(0, 24).all():
        raise ValueError("shift_start_hour must be local decimal hours between 0 and 24.")
    if not frame["acclimatization_status"].between(0, 1).all():
        raise ValueError("acclimatization_status must be between 0 and 1.")
    if (frame[["solar_radiation_w_m2", "wind_speed_m_s"]] < 0).any(axis=None):
        raise ValueError("Solar radiation and wind speed must be nonnegative.")
    if (frame["staffing_density"] <= 0).any():
        raise ValueError("staffing_density must be positive.")
    if "synthetic_data" in frame:
        if frame["synthetic_data"].dtype == object:
            frame["synthetic_data"] = (
                frame["synthetic_data"].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
            )
        else:
            frame["synthetic_data"] = frame["synthetic_data"].astype(bool)
    frame = frame.sort_values(["worker_id", "timestamp"]).reset_index(drop=True)
    return frame


def _history_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = frame.copy()
    previous_mediators = []
    for mediator in MEDIATOR_COLUMNS:
        previous = f"previous_{mediator}"
        data[previous] = data.groupby("worker_id")[mediator].shift().fillna(0.0)
        previous_mediators.append(previous)
    data["previous_task_intensity"] = data.groupby("worker_id")["task_intensity"].shift().fillna(0.5)
    for action in ACTION_COLUMNS:
        data[f"previous_{action}"] = data.groupby("worker_id")[action].shift().fillna(data[action].median())
    data["day_of_year"] = data["timestamp"].dt.dayofyear
    histories = [
        *WEATHER_COLUMNS,
        "task_intensity",
        *previous_mediators,
        "previous_task_intensity",
        *(f"previous_{column}" for column in ACTION_COLUMNS),
        "day_of_year",
    ]
    return data, histories


def _new_regressor(seed: int):
    models = [
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Lasso(alpha=0.002, max_iter=5000)),
        make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=60, min_samples_leaf=5, max_features=0.8, n_jobs=1, random_state=seed),
        ),
        make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=7, l2_regularization=1.0, random_state=seed),
        ),
    ]
    return _MeanEnsemble(models)


def _new_classifier(seed: int):
    models = [
        make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=1000, random_state=seed),
        ),
        make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=60, min_samples_leaf=5, n_jobs=1, random_state=seed),
        ),
        make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=7, l2_regularization=1.0, random_state=seed),
        ),
    ]
    return _MeanEnsemble(models, classifier=True)


class _MeanEnsemble:
    def __init__(self, models, classifier: bool = False):
        self.models = models
        self.classifier = classifier

    def fit(self, x, y):
        self.constant = float(np.mean(y))
        self.single_class = self.classifier and len(np.unique(y)) < 2
        self.constant_target = not self.classifier and np.ptp(y) <= 1e-12
        if not self.single_class and not self.constant_target:
            for model in self.models:
                model.fit(x, y)
        return self

    def predict(self, x):
        if self.single_class or self.constant_target:
            return np.full(len(x), self.constant)
        if self.classifier:
            predictions = [
                model.predict_proba(x)[:, list(model.classes_).index(1)]
                if 1 in model.classes_
                else np.zeros(len(x))
                for model in self.models
            ]
        else:
            predictions = [model.predict(x) for model in self.models]
        return np.mean(predictions, axis=0)


def _crossfit_folds(groups: np.ndarray, folds: int, seed: int):
    unique = np.unique(groups)
    if len(unique) < 4:
        raise ValueError("At least four distinct workers are needed for grouped cross-fitting.")
    count = min(max(2, folds), len(unique))
    rng = np.random.default_rng(seed)
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    group_fold = {group: index % count for index, group in enumerate(shuffled)}
    for fold in range(count):
        test = np.array([group_fold[group] == fold for group in groups])
        yield ~test, test


class SequentialDREstimator:
    """Cross-fitted longitudinal one-step sequential DR estimator.

    The binary adherence mechanism represents a bundled organizational regime.
    Continuous action levels are also included in the outcome regressions and
    are modified according to the policy. This is an observational estimator,
    not a substitute for randomization, positivity checks, or local validation.
    """

    def __init__(self, folds: int = 5, seed: int = 42, weight_cap: float = 25.0):
        if folds < 2 or weight_cap <= 0:
            raise ValueError("folds must be at least 2 and weight_cap must be positive.")
        self.folds = folds
        self.seed = seed
        self.weight_cap = weight_cap

    def estimate(self, data: pd.DataFrame, policy: ModifiedTreatmentPolicy, bootstrap: int = 300) -> dict:
        frame = _validate_data(data)
        frame, history_columns = _history_features(frame)
        policy_actions = policy.apply(frame)
        frame["_adherent"] = policy.adherence(frame)
        frame["_period"] = frame.groupby("worker_id").cumcount()
        frame["_policy_actions"] = list(policy_actions.to_numpy())
        frame["_q_next"] = 0.0
        frame["_q_observed"] = 0.0
        frame["_q_policy"] = 0.0
        frame["_g"] = 0.0
        group_values = frame["worker_id"].to_numpy()
        folds = list(_crossfit_folds(group_values, self.folds, self.seed))
        number_periods = int(frame["_period"].max()) + 1

        # Backward sequential regressions; each Q and g prediction is held out
        # by worker, and the next-step pseudo-outcome is linked within worker.
        for period in range(number_periods - 1, -1, -1):
            positions = np.flatnonzero(frame["_period"].to_numpy() == period)
            if not len(positions):
                continue
            current = frame.iloc[positions]
            next_indices = current.index.to_numpy() + 1
            has_next = (
                (next_indices < len(frame))
                & (frame.iloc[np.minimum(next_indices, len(frame) - 1)]["_period"].to_numpy() == period + 1)
                & (frame.iloc[np.minimum(next_indices, len(frame) - 1)]["worker_id"].to_numpy() == current["worker_id"].to_numpy())
            )
            next_q = np.zeros(len(current))
            if has_next.any():
                next_q[has_next] = frame.loc[next_indices[has_next], "_q_policy"].to_numpy()
            z = current[OUTCOME_COLUMN].to_numpy(dtype=float) + (
                1.0 - current[OUTCOME_COLUMN].to_numpy(dtype=float)
            ) * next_q
            observed_x = current.loc[:, [*history_columns, *ACTION_COLUMNS]].to_numpy(dtype=float)
            target_x = current.loc[:, history_columns].copy()
            for column in ACTION_COLUMNS:
                target_x[column] = policy_actions.loc[current.index, column]
            target_x = target_x.loc[:, [*history_columns, *ACTION_COLUMNS]].to_numpy(dtype=float)
            g_x = current.loc[:, history_columns].to_numpy(dtype=float)
            qobs = np.zeros(len(current))
            qpol = np.zeros(len(current))
            ghat = np.zeros(len(current))
            for fold_number, (train_global, test_global) in enumerate(folds):
                train_local = np.isin(current.index.to_numpy(), frame.index[train_global])
                test_local = np.isin(current.index.to_numpy(), frame.index[test_global])
                if not test_local.any() or not train_local.any():
                    continue
                q_model = _new_regressor(self.seed + period * 101 + fold_number)
                q_model.fit(observed_x[train_local], z[train_local])
                qobs[test_local] = q_model.predict(observed_x[test_local])
                qpol[test_local] = q_model.predict(target_x[test_local])
                g_model = _new_classifier(self.seed + period * 211 + fold_number)
                g_model.fit(g_x[train_local], current["_adherent"].to_numpy()[train_local])
                ghat[test_local] = g_model.predict(g_x[test_local])
            frame.loc[current.index, "_q_observed"] = np.clip(qobs, 0.0, 1.0)
            frame.loc[current.index, "_q_policy"] = np.clip(qpol, 0.0, 1.0)
            frame.loc[current.index, "_g"] = np.clip(ghat, 0.03, 1.0)
            frame.loc[current.index, "_q_next"] = next_q

        frame["_residual"] = (
            frame[OUTCOME_COLUMN].to_numpy(dtype=float)
            + (1.0 - frame[OUTCOME_COLUMN].to_numpy(dtype=float)) * frame["_q_next"].to_numpy()
            - frame["_q_observed"].to_numpy()
        )
        frame["_weight"] = 1.0
        for _, indices in frame.groupby("worker_id", sort=False).groups.items():
            cumulative_weight = 1.0
            for index in indices:
                cumulative_weight *= frame.at[index, "_adherent"] / max(frame.at[index, "_g"], 0.03)
                cumulative_weight = min(cumulative_weight, self.weight_cap)
                frame.at[index, "_weight"] = cumulative_weight
        first = frame.groupby("worker_id", sort=False).head(1).set_index("worker_id")
        contribution = (
            frame["_weight"].to_numpy() * frame["_residual"].to_numpy()
        )
        frame["_correction"] = contribution
        correction = frame.groupby("worker_id", sort=False)["_correction"].sum()
        worker_scores = (first["_q_policy"] + correction.reindex(first.index)).clip(0, 1)
        worker_observed = frame.groupby("worker_id", sort=False)[OUTCOME_COLUMN].max().reindex(worker_scores.index)
        worker_effects = worker_scores - worker_observed
        risk = float(worker_scores.mean())
        observed_risk = float(worker_observed.mean())
        effect = float(worker_effects.mean())
        rng = np.random.default_rng(self.seed + 919)
        values = worker_effects.to_numpy(dtype=float)
        if bootstrap > 0:
            sampled = rng.integers(0, len(values), size=(bootstrap, len(values)))
            bootstrap_means = values[sampled].mean(axis=1)
            lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
        else:
            standard_error = float(worker_effects.std(ddof=1) / np.sqrt(len(worker_effects)))
            lower, upper = effect - 1.96 * standard_error, effect + 1.96 * standard_error
        return {
            "policy": policy.label,
            "risk": risk,
            "observed_risk": observed_risk,
            "risk_difference": effect,
            "risk_difference_ci_lower": float(lower),
            "risk_difference_ci_upper": float(upper),
            "risk_reduction": -effect,
            "n_workers": int(len(worker_scores)),
            "n_shifts": int(len(frame)),
            "adherence_rate": float(frame["_adherent"].mean()),
            "max_weight": float(frame["_weight"].max()),
            "synthetic_data": bool(frame.get("synthetic_data", pd.Series(False)).astype(bool).all()),
            "_worker_scores": worker_scores,
            "_worker_effects": worker_effects,
        }


def load_worker_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Worker-shift CSV with required causal variables.")
    parser.add_argument("--demo", action="store_true", help="Generate and use explicitly synthetic cohort data.")
    parser.add_argument("--weather", type=Path, help="Optional NASA POWER hourly CSV for demo weather.")
    parser.add_argument("--output", type=Path, default=Path("results/causal_estimates.csv"))
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    if arguments.demo == bool(arguments.data):
        parser.error("Choose exactly one of --demo or --data.")
    data = make_demo_cohort(arguments.weather, seed=arguments.seed) if arguments.demo else load_worker_data(arguments.data)
    result = SequentialDREstimator(seed=arguments.seed).estimate(data, ModifiedTreatmentPolicy(), bootstrap=300)
    output = arguments.output
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{key: value for key, value in result.items() if not key.startswith("_")}]).to_csv(output, index=False)
    print(f"Saved {result['policy']} estimate to {output}")
    print(
        f"Risk difference: {result['risk_difference']:+.4f} "
        f"(95% worker-bootstrap CI {result['risk_difference_ci_lower']:+.4f}, "
        f"{result['risk_difference_ci_upper']:+.4f}); "
        f"synthetic_data={result['synthetic_data']}"
    )


if __name__ == "__main__":
    main()
