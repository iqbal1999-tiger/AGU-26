"""Hydro-epidemiological network simulation for post-cyclone GBM delta scenarios.

Dependencies: numpy, pandas, networkx, and matplotlib.

Input nodes may be CSV or GeoJSON FeatureCollections. Node CSVs should include
``node_id`` and may include ``node_type``, ``latitude``, ``longitude``,
``population``, ``initial_infected``, ``inundation``, ``salinity``, and
``water_stress``. Edges may be CSV or GeoJSON and should include ``source`` and
``target``; optional fields include ``edge_type``, ``travel_time``, ``capacity``,
``inundation``, and ``one_way``. Inundation attributes are normalized to [0, 1].

The epidemiological and supply-effect parameters are scenario assumptions, not
clinical forecasts. Calibrate them against locally appropriate evidence before
using model outputs for decisions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


_NODE_TYPES = {"depot", "clinic", "village"}
_EDGE_TYPES = {"road", "river", "boat"}
_NODE_CANDIDATES = ("delta_nodes.csv", "delta_nodes.geojson", "delta_nodes.json")
_EDGE_CANDIDATES = ("delta_edges.csv", "delta_edges.geojson", "delta_edges.json")


def _as_float(value: Any, default: float) -> float:
    """Return a finite float or a documented fallback."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _read_geodata(path: Path) -> pd.DataFrame:
    """Read a CSV or GeoJSON FeatureCollection into a flat DataFrame."""
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() not in {".json", ".geojson"}:
        raise ValueError(f"Unsupported data format: {path}")
    with path.open(encoding="utf-8") as stream:
        document = json.load(stream)
    features = document.get("features", []) if isinstance(document, dict) else []
    records: list[dict[str, Any]] = []
    for feature in features:
        properties = dict(feature.get("properties") or {})
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates")
        kind = geometry.get("type")
        if kind == "Point" and coordinates and len(coordinates) >= 2:
            properties.setdefault("longitude", coordinates[0])
            properties.setdefault("latitude", coordinates[1])
        elif kind == "LineString" and coordinates:
            properties.setdefault("geometry_coordinates", coordinates)
        records.append(properties)
    if not records:
        raise ValueError(f"No features found in {path}")
    return pd.DataFrame.from_records(records)


def _first_existing(raw_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    return next((raw_dir / name for name in candidates if (raw_dir / name).is_file()), None)


class HydroEpidemiologicalNetwork:
    """Flood-aware transport graph coupled to a node-level SEIR model.

    Args:
        project_root: Repository root. Defaults to the parent of ``src/``.
        nodes_path: Optional explicit node CSV/GeoJSON path.
        edges_path: Optional explicit edge CSV/GeoJSON path.
        seed: Random seed for reproducible scenario initialization.
        surge_level: Scenario surge severity in [0, 1], used with local
            inundation attributes to estimate node and edge flooding.
        beta: Baseline transmission rate per day.
        incubation_rate: Exposed-to-infectious transition rate per day.
        recovery_rate: Baseline infectious-to-recovered transition rate per day.
    """

    def __init__(
        self,
        project_root: str | Path | None = None,
        nodes_path: str | Path | None = None,
        edges_path: str | Path | None = None,
        seed: int = 42,
        surge_level: float = 0.75,
        beta: float = 0.32,
        incubation_rate: float = 1.0 / 3.0,
        recovery_rate: float = 1.0 / 5.0,
        flood_recession_rate: float = 0.03,
    ) -> None:
        default_root = Path(__file__).resolve().parents[1]
        self.project_root = Path(project_root).expanduser().resolve() if project_root else default_root
        self.raw_dir = self.project_root / "data" / "raw"
        self.processed_dir = self.project_root / "data" / "processed"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.seed = int(seed)
        self.surge_level = self._bounded(surge_level, "surge_level")
        self.beta = self._positive(beta, "beta")
        self.incubation_rate = self._positive(incubation_rate, "incubation_rate")
        self.recovery_rate = self._positive(recovery_rate, "recovery_rate")
        self.flood_recession_rate = self._positive(flood_recession_rate, "flood_recession_rate")

        self.nodes_path = Path(nodes_path).expanduser().resolve() if nodes_path else _first_existing(
            self.raw_dir, _NODE_CANDIDATES
        )
        self.edges_path = Path(edges_path).expanduser().resolve() if edges_path else _first_existing(
            self.raw_dir, _EDGE_CANDIDATES
        )
        if self.nodes_path is None and self.edges_path is None:
            self.nodes_path = self.raw_dir / _NODE_CANDIDATES[0]
            self._write_sample_nodes(self.nodes_path)
            self.edges_path = self.raw_dir / _EDGE_CANDIDATES[0]
            self._write_sample_edges(self.edges_path)
        elif self.nodes_path is None or self.edges_path is None:
            missing = "nodes" if self.nodes_path is None else "edges"
            raise FileNotFoundError(
                f"Found only one half of the network dataset; provide matching node and edge files "
                f"or remove the partial dataset to generate the demo. Missing {missing} file."
            )

        self._node_frame = self._normalize_nodes(_read_geodata(self.nodes_path))
        self._edge_frame = self._normalize_edges(_read_geodata(self.edges_path))
        self.graph = nx.DiGraph()
        self._add_nodes()
        self._add_edges()
        self._baseline_node_state = {
            node_id: dict(self.graph.nodes[node_id]) for node_id in self.graph.nodes
        }
        self._baseline_edge_state = {
            (source, target): dict(attributes)
            for source, target, attributes in self.graph.edges(data=True)
        }
        self.rng = np.random.default_rng(self.seed)
        self.time = 0.0
        self.step_count = 0
        self.reset(seed=self.seed)
        self.save_processed_state()

    @staticmethod
    def _bounded(value: float, name: str) -> float:
        number = _as_float(value, float("nan"))
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"{name} must be a finite value between 0 and 1.")
        return number

    @staticmethod
    def _positive(value: float, name: str) -> float:
        number = _as_float(value, float("nan"))
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"{name} must be a positive finite number.")
        return number

    def _write_sample_nodes(self, path: Path) -> None:
        """Create a small, geographically plausible demo graph, never overwriting data."""
        records = [
            ("khulna_depot", "depot", 22.82, 89.55, 180000, 0.0002, 0.20, 0.20, 0.25, 1),
            ("mongla_clinic", "clinic", 22.49, 89.60, 42000, 0.0010, 0.38, 0.45, 0.40, 1),
            ("satkhira_clinic", "clinic", 22.72, 89.08, 38000, 0.0010, 0.35, 0.40, 0.36, 1),
            ("shyamnagar_village", "village", 22.33, 89.10, 12500, 0.0080, 0.72, 0.86, 0.82, 0),
            ("koyra_village", "village", 22.22, 89.30, 9800, 0.0060, 0.68, 0.78, 0.76, 0),
            ("dacope_village", "village", 22.57, 89.51, 8400, 0.0040, 0.62, 0.70, 0.68, 0),
        ]
        columns = [
            "node_id", "node_type", "latitude", "longitude", "population",
            "initial_infected", "inundation", "salinity", "water_stress", "cold_chain",
        ]
        pd.DataFrame(records, columns=columns).to_csv(path, index=False)

    def _write_sample_edges(self, path: Path) -> None:
        records = [
            ("khulna_depot", "mongla_clinic", "road", 1.4, 800, 0.20, 0),
            ("khulna_depot", "satkhira_clinic", "road", 1.8, 650, 0.25, 0),
            ("mongla_clinic", "dacope_village", "road", 1.2, 220, 0.60, 0),
            ("mongla_clinic", "koyra_village", "river", 2.0, 180, 0.55, 0),
            ("satkhira_clinic", "shyamnagar_village", "road", 2.1, 200, 0.70, 0),
            ("dacope_village", "koyra_village", "river", 1.7, 120, 0.68, 0),
        ]
        columns = [
            "source", "target", "edge_type", "travel_time", "capacity",
            "inundation", "one_way",
        ]
        pd.DataFrame(records, columns=columns).to_csv(path, index=False)

    @staticmethod
    def _normalize_nodes(frame: pd.DataFrame) -> pd.DataFrame:
        aliases = {"id": "node_id", "type": "node_type", "name": "node_id"}
        frame = frame.rename(columns={key: val for key, val in aliases.items() if key in frame.columns})
        if "node_id" not in frame:
            raise ValueError("Node data must contain a 'node_id', 'id', or 'name' column.")
        frame = frame.copy()
        frame["node_id"] = frame["node_id"].astype(str)
        if frame["node_id"].duplicated().any():
            raise ValueError("Node identifiers must be unique.")
        defaults: dict[str, Any] = {
            "node_type": "village", "population": 1000, "initial_infected": 1,
            "initial_exposed": 0, "inundation": 0.0, "salinity": 0.0,
            "water_stress": 0.0, "cold_chain": 0, "latitude": np.nan,
            "longitude": np.nan,
        }
        if "inundation" not in frame:
            if "flood_depth_m" in frame:
                frame["inundation"] = pd.to_numeric(frame["flood_depth_m"], errors="coerce").clip(0, 2) / 2
            elif "flooded" in frame:
                frame["inundation"] = frame["flooded"].map(_as_bool).astype(float)
        for column, default in defaults.items():
            if column not in frame:
                frame[column] = default
            frame[column] = frame[column].fillna(default)
        frame["node_type"] = frame["node_type"].astype(str).str.strip().str.lower()
        frame.loc[~frame["node_type"].isin(_NODE_TYPES), "node_type"] = "village"
        for column in ("population", "initial_infected", "initial_exposed"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(defaults[column])
        if (frame["population"] <= 0).any():
            raise ValueError("Every node must have a positive population.")
        if ((frame["initial_infected"] < 0) | (frame["initial_exposed"] < 0)).any():
            raise ValueError("Initial exposed and infected counts cannot be negative.")
        for column in ("inundation", "salinity", "water_stress"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).clip(0, 1)
        frame["cold_chain"] = frame["cold_chain"].map(_as_bool)
        frame["latitude"] = pd.to_numeric(frame["latitude"], errors="coerce")
        frame["longitude"] = pd.to_numeric(frame["longitude"], errors="coerce")
        return frame

    @staticmethod
    def _normalize_edges(frame: pd.DataFrame) -> pd.DataFrame:
        aliases = {"from": "source", "from_node": "source", "u": "source",
                   "to": "target", "to_node": "target", "v": "target"}
        frame = frame.rename(columns={key: val for key, val in aliases.items() if key in frame.columns})
        if not {"source", "target"}.issubset(frame.columns):
            raise ValueError("Edge data must contain 'source' and 'target' endpoint columns.")
        frame = frame.copy()
        frame["source"] = frame["source"].astype(str)
        frame["target"] = frame["target"].astype(str)
        defaults: dict[str, Any] = {
            "edge_type": "road", "travel_time": 1.0, "capacity": 100.0,
            "inundation": 0.0, "one_way": False,
        }
        if "inundation" not in frame:
            if "flood_depth_m" in frame:
                frame["inundation"] = pd.to_numeric(frame["flood_depth_m"], errors="coerce").clip(0, 2) / 2
            elif "flooded" in frame:
                frame["inundation"] = frame["flooded"].map(_as_bool).astype(float)
        for column, default in defaults.items():
            if column not in frame:
                frame[column] = default
            frame[column] = frame[column].fillna(default)
        frame["edge_type"] = frame["edge_type"].astype(str).str.strip().str.lower()
        frame.loc[~frame["edge_type"].isin(_EDGE_TYPES), "edge_type"] = "road"
        for column in ("travel_time", "capacity"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(defaults[column])
            if (frame[column] <= 0).any():
                raise ValueError(f"Edge {column} values must be positive.")
        frame["inundation"] = pd.to_numeric(frame["inundation"], errors="coerce").fillna(0).clip(0, 1)
        frame["one_way"] = frame["one_way"].map(_as_bool)
        return frame

    def _add_nodes(self) -> None:
        for record in self._node_frame.to_dict(orient="records"):
            node_id = record["node_id"]
            population = float(record["population"])
            infected = min(float(record["initial_infected"]), population)
            exposed = min(float(record["initial_exposed"]), population - infected)
            self.graph.add_node(
                node_id,
                node_type=record["node_type"],
                latitude=_as_float(record["latitude"], float("nan")),
                longitude=_as_float(record["longitude"], float("nan")),
                population=population,
                base_inundation=float(record["inundation"]),
                inundation=float(record["inundation"]),
                salinity=float(record["salinity"]),
                water_stress=float(record["water_stress"]),
                cold_chain=bool(record["cold_chain"]),
                S=population - infected - exposed,
                E=exposed,
                I=infected,
                R=0.0,
                base_infected=infected,
                base_exposed=exposed,
            )

    def _add_edges(self) -> None:
        known_nodes = set(self.graph.nodes)
        for record in self._edge_frame.to_dict(orient="records"):
            source, target = record["source"], record["target"]
            if source not in known_nodes or target not in known_nodes:
                raise ValueError(f"Edge references unknown node(s): {source!r}, {target!r}.")
            data = {
                "edge_type": record["edge_type"],
                "base_travel_time": float(record["travel_time"]),
                "travel_time": float(record["travel_time"]),
                "base_capacity": float(record["capacity"]),
                "capacity": float(record["capacity"]),
                "base_inundation": float(record["inundation"]),
                "inundation": float(record["inundation"]),
                "effective_mode": record["edge_type"],
                "flooded": False,
            }
            self.graph.add_edge(source, target, **data)
            if not record["one_way"]:
                self.graph.add_edge(target, source, **data.copy())

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Restore initial compartments and flood impacts; return an observation."""
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.time = 0.0
        self.step_count = 0
        for node_id, base in self._baseline_node_state.items():
            node = self.graph.nodes[node_id]
            node.update(base)
            node["S"] = node["population"] - node["base_infected"] - node["base_exposed"]
            node["E"] = node["base_exposed"]
            node["I"] = node["base_infected"]
            node["R"] = 0.0
            node["inundation"] = min(
                1.0, node["base_inundation"] * (0.5 + 0.5 * self.surge_level)
            )
        self._update_edges()
        return self.observe()

    def _update_edges(self) -> None:
        for source, target, edge in self.graph.edges(data=True):
            base = self._baseline_edge_state[(source, target)]
            local_flood = max(
                float(base["base_inundation"]),
                float(self.graph.nodes[source]["inundation"]),
                float(self.graph.nodes[target]["inundation"]),
            )
            flood = min(1.0, local_flood * (0.5 + 0.5 * self.surge_level))
            edge["inundation"] = flood
            edge["flooded"] = flood >= 0.45
            edge["travel_time"] = float(base["base_travel_time"])
            edge["capacity"] = float(base["base_capacity"])
            edge["effective_mode"] = base["edge_type"]
            if edge["flooded"]:
                if base["edge_type"] == "road":
                    edge["effective_mode"] = "boat"
                    edge["travel_time"] *= 2.8 + 1.2 * flood
                    edge["capacity"] *= max(0.15, 1.0 - 0.8 * flood)
                else:
                    edge["travel_time"] *= 1.0 + 1.5 * flood
                    edge["capacity"] *= max(0.20, 1.0 - 0.65 * flood)

    def observe(self) -> dict[str, Any]:
        """Return a MARL-friendly, serializable snapshot of node and edge state."""
        node_state = {
            node_id: {
                key: (float(attributes[key]) if key in {"S", "E", "I", "R", "inundation"} else attributes[key])
                for key in ("node_type", "S", "E", "I", "R", "inundation", "salinity", "water_stress")
            }
            for node_id, attributes in self.graph.nodes(data=True)
        }
        edge_state = {
            f"{source}->{target}": {
                "travel_time": float(data["travel_time"]),
                "capacity": float(data["capacity"]),
                "effective_mode": data["effective_mode"],
                "flooded": bool(data["flooded"]),
            }
            for source, target, data in self.graph.edges(data=True)
        }
        return {"time": self.time, "step": self.step_count, "nodes": node_state, "edges": edge_state}

    def step(
        self,
        dt: float,
        supply_deliveries: Mapping[str, Mapping[str, float]] | None = None,
    ) -> dict[str, Any]:
        """Advance the SEIR model by ``dt`` days and apply delivered supplies.

        ``supply_deliveries`` maps node IDs to quantities, e.g.
        ``{"shyamnagar_village": {"ors": 25, "iv_fluids": 5,
        "water_purification_tablets": 100}}``. ORS/IV fluids increase the
        modeled recovery rate for this step; purification tablets reduce the
        waterborne transmission component. These are adjustable scenario
        assumptions and do not represent clinical efficacy estimates.
        """
        dt = _as_float(dt, float("nan"))
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite duration in days.")
        deliveries = supply_deliveries or {}
        unknown = set(deliveries) - set(self.graph.nodes)
        if unknown:
            raise ValueError(f"Supply deliveries reference unknown nodes: {sorted(unknown)}")
        for node_id, items in deliveries.items():
            if not isinstance(items, Mapping):
                raise TypeError(f"Deliveries for {node_id!r} must be a mapping of supply names to quantities.")
            if any(_as_float(quantity, -1) < 0 for quantity in items.values()):
                raise ValueError("Supply delivery quantities cannot be negative.")

        previous = {
            node_id: {compartment: float(data[compartment]) for compartment in ("S", "E", "I", "R")}
            for node_id, data in self.graph.nodes(data=True)
        }
        next_state: dict[str, dict[str, float]] = {}
        newly_exposed_total = 0.0
        for node_id, data in self.graph.nodes(data=True):
            infected_pressure = 0.0
            weight_total = 0.0
            for neighbor in self.graph.predecessors(node_id):
                edge = self.graph.edges[neighbor, node_id]
                if edge["capacity"] <= 0:
                    continue
                weight = float(edge["capacity"]) / max(float(edge["travel_time"]), 1e-6)
                neighbor_population = max(float(self.graph.nodes[neighbor]["population"]), 1.0)
                infected_pressure += weight * previous[neighbor]["I"] / neighbor_population
                weight_total += weight
            network_prevalence = infected_pressure / weight_total if weight_total else 0.0
            local_prevalence = previous[node_id]["I"] / max(float(data["population"]), 1.0)
            exposure_pressure = 0.65 * local_prevalence + 0.35 * network_prevalence

            flood_stress = max(float(data["inundation"]), float(data["water_stress"]))
            risk_multiplier = 1.0 + 1.5 * flood_stress + 0.75 * float(data["salinity"])
            supplies = {str(key).strip().lower(): _as_float(value, 0.0)
                        for key, value in deliveries.get(node_id, {}).items()}
            population = max(float(data["population"]), 1.0)
            purification = (
                supplies.get("water_purification_tablets", 0.0)
                + supplies.get("water_tablets", 0.0)
                + supplies.get("purification_tablets", 0.0)
            )
            water_protection = min(0.8, purification / population)
            force_of_infection = self.beta * risk_multiplier * exposure_pressure * (1.0 - water_protection)
            new_exposed = previous[node_id]["S"] * (1.0 - math.exp(-force_of_infection * dt))
            newly_exposed_total += new_exposed
            newly_infectious = previous[node_id]["E"] * (
                1.0 - math.exp(-self.incubation_rate * dt)
            )

            treatment = supplies.get("ors", 0.0) + supplies.get("iv_fluids", 0.0)
            treatment_coverage = min(1.0, treatment / max(previous[node_id]["I"], 1.0))
            recovery_multiplier = 1.0 + 2.0 * treatment_coverage
            recovered = previous[node_id]["I"] * (
                1.0 - math.exp(-self.recovery_rate * recovery_multiplier * dt)
            )
            next_state[node_id] = {
                "S": max(0.0, previous[node_id]["S"] - new_exposed),
                "E": max(0.0, previous[node_id]["E"] + new_exposed - newly_infectious),
                "I": max(0.0, previous[node_id]["I"] + newly_infectious - recovered),
                "R": max(0.0, previous[node_id]["R"] + recovered),
            }

        for node_id, compartments in next_state.items():
            self.graph.nodes[node_id].update(compartments)
            node = self.graph.nodes[node_id]
            total = sum(compartments.values())
            expected = float(node["population"])
            if total > 0 and not math.isclose(total, expected, rel_tol=1e-9, abs_tol=1e-7):
                scale = expected / total
                for compartment in compartments:
                    node[compartment] *= scale

        self.time += dt
        self.step_count += 1
        for _, node in self.graph.nodes(data=True):
            minimum_flood = node["base_inundation"] * (0.5 + 0.5 * self.surge_level)
            node["inundation"] = max(
                minimum_flood,
                float(node["inundation"]) * math.exp(-self.flood_recession_rate * dt),
            )
        self._update_edges()
        self.save_processed_state()
        totals = {
            compartment: float(sum(data[compartment] for _, data in self.graph.nodes(data=True)))
            for compartment in ("S", "E", "I", "R")
        }
        return {
            "time": self.time,
            "step": self.step_count,
            "compartments": totals,
            "newly_infected": float(newly_exposed_total),
            "observation": self.observe(),
        }

    def save_processed_state(self, path: str | Path | None = None) -> Path:
        """Write node compartments and network/flood attributes to a CSV."""
        output_path = Path(path) if path else self.processed_dir / "delta_network_state.csv"
        if not output_path.is_absolute():
            output_path = self.project_root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        degree = nx.degree_centrality(self.graph)
        rows = []
        for node_id, data in self.graph.nodes(data=True):
            rows.append({
                "node_id": node_id,
                "node_type": data["node_type"],
                "latitude": data["latitude"],
                "longitude": data["longitude"],
                "population": data["population"],
                "S": data["S"],
                "E": data["E"],
                "I": data["I"],
                "R": data["R"],
                "inundation": data["inundation"],
                "salinity": data["salinity"],
                "water_stress": data["water_stress"],
                "cold_chain": data["cold_chain"],
                "degree_centrality": degree[node_id],
                "simulation_day": self.time,
            })
        pd.DataFrame(rows).to_csv(output_path, index=False)
        return output_path

    def plot_network(self, save_path: str | Path = "results/figures/delta_network.png") -> Path:
        """Plot network type, infection burden, and flood-modified connections."""
        output_path = Path(save_path)
        if not output_path.is_absolute():
            output_path = self.project_root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        positions: dict[str, tuple[float, float]] = {}
        for node_id, data in self.graph.nodes(data=True):
            lat, lon = data["latitude"], data["longitude"]
            if math.isfinite(lat) and math.isfinite(lon):
                positions[node_id] = (lon, lat)
        if len(positions) != self.graph.number_of_nodes():
            positions = nx.spring_layout(self.graph, seed=self.seed)

        node_colors = [self.graph.nodes[n]["I"] / max(self.graph.nodes[n]["population"], 1) for n in self.graph]
        node_sizes = [
            180 + 500 * math.sqrt(self.graph.nodes[n]["population"] / max(
                self.graph.nodes[k]["population"] for k in self.graph
            ))
            for n in self.graph
        ]
        edge_colors = [
            "#d62728" if data["flooded"] else "#2878b5"
            for _, _, data in self.graph.edges(data=True)
        ]
        fig, ax = plt.subplots(figsize=(10, 7))
        nx.draw_networkx_edges(
            self.graph, positions, ax=ax, edge_color=edge_colors, arrows=True,
            arrowsize=13, width=1.8, connectionstyle="arc3,rad=0.04",
        )
        nodes = nx.draw_networkx_nodes(
            self.graph, positions, ax=ax, node_size=node_sizes, node_color=node_colors,
            cmap="YlOrRd", vmin=0, vmax=max(0.01, max(node_colors, default=0.01)),
            edgecolors="black", linewidths=0.6,
        )
        nx.draw_networkx_labels(self.graph, positions, ax=ax, font_size=8)
        fig.colorbar(nodes, ax=ax, label="Active-infection prevalence")
        ax.set_title(f"GBM post-cyclone network | day {self.time:.1f}")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return output_path


# Concise alias for notebooks and simulation integrations.
DeltaNetworkModel = HydroEpidemiologicalNetwork


if __name__ == "__main__":
    model = HydroEpidemiologicalNetwork(seed=7)
    state = model.step(
        dt=1.0,
        supply_deliveries={
            "shyamnagar_village": {
                "ors": 25,
                "iv_fluids": 5,
                "water_purification_tablets": 100,
            }
        },
    )
    figure = model.plot_network()
    print(f"Simulated day {state['time']:.1f}: {state['compartments']}")
    print(f"Network plot saved to {figure}")
