import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark_runner import (
    centralized_actions,
    run_benchmark,
    scm_ltmle_schedule_actions,
)
from iam_engine import IAMEngine
from scenarios import IAMScenario, scenario_suite


ROOT = Path(__file__).resolve().parents[1]


class IAMTests(unittest.TestCase):
    def test_seeded_hourly_state_is_reproducible(self):
        scenario = IAMScenario(name="test", horizon_hours=3, seed=17)
        first = IAMEngine(scenario)
        second = IAMEngine(scenario)
        for _ in range(3):
            first.step(centralized_actions(first))
            second.step(centralized_actions(second))
        np.testing.assert_array_equal(first.demand, second.demand)
        np.testing.assert_array_equal(first.flood_depth_m, second.flood_depth_m)
        np.testing.assert_array_equal(first.worker_strain, second.worker_strain)
        self.assertEqual(first.trajectory, second.trajectory)

    def test_marl_observations_match_existing_actor_contract(self):
        engine = IAMEngine(IAMScenario(horizon_hours=1, seed=4))
        observations = engine.observations()
        self.assertEqual(len(observations), 6)
        self.assertTrue(all(value.shape == (39,) for value in observations.values()))
        self.assertTrue(all(np.all(np.isfinite(value)) for value in observations.values()))

    def test_scm_schedule_reduces_work_fraction_under_heat(self):
        engine = IAMEngine(IAMScenario(horizon_hours=1, heatwave_c=6.0, seed=2))
        actions = scm_ltmle_schedule_actions(engine)
        self.assertTrue(np.all(actions["work_rest_ratio"] <= 0.5))
        self.assertTrue(np.all(actions["staffing_density"] > 1.0))

    def test_compound_scenario_has_more_flood_disruption(self):
        baseline, remal, _ = scenario_suite(horizon_hours=4, seed=8)
        mild = IAMEngine(baseline)
        severe = IAMEngine(remal)
        self.assertGreater(severe.flood_depth_m.mean(), mild.flood_depth_m.mean())
        self.assertLess(severe.road_access.mean(), mild.road_access.mean())

    def test_invalid_action_dimensions_are_rejected(self):
        engine = IAMEngine(IAMScenario(horizon_hours=1))
        with self.assertRaisesRegex(ValueError, "shipments"):
            engine.step({"shipments": np.zeros((2, 4, 4))})

    def test_catalog_has_required_columns_and_real_http_links(self):
        with (ROOT / "iam_data_sources.csv").open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            self.assertEqual(
                reader.fieldnames,
                [
                    "Dataset_Name",
                    "Category",
                    "Provider_Organization",
                    "Spatial_Temporal_Coverage",
                    "Direct_URL_Link",
                    "License_or_Access_Type",
                    "How_Used_In_Model",
                ],
            )
            rows = list(reader)
        self.assertGreaterEqual(len(rows), 7)
        self.assertTrue(
            all(
                row["Direct_URL_Link"].startswith(("https://", "http://"))
                and "." in row["Direct_URL_Link"].split("/")[2]
                for row in rows
            )
        )

    def test_benchmark_writes_trajectories_summary_and_ltmle_ready_workers(self):
        scenario = IAMScenario(name="tiny", horizon_hours=2, seed=5)
        with tempfile.TemporaryDirectory() as directory:
            results, summary, workers = run_benchmark(
                scenarios=(scenario,), seed=5, output_dir=Path(directory)
            )
            with results.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            with summary.open(newline="", encoding="utf-8") as file:
                summaries = list(csv.DictReader(file))
            with workers.open(newline="", encoding="utf-8") as file:
                worker_rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(len(worker_rows), 48)
        required = {
            "worker_id",
            "timestamp",
            "air_temperature_c",
            "work_rest_ratio",
            "physiological_heat_strain",
            "acute_injury",
            "synthetic_data",
        }
        self.assertTrue(required.issubset(worker_rows[0]))
        self.assertEqual(worker_rows[0]["synthetic_data"], "True")


if __name__ == "__main__":
    unittest.main()
