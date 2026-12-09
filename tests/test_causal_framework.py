import unittest

import pandas as pd

from fetch_thermal_health_data import CATALOG_COLUMNS, DATA_SOURCES
from ltmle_estimator import (
    ModifiedTreatmentPolicy,
    SequentialDREstimator,
    make_demo_cohort,
)


class CausalFrameworkTests(unittest.TestCase):
    def test_source_catalog_schema_and_links(self):
        self.assertEqual(
            set(DATA_SOURCES[0]),
            set(CATALOG_COLUMNS),
        )
        self.assertGreaterEqual(len(DATA_SOURCES), 6)
        self.assertTrue(all(source["Direct_URL_Link"].startswith("https://") for source in DATA_SOURCES))
        self.assertTrue(all("example.com" not in source["Direct_URL_Link"] for source in DATA_SOURCES))

    def test_cross_fitted_policy_estimate_is_bounded_and_labeled(self):
        data = make_demo_cohort(seed=19, workers=16, periods=3)
        result = SequentialDREstimator(folds=3, seed=19).estimate(
            data,
            ModifiedTreatmentPolicy(),
            bootstrap=20,
        )
        self.assertEqual(result["n_workers"], 16)
        self.assertEqual(result["n_shifts"], 48)
        self.assertTrue(result["synthetic_data"])
        self.assertGreaterEqual(result["risk"], 0)
        self.assertLessEqual(result["risk"], 1)
        self.assertLessEqual(
            result["risk_difference_ci_lower"],
            result["risk_difference_ci_upper"],
        )

    def test_validation_rejects_nonbinary_outcome(self):
        data = make_demo_cohort(seed=7, workers=12, periods=2)
        data.loc[0, "acute_injury"] = 2
        with self.assertRaisesRegex(ValueError, "binary incident outcome"):
            SequentialDREstimator(folds=2).estimate(data, ModifiedTreatmentPolicy(), bootstrap=0)


if __name__ == "__main__":
    unittest.main()
