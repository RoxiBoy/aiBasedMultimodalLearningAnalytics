import unittest

import joblib
import pandas as pd

from src.dashboard.prediction_utils import DATA_DIR, MODELS_DIR, RAW_DATA_DIR, get_feature_columns


class DataArtifactsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processed_df = pd.read_csv(DATA_DIR / "processed_data.csv")
        cls.raw_df = pd.read_csv(RAW_DATA_DIR / "studentInfo.csv")
        cls.feature_importance = pd.read_csv(MODELS_DIR / "feature_importance.csv")
        cls.feature_cols = get_feature_columns(cls.processed_df)
        cls.rf_model = joblib.load(MODELS_DIR / "at_risk_rf_model.joblib")
        cls.gb_model = joblib.load(MODELS_DIR / "at_risk_gb_model.joblib")
        cls.scaler = joblib.load(MODELS_DIR / "feature_scaler.joblib")

    def test_expected_project_artifacts_exist(self):
        required_paths = [
            DATA_DIR / "processed_data.csv",
            DATA_DIR / "encoder_info.json",
            RAW_DATA_DIR / "studentInfo.csv",
            MODELS_DIR / "at_risk_rf_model.joblib",
            MODELS_DIR / "at_risk_gb_model.joblib",
            MODELS_DIR / "feature_scaler.joblib",
            MODELS_DIR / "feature_importance.csv",
        ]
        for path in required_paths:
            with self.subTest(path=path):
                self.assertTrue(path.exists(), f"Missing required artifact: {path}")

    def test_processed_dataset_matches_expected_schema(self):
        self.assertEqual(self.processed_df.shape, (32593, 36))
        self.assertEqual(set(self.processed_df["at_risk"].unique()), {0, 1})
        self.assertEqual(
            set(self.processed_df["final_result"].unique()),
            {"Distinction", "Fail", "Pass", "Withdrawn"},
        )
        numeric_df = self.processed_df.select_dtypes(include=["number"])
        self.assertFalse(numeric_df.isna().any().any())

    def test_feature_importance_covers_every_feature(self):
        self.assertEqual(len(self.feature_importance), len(self.feature_cols))
        self.assertEqual(set(self.feature_importance["feature"]), set(self.feature_cols))
        self.assertTrue((self.feature_importance["importance"] >= 0).all())
        self.assertEqual(self.feature_importance.iloc[0]["feature"], "activity_span")

    def test_model_and_scaler_feature_counts_align_with_processed_data(self):
        self.assertEqual(self.rf_model.n_features_in_, len(self.feature_cols))
        self.assertEqual(self.gb_model.n_features_in_, len(self.feature_cols))
        self.assertEqual(self.scaler.n_features_in_, len(self.feature_cols))
        self.assertListEqual(list(self.rf_model.feature_names_in_), self.feature_cols)
        self.assertListEqual(list(self.gb_model.feature_names_in_), self.feature_cols)


if __name__ == "__main__":
    unittest.main()
