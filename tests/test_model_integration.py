import unittest

import joblib
import pandas as pd

from src.dashboard.prediction_utils import (
    DATA_DIR,
    MODELS_DIR,
    RAW_DATA_DIR,
    build_encoder_maps,
    build_preset_inputs,
    build_prototype_features,
    get_demo_reference,
    get_feature_columns,
    make_feature_frame,
)


class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processed_df = pd.read_csv(DATA_DIR / "processed_data.csv")
        cls.raw_df = pd.read_csv(RAW_DATA_DIR / "studentInfo.csv")
        cls.encoder_maps = build_encoder_maps(cls.raw_df)
        cls.feature_cols = get_feature_columns(cls.processed_df)
        cls.demo_reference = get_demo_reference(cls.processed_df)
        cls.rf_model = joblib.load(MODELS_DIR / "at_risk_rf_model.joblib")
        cls.gb_model = joblib.load(MODELS_DIR / "at_risk_gb_model.joblib")

    def _predict_preset(self, preset_name):
        preset_inputs = build_preset_inputs(self.demo_reference, preset_name)
        feature_dict = build_prototype_features(preset_inputs, self.encoder_maps)
        frame = make_feature_frame(feature_dict, self.feature_cols)
        return (
            preset_inputs,
            feature_dict,
            self.rf_model.predict_proba(frame)[0],
            self.gb_model.predict_proba(frame)[0],
        )

    def test_successful_preset_predicts_not_at_risk(self):
        _, _, rf_proba, gb_proba = self._predict_preset("Successful Student")

        self.assertEqual(len(rf_proba), 2)
        self.assertEqual(len(gb_proba), 2)
        self.assertLess(rf_proba[1], 0.5)
        self.assertLess(gb_proba[1], 0.5)

    def test_high_risk_preset_predicts_at_risk(self):
        _, _, rf_proba, gb_proba = self._predict_preset("High-Risk Student")

        self.assertGreater(rf_proba[1], 0.5)
        self.assertGreater(gb_proba[1], 0.5)

    def test_probability_vectors_are_normalized(self):
        _, _, rf_proba, gb_proba = self._predict_preset("Custom")

        self.assertAlmostEqual(float(rf_proba.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(gb_proba.sum()), 1.0, places=6)

    def test_models_classify_known_not_at_risk_rows(self):
        sample = self.processed_df[self.processed_df["at_risk"] == 0].head(20)
        rf_predictions = self.rf_model.predict(sample[self.feature_cols])
        gb_predictions = self.gb_model.predict(sample[self.feature_cols])

        self.assertGreaterEqual(int((rf_predictions == 0).sum()), 18)
        self.assertGreaterEqual(int((gb_predictions == 0).sum()), 18)

    def test_models_classify_known_at_risk_rows(self):
        sample = self.processed_df[self.processed_df["at_risk"] == 1].head(20)
        rf_predictions = self.rf_model.predict(sample[self.feature_cols])
        gb_predictions = self.gb_model.predict(sample[self.feature_cols])

        self.assertGreaterEqual(int((rf_predictions == 1).sum()), 18)
        self.assertGreaterEqual(int((gb_predictions == 1).sum()), 18)


if __name__ == "__main__":
    unittest.main()
