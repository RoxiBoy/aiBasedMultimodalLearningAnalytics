import unittest

import pandas as pd

from src.dashboard.prediction_utils import (
    DATA_DIR,
    RAW_DATA_DIR,
    build_encoder_maps,
    build_preset_inputs,
    build_prototype_features,
    get_demo_reference,
    get_feature_columns,
)


class PredictionUtilsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processed_df = pd.read_csv(DATA_DIR / "processed_data.csv")
        cls.raw_df = pd.read_csv(RAW_DATA_DIR / "studentInfo.csv")
        cls.encoder_maps = build_encoder_maps(cls.raw_df)
        cls.feature_cols = get_feature_columns(cls.processed_df)
        cls.demo_reference = get_demo_reference(cls.processed_df)

    def test_feature_columns_match_training_schema(self):
        self.assertEqual(len(self.feature_cols), 28)
        self.assertEqual(self.feature_cols[0], "num_of_prev_attempts")
        self.assertEqual(self.feature_cols[-1], "weighted_avg_score")
        self.assertIn("activity_span", self.feature_cols)
        self.assertIn("avg_submission_day", self.feature_cols)

    def test_encoder_maps_follow_label_encoder_class_order(self):
        self.assertEqual(self.encoder_maps["gender"]["classes"], ["F", "M"])
        self.assertEqual(self.encoder_maps["region"]["mapping"]["London Region"], 3)
        self.assertEqual(self.encoder_maps["highest_education"]["mapping"]["HE Qualification"], 1)
        self.assertEqual(self.encoder_maps["imd_band"]["mapping"]["0-10%"], 0)
        self.assertEqual(self.encoder_maps["age_band"]["mapping"]["0-35"], 0)
        self.assertEqual(self.encoder_maps["disability"]["mapping"]["N"], 0)
        self.assertEqual(self.encoder_maps["disability"]["mapping"]["Y"], 1)

    def test_successful_preset_is_built_from_successful_reference_medians(self):
        preset = build_preset_inputs(self.demo_reference, "Successful Student")
        success_reference = self.demo_reference["successful"]

        self.assertEqual(preset["gender"], "F")
        self.assertEqual(preset["education"], "HE Qualification")
        self.assertEqual(preset["region"], "London Region")
        self.assertEqual(preset["session_count"], int(round(success_reference["session_count"].median())))
        self.assertEqual(preset["num_assessments"], int(round(success_reference["num_assessments"].median())))
        self.assertEqual(
            preset["weighted_avg_score"],
            int(round(success_reference["weighted_avg_score"].median() / 100)),
        )

    def test_high_risk_preset_is_built_from_high_risk_reference_medians(self):
        preset = build_preset_inputs(self.demo_reference, "High-Risk Student")
        risk_reference = self.demo_reference["high_risk"]

        self.assertEqual(preset["gender"], "M")
        self.assertEqual(preset["education"], "Lower Than A Level")
        self.assertEqual(preset["session_count"], int(round(risk_reference["session_count"].median())))
        self.assertEqual(preset["avg_score"], int(round(risk_reference["avg_score"].median())))
        self.assertEqual(
            preset["weighted_avg_score"],
            int(round(risk_reference["weighted_avg_score"].median() / 100)),
        )

    def test_build_prototype_features_returns_complete_feature_mapping(self):
        inputs = {
            "num_prev_attempts": 0,
            "studied_credits": 60,
            "gender": "F",
            "region": "London Region",
            "education": "HE Qualification",
            "imd_band": "0-10%",
            "age_band": "0-35",
            "disability": "N",
            "session_count": 82,
            "total_clicks": 1425,
            "unique_resources": 75,
            "activity_span": 253,
            "activity_immediacy": -10,
            "num_assessments": 10,
            "avg_score": 80,
            "weighted_avg_score": 82,
            "score_improvement": 34,
        }

        feature_dict = build_prototype_features(inputs, self.encoder_maps)

        self.assertEqual(set(feature_dict), set(self.feature_cols))
        self.assertEqual(feature_dict["gender_encoded"], 0)
        self.assertEqual(feature_dict["region_encoded"], 3)
        self.assertEqual(feature_dict["highest_education_encoded"], 1)
        self.assertEqual(feature_dict["weighted_avg_score"], 8200)
        self.assertEqual(feature_dict["first_submission"], 15)
        self.assertEqual(feature_dict["last_submission"], 260)
        self.assertAlmostEqual(feature_dict["avg_submission_day"], 137.5)
        self.assertGreater(feature_dict["max_daily_clicks"], feature_dict["avg_daily_clicks"])
        self.assertLessEqual(feature_dict["score_consistency"], 1.0)

    def test_build_prototype_features_handles_zero_engagement_cleanly(self):
        inputs = {
            "num_prev_attempts": 0,
            "studied_credits": 60,
            "gender": "M",
            "region": "North Region",
            "education": "Lower Than A Level",
            "imd_band": "70-80%",
            "age_band": "0-35",
            "disability": "N",
            "session_count": 0,
            "total_clicks": 0,
            "unique_resources": 0,
            "activity_span": 0,
            "activity_immediacy": 50,
            "num_assessments": 0,
            "avg_score": 0,
            "weighted_avg_score": 0,
            "score_improvement": 0,
        }

        feature_dict = build_prototype_features(inputs, self.encoder_maps)

        self.assertEqual(feature_dict["avg_daily_clicks"], 0.0)
        self.assertEqual(feature_dict["activity_rate"], 0.0)
        self.assertEqual(feature_dict["resource_diversity_ratio"], 0.0)
        self.assertEqual(feature_dict["max_daily_clicks"], 0)
        self.assertEqual(feature_dict["first_submission"], 0)
        self.assertEqual(feature_dict["last_submission"], 0)
        self.assertEqual(feature_dict["avg_submission_day"], 0.0)


if __name__ == "__main__":
    unittest.main()
