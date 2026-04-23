from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"

ID_COLS = ["code_module", "code_presentation", "id_student"]
TARGET_COLS = ["final_result", "final_result_encoded", "at_risk", "engagement_risk", "dropout_risk"]
CATEGORICAL_COLS = ["gender", "region", "highest_education", "imd_band", "age_band", "disability"]

PRESET_NUMERIC_FIELDS = [
    "session_count",
    "total_clicks",
    "unique_resources",
    "activity_span",
    "activity_immediacy",
    "num_assessments",
    "avg_score",
    "weighted_avg_score",
    "score_improvement",
]


def get_feature_columns(df):
    return [col for col in df.columns if col not in ID_COLS + TARGET_COLS]


def build_encoder_maps(raw_df):
    cleaned = raw_df.copy()
    cleaned["imd_band"] = cleaned["imd_band"].fillna(cleaned["imd_band"].mode().iloc[0])

    encoder_maps = {}
    for col in CATEGORICAL_COLS:
        encoder = LabelEncoder()
        encoder.fit(cleaned[col])
        classes = list(encoder.classes_)
        encoder_maps[col] = {
            "classes": classes,
            "mapping": {label: idx for idx, label in enumerate(classes)},
        }

    return encoder_maps


def clamp(value, lower, upper):
    return max(lower, min(value, upper))


def encode_category(encoder_maps, column, value):
    return encoder_maps[column]["mapping"].get(value, 0)


def get_demo_reference(df):
    return {
        "successful": df[df["at_risk"] == 0],
        "high_risk": df[df["at_risk"] == 1],
    }


def _int_median(series):
    return int(round(series.median()))


def build_preset_inputs(demo_reference, preset_name):
    if preset_name == "High-Risk Student":
        risk_reference = demo_reference["high_risk"]
        return {
            "gender": "M",
            "age_band": "0-35",
            "education": "Lower Than A Level",
            "region": "North Region",
            "imd_band": "70-80%",
            "disability": "N",
            "num_prev_attempts": 1,
            "studied_credits": 60,
            "module": "BBB",
            "session_count": _int_median(risk_reference["session_count"]),
            "total_clicks": _int_median(risk_reference["total_clicks"]),
            "unique_resources": _int_median(risk_reference["unique_resources"]),
            "activity_span": _int_median(risk_reference["activity_span"]),
            "activity_immediacy": _int_median(risk_reference["activity_immediacy"]),
            "num_assessments": _int_median(risk_reference["num_assessments"]),
            "avg_score": _int_median(risk_reference["avg_score"]),
            "weighted_avg_score": _int_median(risk_reference["weighted_avg_score"] / 100),
            "score_improvement": _int_median(risk_reference["score_improvement"]),
        }

    if preset_name == "Successful Student":
        success_reference = demo_reference["successful"]
        return {
            "gender": "F",
            "age_band": "0-35",
            "education": "HE Qualification",
            "region": "London Region",
            "imd_band": "0-10%",
            "disability": "N",
            "num_prev_attempts": 0,
            "studied_credits": 60,
            "module": "AAA",
            "session_count": _int_median(success_reference["session_count"]),
            "total_clicks": _int_median(success_reference["total_clicks"]),
            "unique_resources": _int_median(success_reference["unique_resources"]),
            "activity_span": _int_median(success_reference["activity_span"]),
            "activity_immediacy": _int_median(success_reference["activity_immediacy"]),
            "num_assessments": _int_median(success_reference["num_assessments"]),
            "avg_score": _int_median(success_reference["avg_score"]),
            "weighted_avg_score": _int_median(success_reference["weighted_avg_score"] / 100),
            "score_improvement": _int_median(success_reference["score_improvement"]),
        }

    return {
        "gender": "M",
        "age_band": "0-35",
        "education": "A Level or Equivalent",
        "region": "London Region",
        "imd_band": "20-30%",
        "disability": "N",
        "num_prev_attempts": 0,
        "studied_credits": 60,
        "module": "AAA",
        "session_count": 50,
        "total_clicks": 500,
        "unique_resources": 50,
        "activity_span": 100,
        "activity_immediacy": 10,
        "num_assessments": 4,
        "avg_score": 75,
        "weighted_avg_score": 75,
        "score_improvement": 10,
    }


def build_prototype_features(inputs, encoder_maps):
    session_count = inputs["session_count"]
    total_clicks = inputs["total_clicks"]
    unique_resources = inputs["unique_resources"]
    num_assessments = inputs["num_assessments"]
    avg_score = inputs["avg_score"]
    weighted_score_pct = inputs["weighted_avg_score"]
    score_improvement = inputs["score_improvement"]
    activity_span = inputs["activity_span"]
    activity_immediacy = inputs["activity_immediacy"]

    avg_daily_clicks = total_clicks / session_count if session_count > 0 else 0.0
    activity_rate = avg_daily_clicks
    resource_diversity_ratio = unique_resources / session_count if session_count > 0 else 0.0
    max_daily_clicks = 0 if total_clicks == 0 else min(
        total_clicks,
        int(round(max(avg_daily_clicks, np.sqrt(total_clicks) * 1.8))),
    )

    max_score_derived = min(100.0, avg_score + max(3.0, score_improvement * 0.35))
    min_score_derived = max(0.0, avg_score - max(3.0, score_improvement * 0.65))
    std_score = 0.0 if num_assessments <= 1 else min(25.0, max(1.0, score_improvement / 2.5))
    score_consistency = clamp(1.0 - (std_score / 100.0), 0.0, 1.0)

    if num_assessments > 0:
        first_submission_day = int(round(clamp(activity_immediacy + 25, -10, 60)))
        last_submission_day = int(
            round(
                clamp(
                    activity_immediacy + activity_span + (num_assessments * 3),
                    first_submission_day + 14,
                    260,
                )
            )
        )
        avg_submission_day = round((first_submission_day + last_submission_day) / 2, 2)
    else:
        first_submission_day = 0
        last_submission_day = 0
        avg_submission_day = 0.0

    weighted_score_scaled = weighted_score_pct * 100

    return {
        "num_of_prev_attempts": inputs["num_prev_attempts"],
        "studied_credits": inputs["studied_credits"],
        "gender_encoded": encode_category(encoder_maps, "gender", inputs["gender"]),
        "region_encoded": encode_category(encoder_maps, "region", inputs["region"]),
        "highest_education_encoded": encode_category(encoder_maps, "highest_education", inputs["education"]),
        "imd_band_encoded": encode_category(encoder_maps, "imd_band", inputs["imd_band"]),
        "age_band_encoded": encode_category(encoder_maps, "age_band", inputs["age_band"]),
        "disability_encoded": encode_category(encoder_maps, "disability", inputs["disability"]),
        "session_count": session_count,
        "total_clicks": total_clicks,
        "avg_daily_clicks": avg_daily_clicks,
        "max_daily_clicks": max_daily_clicks,
        "unique_resources": unique_resources,
        "activity_span": activity_span,
        "activity_immediacy": activity_immediacy,
        "activity_rate": activity_rate,
        "resource_diversity_ratio": resource_diversity_ratio,
        "num_assessments": num_assessments,
        "avg_score": avg_score,
        "max_score": max_score_derived,
        "min_score": min_score_derived,
        "std_score": std_score,
        "first_submission": first_submission_day,
        "last_submission": last_submission_day,
        "avg_submission_day": avg_submission_day,
        "score_improvement": score_improvement,
        "score_consistency": score_consistency,
        "weighted_avg_score": weighted_score_scaled,
    }


def make_feature_frame(feature_dict, feature_cols):
    return pd.DataFrame([feature_dict], columns=feature_cols)
