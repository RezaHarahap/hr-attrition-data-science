"""Command-line prediction script for the Jaya Jaya Maju attrition model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "model" / "attrition_pipeline.joblib"
DEFAULT_METADATA = PROJECT_DIR / "model" / "model_metadata.json"


def predict(input_path: Path, output_path: Path) -> pd.DataFrame:
    model = joblib.load(DEFAULT_MODEL)
    metadata = json.loads(DEFAULT_METADATA.read_text(encoding="utf-8"))
    data = pd.read_csv(input_path)

    required_features = metadata["feature_columns"]
    missing_features = sorted(set(required_features) - set(data.columns))
    if missing_features:
        raise ValueError(
            "Input tidak memiliki fitur wajib: " + ", ".join(missing_features)
        )

    probabilities = model.predict_proba(data[required_features])[:, 1]
    threshold = float(metadata["threshold"])
    result = data.copy()
    result["RiskProbability"] = probabilities
    result["PredictedAttrition"] = (probabilities >= threshold).astype(int)
    result["RiskCategory"] = pd.cut(
        probabilities,
        bins=[-np.inf, threshold / 2, threshold, np.inf],
        labels=["Rendah", "Sedang", "Tinggi"],
    )
    result.to_csv(output_path, index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prediksi risiko attrition dari file CSV."
    )
    parser.add_argument("--input", required=True, type=Path, help="Lokasi CSV input")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("attrition_predictions.csv"),
        help="Lokasi CSV hasil prediksi",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predictions = predict(args.input, args.output)
    print(f"Prediksi selesai: {len(predictions)} baris")
    print(f"Threshold: {json.loads(DEFAULT_METADATA.read_text())['threshold']:.4f}")
    print("Distribusi risiko:")
    print(predictions["RiskCategory"].value_counts().to_string())
    print(f"Hasil disimpan di: {args.output.resolve()}")
