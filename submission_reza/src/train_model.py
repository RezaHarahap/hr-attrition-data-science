"""Train and evaluate reproducible attrition-classification pipelines."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    train_test_split,
)
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "employee_data.csv"
MODEL_DIR = PROJECT_DIR / "model"
OUTPUT_DIR = PROJECT_DIR / "model_outputs"

TARGET = "Attrition"
ID_COLUMN = "EmployeeId"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Identifiers, constant columns, and selected protected/personal attributes are
# excluded to reduce noise and avoid using them directly in risk scoring.
EXCLUDED_FEATURES = [
    ID_COLUMN,
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "Gender",
    "MaritalStatus",
]


def build_preprocessor(data: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = data.select_dtypes(include=np.number).columns.tolist()
    categorical_features = data.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_features, categorical_features


def model_candidates(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    classifiers = {
        "Calibrated Logistic Regression": CalibratedClassifierCV(
            estimator=LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            method="sigmoid",
            cv=5,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }
    return {
        name: Pipeline(steps=[("preprocessor", preprocessor), ("model", classifier)])
        for name, classifier in classifiers.items()
    }


def select_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, pd.DataFrame]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    rows = []
    for threshold, current_precision, current_recall in zip(
        thresholds, precision[:-1], recall[:-1]
    ):
        denominator = (4 * current_precision) + current_recall
        f2 = (
            5 * current_precision * current_recall / denominator
            if denominator > 0
            else 0.0
        )
        rows.append(
            {
                "threshold": threshold,
                "precision": current_precision,
                "recall": current_recall,
                "f2_score": f2,
            }
        )
    threshold_table = pd.DataFrame(rows)
    # Avoid an operationally unhelpful threshold by requiring at least 40%
    # precision, then maximize F2 to prioritize recall for HR screening.
    eligible = threshold_table[threshold_table["precision"] >= 0.40]
    selected_row = eligible.loc[eligible["f2_score"].idxmax()]
    return float(selected_row["threshold"]), threshold_table


def metric_row(y_true: pd.Series, predicted: np.ndarray, probabilities: np.ndarray) -> dict:
    return {
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_score": float(f1_score(y_true, predicted, zero_division=0)),
        "f2_score": float(fbeta_score(y_true, predicted, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_csv(DATA_PATH)
    labeled = df.dropna(subset=[TARGET]).copy()
    unlabeled = df[df[TARGET].isna()].copy()
    labeled[TARGET] = labeled[TARGET].astype(int)

    feature_columns = [
        column
        for column in df.columns
        if column not in [TARGET, *EXCLUDED_FEATURES]
    ]
    X = labeled[feature_columns].copy()
    y = labeled[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor, numeric_features, categorical_features = build_preprocessor(X_train)
    candidates = model_candidates(preprocessor)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
    }

    comparison_rows = []
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        comparison_rows.append(
            {
                "model": name,
                **{
                    f"cv_{metric}_mean": float(scores[f"test_{metric}"].mean())
                    for metric in scoring
                },
                **{
                    f"cv_{metric}_std": float(scores[f"test_{metric}"].std())
                    for metric in scoring
                },
            }
        )

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["cv_pr_auc_mean", "cv_roc_auc_mean"], ascending=False
    )
    comparison.to_csv(OUTPUT_DIR / "model_cv_comparison.csv", index=False)

    best_name = str(comparison.iloc[0]["model"])
    best_pipeline = candidates[best_name]

    oof_probabilities = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    selected_threshold, threshold_table = select_threshold(y_train, oof_probabilities)
    threshold_table.to_csv(OUTPUT_DIR / "threshold_analysis.csv", index=False)

    best_pipeline.fit(X_train, y_train)
    test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    test_default = (test_probabilities >= 0.50).astype(int)
    test_adjusted = (test_probabilities >= selected_threshold).astype(int)

    default_metrics = metric_row(y_test, test_default, test_probabilities)
    adjusted_metrics = metric_row(y_test, test_adjusted, test_probabilities)
    evaluation = {
        "selected_model": best_name,
        "selection_metric": "mean 5-fold cross-validation PR-AUC on training data",
        "threshold_strategy": "maximize out-of-fold F2 with precision >= 0.40",
        "selected_threshold": selected_threshold,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_attrition_rate": float(y_train.mean()),
        "test_attrition_rate": float(y_test.mean()),
        "default_threshold_metrics": default_metrics,
        "adjusted_threshold_metrics": adjusted_metrics,
        "excluded_features": EXCLUDED_FEATURES,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    (OUTPUT_DIR / "evaluation_summary.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )

    test_results = pd.DataFrame(
        {
            ID_COLUMN: labeled.loc[X_test.index, ID_COLUMN],
            "actual_attrition": y_test,
            "risk_probability": test_probabilities,
            "prediction_default": test_default,
            "prediction_adjusted": test_adjusted,
        }
    ).sort_values("risk_probability", ascending=False)
    test_results.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    importance_result = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    permutation_table = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance_mean": importance_result.importances_mean,
            "importance_std": importance_result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    permutation_table.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)

    matrix = confusion_matrix(y_test, test_adjusted)
    plt.figure(figsize=(6, 5))
    axis = sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Bertahan", "Keluar"],
        yticklabels=["Bertahan", "Keluar"],
    )
    axis.set(
        title=f"Confusion matrix — {best_name}",
        xlabel="Prediksi",
        ylabel="Aktual",
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close()

    observed_rate, predicted_rate = calibration_curve(
        y_test, test_probabilities, n_bins=6, strategy="quantile"
    )
    plt.figure(figsize=(6, 5))
    plt.plot(predicted_rate, observed_rate, marker="o", label=best_name)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Kalibrasi ideal")
    plt.xlabel("Rata-rata probabilitas prediksi")
    plt.ylabel("Proporsi attrition aktual")
    plt.title("Kurva kalibrasi pada test set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "calibration_curve.png", dpi=160, bbox_inches="tight")
    plt.close()

    # Refit on all labeled data only after the untouched test evaluation is complete.
    final_preprocessor, _, _ = build_preprocessor(X)
    final_pipeline = model_candidates(final_preprocessor)[best_name]
    final_pipeline.fit(X, y)
    joblib.dump(final_pipeline, MODEL_DIR / "attrition_pipeline.joblib")

    feature_names = final_pipeline.named_steps["preprocessor"].get_feature_names_out()
    final_estimator = final_pipeline.named_steps["model"]
    if isinstance(final_estimator, CalibratedClassifierCV):
        coefficients = np.mean(
            [
                calibrated.estimator.coef_[0]
                for calibrated in final_estimator.calibrated_classifiers_
            ],
            axis=0,
        )
        coefficient_table = pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": coefficients,
                "absolute_coefficient": np.abs(coefficients),
            }
        ).sort_values("absolute_coefficient", ascending=False)
        coefficient_table.to_csv(OUTPUT_DIR / "model_coefficients.csv", index=False)
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(
            {
                "model_name": best_name,
                "threshold": selected_threshold,
                "feature_columns": feature_columns,
                "excluded_features": EXCLUDED_FEATURES,
                "random_state": RANDOM_STATE,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    unlabeled_probabilities = final_pipeline.predict_proba(
        unlabeled[feature_columns]
    )[:, 1]
    risk_predictions = unlabeled.copy()
    risk_predictions["RiskProbability"] = unlabeled_probabilities
    risk_predictions["PredictedAttrition"] = (
        unlabeled_probabilities >= selected_threshold
    ).astype(int)
    risk_predictions["RiskCategory"] = pd.cut(
        risk_predictions["RiskProbability"],
        bins=[-np.inf, selected_threshold / 2, selected_threshold, np.inf],
        labels=["Rendah", "Sedang", "Tinggi"],
    )
    risk_predictions.sort_values("RiskProbability", ascending=False).to_csv(
        OUTPUT_DIR / "unlabeled_risk_predictions.csv", index=False
    )

    dashboard_data = df.copy()
    dashboard_data["AttritionStatus"] = dashboard_data[TARGET].map(
        {0.0: "Bertahan", 1.0: "Keluar"}
    ).fillna("Belum diketahui")
    risk_columns = risk_predictions[
        [ID_COLUMN, "RiskProbability", "PredictedAttrition", "RiskCategory"]
    ]
    dashboard_data = dashboard_data.merge(risk_columns, on=ID_COLUMN, how="left")
    dashboard_data.to_csv(PROJECT_DIR / "data" / "employee_dashboard.csv", index=False)

    print("\nCross-validation comparison:")
    print(comparison.to_string(index=False))
    print("\nEvaluation summary:")
    print(json.dumps(evaluation, indent=2))
    print("\nAdjusted-threshold classification report:")
    print(classification_report(y_test, test_adjusted, digits=3))
    print(
        "Predicted high-risk unlabeled employees:",
        int(risk_predictions["PredictedAttrition"].sum()),
        "of",
        len(risk_predictions),
    )


if __name__ == "__main__":
    main()
