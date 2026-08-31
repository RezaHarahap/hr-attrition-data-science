"""Exploratory analysis for the Jaya Jaya Maju HR attrition project."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "employee_data.csv"
OUTPUT_DIR = PROJECT_DIR / "eda_outputs"

TARGET = "Attrition"
ID_COLUMN = "EmployeeId"


def attrition_summary(data: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Return group size, attrition count, and attrition rate for one feature."""
    result = (
        data.groupby(feature, observed=False)[TARGET]
        .agg(employee_count="size", attrition_count="sum", attrition_rate="mean")
        .reset_index()
    )
    result["attrition_count"] = result["attrition_count"].astype(int)
    result["attrition_rate_pct"] = (100 * result.pop("attrition_rate")).round(2)
    return result.sort_values("attrition_rate_pct", ascending=False)


def cramers_v(data: pd.DataFrame, feature: str) -> tuple[float, float]:
    """Calculate bias-corrected Cramer's V and the chi-square p-value."""
    table = pd.crosstab(data[feature], data[TARGET])
    chi2, p_value, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    phi2 = chi2 / n
    rows, cols = table.shape
    corrected_phi2 = max(0.0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1))
    corrected_rows = rows - ((rows - 1) ** 2) / (n - 1)
    corrected_cols = cols - ((cols - 1) ** 2) / (n - 1)
    denominator = min(corrected_cols - 1, corrected_rows - 1)
    value = np.sqrt(corrected_phi2 / denominator) if denominator > 0 else 0.0
    return float(value), float(p_value)


def standardized_mean_difference(data: pd.DataFrame, feature: str) -> float:
    """Absolute standardized mean difference between attrition classes."""
    stayed = data.loc[data[TARGET] == 0, feature].dropna()
    left = data.loc[data[TARGET] == 1, feature].dropna()
    pooled_sd = np.sqrt((stayed.var(ddof=1) + left.var(ddof=1)) / 2)
    if pooled_sd == 0 or np.isnan(pooled_sd):
        return 0.0
    return float(abs(left.mean() - stayed.mean()) / pooled_sd)


def save_bar_chart(
    table: pd.DataFrame,
    category: str,
    title: str,
    filename: str,
    horizontal: bool = False,
) -> None:
    ordered = table.sort_values("attrition_rate_pct", ascending=horizontal)
    plt.figure(figsize=(10, 6))
    if horizontal:
        axis = sns.barplot(data=ordered, y=category, x="attrition_rate_pct", color="#E76F51")
        axis.set(xlabel="Attrition rate (%)", ylabel="")
        for container in axis.containers:
            axis.bar_label(container, fmt="%.1f%%", padding=3)
    else:
        axis = sns.barplot(data=ordered, x=category, y="attrition_rate_pct", color="#E76F51")
        axis.set(xlabel="", ylabel="Attrition rate (%)")
        for container in axis.containers:
            axis.bar_label(container, fmt="%.1f%%", padding=3)
    axis.set_title(title, pad=14, weight="bold")
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_csv(DATA_PATH)
    labeled = df.dropna(subset=[TARGET]).copy()
    unlabeled = df[df[TARGET].isna()].copy()
    labeled[TARGET] = labeled[TARGET].astype(int)

    categorical_features = [
        "BusinessTravel",
        "Department",
        "EducationField",
        "Gender",
        "JobRole",
        "MaritalStatus",
        "OverTime",
    ]
    numeric_features = [
        "Age",
        "DailyRate",
        "DistanceFromHome",
        "EnvironmentSatisfaction",
        "JobInvolvement",
        "JobLevel",
        "JobSatisfaction",
        "MonthlyIncome",
        "NumCompaniesWorked",
        "StockOptionLevel",
        "TotalWorkingYears",
        "TrainingTimesLastYear",
        "WorkLifeBalance",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsSinceLastPromotion",
        "YearsWithCurrManager",
    ]

    profile = {
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "unique_employee_ids": int(df[ID_COLUMN].nunique()),
        "duplicate_rows": int(df.duplicated().sum()),
        "labeled_rows": int(len(labeled)),
        "unlabeled_rows": int(len(unlabeled)),
        "attrition_count": int(labeled[TARGET].sum()),
        "retained_count": int((labeled[TARGET] == 0).sum()),
        "attrition_rate_pct": round(100 * labeled[TARGET].mean(), 2),
        "missing_by_column": {
            column: int(count)
            for column, count in df.isna().sum().items()
            if count > 0
        },
    }
    (OUTPUT_DIR / "dataset_profile.json").write_text(
        json.dumps(profile, indent=2), encoding="utf-8"
    )

    category_effects = []
    for feature in categorical_features:
        value, p_value = cramers_v(labeled, feature)
        category_effects.append(
            {"feature": feature, "cramers_v": value, "p_value": p_value}
        )
        attrition_summary(labeled, feature).to_csv(
            OUTPUT_DIR / f"attrition_by_{feature.lower()}.csv", index=False
        )
    categorical_effects_df = pd.DataFrame(category_effects).sort_values(
        "cramers_v", ascending=False
    )
    categorical_effects_df.to_csv(
        OUTPUT_DIR / "categorical_effect_sizes.csv", index=False
    )

    numeric_effects = pd.DataFrame(
        {
            "feature": numeric_features,
            "absolute_smd": [
                standardized_mean_difference(labeled, feature)
                for feature in numeric_features
            ],
        }
    ).sort_values("absolute_smd", ascending=False)
    numeric_effects.to_csv(OUTPUT_DIR / "numeric_effect_sizes.csv", index=False)

    age_bins = [17, 25, 35, 45, 55, np.inf]
    age_labels = ["18–25", "26–35", "36–45", "46–55", "56+"]
    labeled["AgeGroup"] = pd.cut(labeled["Age"], bins=age_bins, labels=age_labels)

    tenure_bins = [-1, 1, 3, 5, 10, np.inf]
    tenure_labels = ["0–1", "2–3", "4–5", "6–10", "11+"]
    labeled["TenureGroup"] = pd.cut(
        labeled["YearsAtCompany"], bins=tenure_bins, labels=tenure_labels
    )

    income_labels = ["Q1 (terendah)", "Q2", "Q3", "Q4 (tertinggi)"]
    labeled["IncomeQuartile"] = pd.qcut(
        labeled["MonthlyIncome"], q=4, labels=income_labels
    )

    derived_groups = ["AgeGroup", "TenureGroup", "IncomeQuartile"]
    for feature in derived_groups:
        attrition_summary(labeled, feature).to_csv(
            OUTPUT_DIR / f"attrition_by_{feature.lower()}.csv", index=False
        )

    save_bar_chart(
        attrition_summary(labeled, "OverTime"),
        "OverTime",
        "Attrition rate berdasarkan status lembur",
        "01_attrition_by_overtime.png",
    )
    save_bar_chart(
        attrition_summary(labeled, "JobRole"),
        "JobRole",
        "Attrition rate berdasarkan jabatan",
        "02_attrition_by_job_role.png",
        horizontal=True,
    )
    save_bar_chart(
        attrition_summary(labeled, "AgeGroup"),
        "AgeGroup",
        "Attrition rate berdasarkan kelompok usia",
        "03_attrition_by_age_group.png",
    )
    save_bar_chart(
        attrition_summary(labeled, "TenureGroup"),
        "TenureGroup",
        "Attrition rate berdasarkan masa kerja",
        "04_attrition_by_tenure.png",
    )
    save_bar_chart(
        attrition_summary(labeled, "IncomeQuartile"),
        "IncomeQuartile",
        "Attrition rate berdasarkan kuartil pendapatan",
        "05_attrition_by_income.png",
    )

    satisfaction = (
        labeled.groupby("JobSatisfaction")[TARGET]
        .agg(employee_count="size", attrition_rate_pct=lambda values: 100 * values.mean())
        .reset_index()
    )
    plt.figure(figsize=(9, 5))
    axis = sns.lineplot(
        data=satisfaction,
        x="JobSatisfaction",
        y="attrition_rate_pct",
        marker="o",
        color="#2A9D8F",
    )
    axis.set(
        title="Attrition rate berdasarkan tingkat kepuasan kerja",
        xlabel="Job satisfaction (1=rendah, 4=tinggi)",
        ylabel="Attrition rate (%)",
        xticks=[1, 2, 3, 4],
    )
    sns.despine()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "06_attrition_by_job_satisfaction.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close()

    dashboard_data = df.copy()
    dashboard_data["AttritionStatus"] = dashboard_data[TARGET].map(
        {0.0: "Bertahan", 1.0: "Keluar"}
    ).fillna("Belum diketahui")
    dashboard_data["AgeGroup"] = pd.cut(
        dashboard_data["Age"], bins=age_bins, labels=age_labels
    )
    dashboard_data["TenureGroup"] = pd.cut(
        dashboard_data["YearsAtCompany"], bins=tenure_bins, labels=tenure_labels
    )
    dashboard_data["IncomeQuartile"] = pd.qcut(
        dashboard_data["MonthlyIncome"], q=4, labels=income_labels
    )
    dashboard_data.to_csv(OUTPUT_DIR / "employee_dashboard_base.csv", index=False)

    print(json.dumps(profile, indent=2))
    print("\nCategorical effect sizes:\n", categorical_effects_df.to_string(index=False))
    print("\nTop numeric effect sizes:\n", numeric_effects.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
