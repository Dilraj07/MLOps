"""
Feature importance and sensitivity analysis for building load forecasting models.
Computes Permutation Feature Importance on held-out test splits to identify
primary drivers of predictive performance, addressing Audit Section 3 findings.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from src.rle.common import resolve_dataset_path
from src.rle.features import build_scenario_feature_table

FEATURE_COLS = [
    "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
    "outdoor_dry_bulb_temperature", "outdoor_relative_humidity",
    "direct_solar_irradiance", "diffuse_solar_irradiance",
    "net_load_lag_1", "net_load_lag_2", "net_load_lag_24"
]

def analyze_feature_importance(
    scenario_name: str = "hvac_cz1",
    train_start: int = 0,
    train_end: int = 6000,
    test_start: int = 6000,
    test_end: int = 8760,
    n_repeats: int = 10,
    random_state: int = 42
) -> pd.DataFrame:
    """Compute permutation feature importance on the held-out test set."""
    data_dir = resolve_dataset_path(scenario_name)
    df = build_scenario_feature_table(data_dir, building_id="Building_1")
    if df.empty:
        return pd.DataFrame()

    target_col = "net_load"
    available_features = [c for c in FEATURE_COLS if c in df.columns]

    df_train = df.iloc[train_start:train_end].dropna(subset=[target_col] + available_features)
    df_test = df.iloc[test_start:test_end].dropna(subset=[target_col] + available_features)

    X_train = df_train[available_features].values
    y_train = df_train[target_col].values
    X_test = df_test[available_features].values
    y_test = df_test[target_col].values

    model = HistGradientBoostingRegressor(max_iter=100, random_state=random_state)
    model.fit(X_train, y_train)

    perm_res = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="neg_mean_absolute_error"
    )

    records = []
    for idx, col in enumerate(available_features):
        records.append({
            "scenario": scenario_name,
            "feature": col,
            "importance_mean": float(perm_res.importances_mean[idx]),
            "importance_std": float(perm_res.importances_std[idx]),
        })

    imp_df = pd.DataFrame(records).sort_values("importance_mean", ascending=False)
    return imp_df

def plot_feature_importance(imp_df: pd.DataFrame, out_path: str = "reports/feature_importance.png"):
    """Plot horizontal bar chart of top permutation feature importances."""
    if imp_df.empty:
        return
    plt.figure(figsize=(9, 5))
    df_sorted = imp_df.sort_values("importance_mean", ascending=True)
    y_pos = np.arange(len(df_sorted))
    plt.barh(y_pos, df_sorted["importance_mean"], xerr=df_sorted["importance_std"],
             align="center", color="#2b5c8f", alpha=0.85, capsize=4, edgecolor="#1a3b5c")
    plt.yticks(y_pos, df_sorted["feature"])
    plt.xlabel("Permutation Importance (MAE Increase upon Shuffling, kWh)", fontsize=10)
    plt.title("Feature Importance Analysis (HistGBM - hvac_cz1 Test Window)", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    print("Computing feature importance analysis...")
    all_imp = []
    for sc in ["hvac_cz1", "ev_2022"]:
        df_imp = analyze_feature_importance(sc)
        if not df_imp.empty:
            all_imp.append(df_imp)

    if all_imp:
        combined = pd.concat(all_imp, ignore_index=True)
        os.makedirs("reports", exist_ok=True)
        combined.to_csv("reports/feature_importance.csv", index=False)
        plot_feature_importance(all_imp[0], "reports/figures/feature_importance.png")
        plot_feature_importance(all_imp[0], "reports/feature_importance.png")
        print("Feature importance plot saved to reports/figures/feature_importance.png")

if __name__ == "__main__":
    main()
