"""
Next-hour and multi-hour building load forecasting baselines.
Evaluates:
  1. Persistence (lag-1)
  2. Seasonal Naive (lag-24)
  3. Ridge Regression
  4. HistGradientBoostingRegressor
Computes MAE, RMSE, and normalized MAE (nMAE) on held-out test periods.
"""
import os
import yaml
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.rle.features import build_scenario_feature_table
from src.rle.common import resolve_dataset_path, setup_mlflow

def evaluate_scenario_forecasts(
    scenario_name: str,
    train_start: int = 0,
    train_end: int = 6000,
    test_start: int = 6000,
    test_end: int = 8760,
    seed: int = 0
) -> pd.DataFrame:
    """Run forecast models for a scenario on Building_1 net load."""
    data_dir = resolve_dataset_path(scenario_name)
    df = build_scenario_feature_table(data_dir, building_id="Building_1")
    if df.empty or len(df) <= test_start:
        return pd.DataFrame()

    target_col = "net_load"
    feature_cols = [
        "hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend",
        "outdoor_dry_bulb_temperature", "outdoor_relative_humidity",
        "direct_solar_irradiance", "diffuse_solar_irradiance",
        "net_load_lag_1", "net_load_lag_2", "net_load_lag_24"
    ]
    # Keep only available features
    feature_cols = [c for c in feature_cols if c in df.columns]

    # Split train and test strictly
    df_train = df.iloc[train_start:train_end].dropna(subset=[target_col] + feature_cols)
    df_test = df.iloc[test_start:test_end].dropna(subset=[target_col] + feature_cols)

    y_train = df_train[target_col].values
    X_train = df_train[feature_cols].values

    y_test = df_test[target_col].values
    X_test = df_test[feature_cols].values

    mean_y_test = float(np.mean(np.abs(y_test))) if len(y_test) > 0 else 1.0
    if mean_y_test < 1e-4:
        mean_y_test = 1.0

    results = []

    # 1. Persistence (lag 1)
    if "net_load_lag_1" in df_test.columns:
        pred_pers = df_test["net_load_lag_1"].values
        mae = float(mean_absolute_error(y_test, pred_pers))
        rmse = float(np.sqrt(mean_squared_error(y_test, pred_pers)))
        nmae = float(mae / mean_y_test)
        results.append({
            "scenario": scenario_name, "model": "persistence",
            "MAE": round(mae, 4), "RMSE": round(rmse, 4), "nMAE": round(nmae, 3)
        })

    # 2. Seasonal Naive (lag 24)
    if "net_load_lag_24" in df_test.columns:
        pred_snaive = df_test["net_load_lag_24"].values
        mae = float(mean_absolute_error(y_test, pred_snaive))
        rmse = float(np.sqrt(mean_squared_error(y_test, pred_snaive)))
        nmae = float(mae / mean_y_test)
        results.append({
            "scenario": scenario_name, "model": "seasonal_naive",
            "MAE": round(mae, 4), "RMSE": round(rmse, 4), "nMAE": round(nmae, 3)
        })

    # 3. Ridge Regression
    ridge = Ridge(alpha=1.0, random_state=seed)
    ridge.fit(X_train, y_train)
    pred_ridge = ridge.predict(X_test)
    mae = float(mean_absolute_error(y_test, pred_ridge))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred_ridge)))
    nmae = float(mae / mean_y_test)
    results.append({
        "scenario": scenario_name, "model": "ridge",
        "MAE": round(mae, 4), "RMSE": round(rmse, 4), "nMAE": round(nmae, 3)
    })

    # 4. HistGradientBoostingRegressor
    hgbm = HistGradientBoostingRegressor(max_iter=100, random_state=seed)
    hgbm.fit(X_train, y_train)
    pred_hgbm = hgbm.predict(X_test)
    mae = float(mean_absolute_error(y_test, pred_hgbm))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred_hgbm)))
    nmae = float(mae / mean_y_test)
    results.append({
        "scenario": scenario_name, "model": "hist_gbm",
        "MAE": round(mae, 4), "RMSE": round(rmse, 4), "nMAE": round(nmae, 3)
    })

    # Save model artifact
    try:
        import joblib
        os.makedirs("models", exist_ok=True)
        joblib.dump(hgbm, f"models/hist_gbm_{scenario_name}.joblib")
    except Exception:
        pass

    for r in results:
        print(f"[{scenario_name}] {r['model']}: MAE={r['MAE']:.4f} nMAE={r['nMAE']:.3f}")

    return pd.DataFrame(results)

def main():
    print("Running forecast baselines...")
    params_path = "params.yaml"
    if os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
    else:
        params = {}

    scenarios = params.get("scenarios", {
        "hvac_cz1": {"train_start": 0, "train_end": 6000, "test_start": 6000, "test_end": 8760},
        "ev_2022": {"train_start": 0, "train_end": 6000, "test_start": 6000, "test_end": 8760}
    })

    all_dfs = []
    # Test on key representative scenarios: hvac_cz1 and ev_2022
    target_evals = ["hvac_cz1", "ev_2022"]

    for sc_name in target_evals:
        sc_cfg = scenarios.get(sc_name, {})
        df_res = evaluate_scenario_forecasts(
            sc_name,
            train_start=sc_cfg.get("train_start", 0),
            train_end=sc_cfg.get("train_end", 6000),
            test_start=sc_cfg.get("test_start", 6000),
            test_end=sc_cfg.get("test_end", 8760),
            seed=0
        )
        if not df_res.empty:
            all_dfs.append(df_res)

    if all_dfs:
        res_df = pd.concat(all_dfs, ignore_index=True)
        os.makedirs("reports", exist_ok=True)
        res_df.to_csv("reports/forecast_metrics.csv", index=False)
        print("Forecast baselines completed. Saved to reports/forecast_metrics.csv")

if __name__ == "__main__":
    main()
