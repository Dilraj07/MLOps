"""
Multi-seed baseline evaluation runner.
Runs SAC on smoke_2023 with seeds 0, 1, 2 to measure seed variance,
addressing Audit Section 4 (Multi-seed evaluation reproducibility).
"""
import os
import sys

sys.path.insert(0, os.path.abspath("."))
import pandas as pd

from src.rle.run_baselines import train_and_eval_sac


def main():
    print("Running multi-seed evaluation for SAC on smoke_2023...")
    records = []
    for s in [0, 1, 2]:
        print(f"\n--- Running SAC seed={s} ---")
        kpi = train_and_eval_sac(
            "smoke_2023",
            train_start=0,
            train_end=480,
            test_start=480,
            test_end=720,
            total_timesteps=1500,
            seed=s
        )
        records.append(kpi)

    df_seeds = pd.DataFrame(records)
    print("\n--- Multi-seed Summary for SAC on smoke_2023 ---")
    cols = ["seed", "cost_total", "carbon_emissions_total", "daily_peak_average"]
    print(df_seeds[cols].to_string(index=False))

    mean_cost = df_seeds["cost_total"].mean()
    std_cost = df_seeds["cost_total"].std()
    mean_carb = df_seeds["carbon_emissions_total"].mean()
    std_carb = df_seeds["carbon_emissions_total"].std()
    print(f"\nMean Cost: {mean_cost:.3f} +/- {std_cost:.3f}")
    print(f"Mean Carbon: {mean_carb:.3f} +/- {std_carb:.3f}")

    os.makedirs("reports", exist_ok=True)
    df_seeds.to_csv("reports/multiseed_sac_smoke.csv", index=False)
    print("Multi-seed results saved to reports/multiseed_sac_smoke.csv")

if __name__ == "__main__":
    main()
