"""Quick SAC-only runner to add RL results to the existing baseline_kpis.csv."""
import pandas as pd
from src.rle.run_baselines import train_and_eval_sac

# Train SAC on smoke_2023 (short scenario) and hvac_cz1
results = []

print("Training SAC on smoke_2023 (1500 steps)...")
r1 = train_and_eval_sac("smoke_2023", train_start=0, train_end=480, test_start=480, test_end=720, total_timesteps=1500, seed=0)
results.append(r1)

print("\nTraining SAC on hvac_cz1 (1500 steps)...")
r2 = train_and_eval_sac("hvac_cz1", train_start=0, train_end=6000, test_start=6000, test_end=8760, total_timesteps=1500, seed=0)
results.append(r2)

# Load existing results and replace SAC placeholder rows
existing = pd.read_csv("reports/baseline_kpis.csv")
existing = existing[existing["agent"] != "sac"]  # Remove placeholder SAC rows

new_df = pd.concat([existing, pd.DataFrame(results)], ignore_index=True)
new_df.to_csv("reports/baseline_kpis.csv", index=False)

print("\n" + "="*60)
print("SAC RESULTS MERGED")
print("="*60)
for sc in ("smoke_2023", "hvac_cz1"):
    sc_df = new_df[new_df["scenario"] == sc]
    print(f"\n--- {sc} ---")
    cols = ["agent", "cost_total", "carbon_emissions_total", "daily_peak_average"]
    avail = [c for c in cols if c in sc_df.columns]
    print(sc_df[avail].to_string(index=False))
print("\nUpdated reports/baseline_kpis.csv")
