"""
Script to set TOTAL_TIMESTEPS = 50000 directly in both Kaggle notebooks
"""
import json
import shutil

# --- 1. Update Phase 1 Notebook ---
p1_path = "notebooks/kaggle_phase1_run.ipynb"
with open(p1_path, "r", encoding="utf-8") as f:
    nb1 = json.load(f)

cell_13 = """from stable_baselines3 import SAC
from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
import os

# ========================================================
# TRAINING CONFIGURATION: 50,000 STEPS (FULL RUN)
# ========================================================
TOTAL_TIMESTEPS = 50000   # Set to 50,000 steps for full convergence (~18-22 min on Kaggle)
TRAIN_END_STEP  = 6000    # Full training split (steps 0 to 6000)
BUFFER_SIZE     = 50000   # Replay buffer capacity
BATCH_SIZE      = 256     # Mini-batch gradient update size

print(f"==> Training Configuration: TOTAL_TIMESTEPS={TOTAL_TIMESTEPS:,} | TRAIN_END_STEP={TRAIN_END_STEP}")

# Create training environment for Climate Zone 1
with open('data/raw/citylearn_challenge_2020_climate_zone_1/schema.json') as f:
    schema_cz1_train = json.load(f)
schema_cz1_train['root_directory'] = 'data/raw/citylearn_challenge_2020_climate_zone_1'
schema_cz1_train['simulation_start_time_step'] = 0
schema_cz1_train['simulation_end_time_step'] = TRAIN_END_STEP

train_env = CityLearnEnv(schema=schema_cz1_train, central_agent=True)
wrapped_train = StableBaselines3Wrapper(NormalizedObservationWrapper(train_env))

model = SAC(
    'MlpPolicy',
    wrapped_train,
    learning_rate=3e-4,
    buffer_size=BUFFER_SIZE,
    batch_size=BATCH_SIZE,
    tau=0.005,
    gamma=0.99,
    seed=42,
    verbose=0
)

print(f"Training SAC agent for {TOTAL_TIMESTEPS:,} steps...")
t0 = time.time()
model.learn(total_timesteps=TOTAL_TIMESTEPS)
elapsed = time.time() - t0
print(f"SUCCESS: SAC training completed in {elapsed:.1f}s ({elapsed/60:.2f} mins)!")

# Save model checkpoint
os.makedirs('models', exist_ok=True)
model.save('models/sac_cz1.zip')
model.save(f'models/sac_cz1_{TOTAL_TIMESTEPS}steps.zip')
print(f"Saved SAC model checkpoint to models/sac_cz1.zip and models/sac_cz1_{TOTAL_TIMESTEPS}steps.zip")

# Evaluate SAC on held-out test window (6000 to 8759)
print("Evaluating SAC policy on held-out test split (timesteps 6000 to 8759)...")
with open('data/raw/citylearn_challenge_2020_climate_zone_1/schema.json') as f:
    schema_cz1_test = json.load(f)
schema_cz1_test['root_directory'] = 'data/raw/citylearn_challenge_2020_climate_zone_1'
schema_cz1_test['simulation_start_time_step'] = 6000
schema_cz1_test['simulation_end_time_step'] = 8759

test_env = CityLearnEnv(schema=schema_cz1_test, central_agent=True)
wrapped_test = StableBaselines3Wrapper(NormalizedObservationWrapper(test_env))
obs, _ = wrapped_test.reset()
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, _, term, trunc, _ = wrapped_test.step(action)
    done = term or trunc

kpi_df = test_env.evaluate()
dist_kpis = kpi_df[kpi_df['level'] == 'district'].set_index('cost_function')['value'].to_dict()
evaluation_records.append({
    'scenario': 'hvac_cz1',
    'agent': f'sac_{TOTAL_TIMESTEPS}steps',
    'cost': round(dist_kpis.get('cost_total', 1.0), 3),
    'carbon': round(dist_kpis.get('carbon_emissions_total', 1.0), 3),
    'daily_peak': round(dist_kpis.get('daily_peak_average', 1.0), 3),
    'all_time_peak': round(dist_kpis.get('all_time_peak_average', 1.0), 3),
    'one_minus_load_factor': round(dist_kpis.get('one_minus_load_factor_average', 1.0), 3),
})

# Persist comprehensive baseline KPI table
os.makedirs('reports', exist_ok=True)
df_kpis = pd.DataFrame(evaluation_records)
df_kpis.to_csv('reports/baseline_kpis.csv', index=False)
print('All evaluation results recorded in reports/baseline_kpis.csv')
"""

nb1["cells"][13]["source"] = cell_13.splitlines(keepends=True)
with open(p1_path, "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=1)

# --- 2. Update Phase 2 Notebook ---
p2_path = "notebooks/kaggle_phase2_generalist_transfer.ipynb"
with open(p2_path, "r", encoding="utf-8") as f:
    nb2 = json.load(f)

cell_9 = """# ========================================================
# TRAINING CONFIGURATION: 50,000 STEPS (FULL RUN)
# ========================================================
TOTAL_TIMESTEPS = 50000   # Set to 50,000 steps for full multi-asset convergence (~18-22 min on Kaggle)
BUFFER_SIZE     = 50000   # Multi-asset replay buffer capacity
BATCH_SIZE      = 256     # Mini-batch gradient update size

train_descriptors = fleet_descriptors[:4]  # Train across Battery, EV, Thermal PCM, Water Heater
train_env = MultiAssetSimEnv(train_descriptors, episode_length=168, seed=42)

print(f"Training Generalist SAC on {len(train_descriptors)} asset families for {TOTAL_TIMESTEPS:,} timesteps...")
model = SAC(
    "MlpPolicy",
    train_env,
    learning_rate=3e-4,
    buffer_size=BUFFER_SIZE,
    learning_starts=500,
    batch_size=BATCH_SIZE,
    tau=0.005,
    gamma=0.99,
    seed=42,
    verbose=0
)

t0 = time.time()
model.learn(total_timesteps=TOTAL_TIMESTEPS)
elapsed = time.time() - t0
print(f"SUCCESS: Generalist SAC training completed in {elapsed:.1f}s ({elapsed/60:.2f} mins)!")

os.makedirs("models", exist_ok=True)
model_path = "models/generalist_sac_50k.zip"
model.save(model_path)
print(f"Model checkpoint saved to {model_path}")
"""

nb2["cells"][9]["source"] = cell_9.splitlines(keepends=True)
with open(p2_path, "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=1)

# --- 3. Sync to Desktop ---
shutil.copyfile(p1_path, "C:/Users/Dillu/Desktop/kaggle_phase1_run.ipynb")
shutil.copyfile(p2_path, "C:/Users/Dillu/Desktop/kaggle_phase2_generalist_transfer.ipynb")
print("SUCCESS: Both notebooks configured with TOTAL_TIMESTEPS = 50000 and synced to Desktop!")

