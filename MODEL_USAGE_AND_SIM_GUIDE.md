# Model Usage & Sim (`/app/use`) — Complete Technical & Presentation Guide

> **Purpose:** This guide explains **every feature, control, chart, formula, and backend endpoint** inside the streamlined **Model Usage & Sim** page (`static/simulator/js/page_use.js`, served at `/app/use`), along with a step-by-step **presentation script** so evaluators immediately see that **EnergyRL** is live, real, and fully functional.

---

## 1. The 30-Second Overview

When you click **Model Usage & Sim** in the sidebar (or top notch bar), you have **3 focused tabs**:

| Tab | Question It Answers | Backend Engine & Endpoints |
| :--- | :--- | :--- |
| **1. 24h Asset Replay** | *How does our trained RL model behave hour-by-hour vs baselines?* | `GET /demo/scenarios`, `POST /demo/replay` (`src/serving/demo.py`, `BatteryStorageEnv`) |
| **2. Plug & Play Transfer** | *Can one generalist model control seen, unseen, and custom-sized devices in real time?* | `GET /intel/assets`, `GET /demo/assets`, `GET /metadata`, `POST /demo/transfer`, `POST /predict` |
| **3. District Feeder** | *Can multiple buildings be coordinated so a neighborhood transformer never overloads?* | `POST /district/coordinate` (`src/envs/district_coordinator.py`) |

### Important Architecture Note (If Asked!)
* **`/demo/*` vs `/predict`:**
  * **24h Asset Replay** (`/demo/replay`) calls the **in-memory loaded RL model directly** (`get_model()`) so presentation replays do **not** pollute the live drift-monitor buffer or Prometheus request counters.
  * **Plug & Play Transfer** calls **both** `POST /demo/transfer` (live compatibility + 24h zero-shot replay) **and** `POST /predict` (live 51-dim inference with safety projection and latency measurement, logged to Prometheus and **Model Observability**).

---

## 2. Tab 1: `24h Asset Replay`

### What the User Sees
* **Controls Bar:**
  * **Sample Day (Synthetic):** Dropdown with 3 deterministic 24-hour profiles (`GET /demo/scenarios`):
    1. `Training-distribution day` (`training_day`): Standard TOU tariff ($0.07 off-peak, $0.14 mid, $0.28 peak) and smooth load profile, `0 kW` solar.
    2. `Heatwave evening peak` (`heatwave_peak`, default): Air-conditioning load spike between `13:00` and `23:00`, peak tariff raised to **$0.40/kWh**, plus `2 kW` peak solar bell curve (`06:00–18:00`).
    3. `High solar surplus` (`solar_surplus`): `6 kW` peak rooftop solar array; midday tariff (`10:00–15:00`) drops to **$0.05/kWh**.
  * **Starting Battery SOC (`10%–95%`, step `5%`, default `50%`):** Sets the battery's initial state of charge at `00:00`.
  * **Focus Controller:** Segmented toggle (`No control`, `Price rule`, `Trained model`) controlling which controller's charge/discharge bars appear in Chart 1.
  * **Playback Controls:** Speed selector (`Slow` = 700 ms/hr, `Normal` = 320 ms/hr, `Fast` = 120 ms/hr), **Play 24h** / **Pause**, **Reset**, and the live hour clock (`00:00` to `23:00`).

* **The 4 Panels:**
  1. **Tariff & Battery Action:** Green upward bars = charging (`+kW`), blue downward bars = discharging (`-kW`), overlaid with the hourly tariff step line (`$/kWh`) and red shaded peak-tariff hours.
  2. **Power Drawn from Grid:** Compares `grid_kw = load_kw - pv_kw + battery_kw` across `No control` (dashed), `Price rule` (`tou_rbc`), and `Trained model` (`rl_policy`).
  3. **Battery State of Charge (%):** Shows SOC trajectory strictly bounded between **`Min 10%`** and **`Max 95%`**.
  4. **24h Performance Scorecard:** Accumulates up to the current playback hour showing **Cost ($)**, **vs Ref (% savings)**, **Peak kW**, and **Projected** (hours where physical SOC bounds curtailed the requested action).

### How It Works Under the Hood (`POST /demo/replay`)
1. Loads `configs/descriptors/residential_battery_10kwh.yaml` (**10 kWh capacity**, **5 kW power limit**, **92% efficiency**).
2. Steps `ScenarioBatteryEnv(BatteryStorageEnv)` across 24 hours, feeding a **51-dimensional vector** (`9` descriptor features + `42` padded state features) into `model.predict(full_obs, deterministic=True)` clamped to `[-1, 1]`.
3. Enforces the physical SOC feasibility projection (`soc_min = 0.10`, `soc_max = 0.95`, $\eta = \sqrt{0.92}$).

### How to Present Tab 1 (Exact Script)
> *"First is **24h Asset Replay**. Changing any scenario or SOC slider runs a live 24-hour physics simulation of a 10 kWh / 5 kW battery using our production SAC model (`generalist_v3_s44`).*
> *In **Heatwave evening peak**, pressing **Play 24h** shows the model charging during lower-price hours and discharging during the red `$0.40/kWh` evening peak—cutting both electricity cost and peak grid draw compared to No Control and the Price Rule.*
> *And notice the **Projected** column and 10%/95% bounds: the physical safety layer prevents overcharging or over-discharging."*

**Live Proof Move:** Drag **Starting Battery SOC** from `50%` up to `90%` and watch `Projected` hours appear while SOC never crosses `95%`.

---

## 3. Tab 2: `Plug & Play Transfer`

This merged tab combines the **animated Plug & Play topology**, **Custom Unseen Variant tester**, and **24h Zero-Shot Replay** into one seamless flow.

### What the User Sees
* **Controls Bar:**
  * **Device SOC (`5%–98%`, default `55%`):** Live state of charge sent to `/predict`.
  * **Grid Tariff (`$0.06–$0.48`, default `$0.24`):** Live electricity price sent to `/predict`.
  * **Policy Mode:**
    * **`Plug & Play Policy` (default):** Attaches the live generalist RL model via `POST /predict`.
    * **`No Policy (Usual)`:** Detaches the RL policy (`action = [0.0]`), reverting metrics to the uncontrolled baseline (`0.0% savings`).
  * **`Dispatch` / `Auto-Cycle` buttons:** Run an immediate dispatch or auto-cycle across all 4 devices every `2.2 seconds`.

* **Animated SVG Stage & Device Dock:**
  * **`1 · SOURCE TRAINING FLEET`:** Displays `3 Seen Asset Families` and the `Nearest:` training asset.
  * **`2 · GENERALIST TRANSFER POLICY` (pulsing center hub):** Shows active `model_id` (`51-dim`), `Seen Asset` / `Zero-Shot Transfer` / `Custom Variant (0-Shot)`, `raw → safe` action values, and `5-Dim Compat: XX% · <verdict>`.
  * **`3 · SAFETY PROJECTION`:** Displays `0 Violations (Safe)` (green) or `Clamped to Bounds` (amber) + live `/predict` latency in ms.
  * **4 Clickable Devices (`SEEN` vs `UNSEEN`) + Dock Cards:** Click any device node or dock button (`Transfer & Dispatch` or `Unplug` / `Plug In`) to hot-swap or hot-unplug assets in real time. Wires animate forward, reverse (discharging), amber (safety-clamped), or grey/dashed (unplugged / No Policy).

* **Custom Unseen Variant Strip:**
  * Pick any replayable base asset (`pnp-var-base`), type **any** `Cap (kWh)` and `Power (kW)`, and click **`Test Custom Variant`** (with **`Clear Variant`** to return to the preset fleet).

* **4 Operating KPI Cards:**
  * **Operating Mode** (`Transfer Policy` vs `Usual Baseline`)
  * **Cost Ratio & Savings** (`cost_ratio×` and `% vs usual` on `heatwave_peak`)
  * **Peak Demand Ratio** (`peak_ratio×` and `% vs usual`)
  * **Safety & Latency** (`0 Violations` / `Clamped` + real `latency_ms`)

* **Bottom Card — `Zero-Shot 24h Replay`:**
  * Shows the full 24h `Zero-Shot 24h Grid Import` chart (for storage/supercapacitor/custom variants) or `Overnight EV Session` chart (for EV chargers, ending at `08:00`) alongside the comparison table (`No control` / `Plug-and-charge`, `Price rule`, `Trained model`).

### How It Works Under the Hood (`dispatchPlugPlay()`)
Every interaction fires **2 parallel backend requests** (plus `GET /metadata` on first load):
1. `POST /demo/transfer` (`scenario_id: "heatwave_peak"`, with optional `overrides: { capacity, power_limit }`) — runs the 5-dimension `CompatibilityChecker` and executes the 0-fine-tuning-step 24h physics replay.
2. `POST /predict` (when `Plug & Play Policy` is on and the active device is plugged in) — builds the 9-dim asset descriptor + 42-dim state observation, runs the SAC policy, applies the 2-layer safety projection, and returns `raw_action`, `action`, `was_projected`, and `latency_ms`.

### How to Present Tab 2 (Exact Script)
> *"Our core research question is: can **one** trained policy control seen and unseen energy assets with **zero retraining**?*
> *Here in **Plug & Play Transfer**, the pulsing center hub is our single `generalist_v3_s44` model. Below are both **SEEN** training assets and **UNSEEN** target devices (like the supercapacitor buffer). Clicking **Auto-Cycle** or **Transfer & Dispatch** sends the device's 9-number descriptor to the policy, checks 5-dimension compatibility, executes a real `POST /predict` call in milliseconds, and plots the full 24-hour zero-shot replay right underneath.*
> *Toggling **No Policy (Usual)** or clicking **Unplug** disconnects the wire and immediately reverts savings to 0%. And if you give me any random battery size and kW rating right now, I can type it into **Custom Unseen Variant** and click **Test Custom Variant** to prove nothing is pre-canned."*

---

## 4. Tab 3: `District Feeder`

### What the User Sees
* **Controls Bar:**
  * **Building Demand:** `Typical day` vs `High evening demand` (`surge`, default — forces all 3 buildings to request `action = +1.0` simultaneously during `17:00–21:00`).
  * **Feeder Limit (`30–90 kW`, step `5 kW`, default `55 kW`):** Neighborhood transformer capacity limit.
  * **Coordinator (`Off` / `On`, default `On`):** Toggles between uncoordinated demand and coordinated dispatch.
  * **Hour Slider (`00:00–23:00`, default `18:00`) + Play:** Scrubs through the 24-hour day.
* **Left Panel — Microgrid Schematic SVG:**
  * Shows the **Neighbourhood Transformer** (Green `SAFE` $\le 85\%$, Amber `SAFE` $85\%–100\%$, Red `OVERLOAD` $> \text{limit}$) wired to:
    1. `Homes + battery` (`bldg_residential_01`, priority `1.0`)
    2. `Office + 50 kW chiller` (`bldg_commercial_02`, priority `1.2`)
    3. `EV depot` (`bldg_ev_depot_03`, priority `1.5` — highest priority)
* **Right Panel — `24h Feeder Demand vs Limit` Chart:**
  * Red dashed = `Without coordinator`, Green solid = `With coordinator`, Black dashed = `limit XX kW`.

### How It Works Under the Hood (`POST /district/coordinate`)
Calls `DistrictGridCoordinator.dispatch_timestep()` for hours `0..23`. When `total_unconstrained > feeder_capacity_kw`, it allocates remaining headroom across flexible loads using iterative **priority-weighted allocation** (`EV depot 1.5 > Office 1.2 > Homes 1.0`) and enforces a strict cap so `coordinated_demand_kw <= feeder_capacity_kw`.

### How to Present Tab 3 (Exact Script)
> *"Finally, **District Feeder** shows 3 heterogeneous buildings sharing a **55 kW** neighborhood transformer at **18:00** during an evening demand surge.*
> *Switch **Coordinator → Off** and the transformer turns **RED (`OVERLOAD`)**. Switch **Coordinator → On** and the coordinator allocates headroom by priority weight (EV depot `1.5` > Office `1.2` > Homes `1.0`), snapping total demand safely under **55 kW** (`SAFE`)."*

---

## 5. Recommended 3.5-Minute Live Demo Flow

1. **Overview & Pipeline (`/app`) — 30 sec:** Point out the active model (`generalist_v3_s44`) and walk left-to-right across the 5 core pipeline stages + 4 supporting pillars.
2. **Model Usage & Sim (`/app/use`) → Tab 1 (`24h Asset Replay`) — 50 sec:** Play `Heatwave evening peak`, show cost & peak reduction, then drag `Starting Battery SOC` to `90%` to prove `Projected` safety clamping.
3. **Tab 2 (`Plug & Play Transfer`) — 80 sec:** Click **Auto-Cycle** (or an `UNSEEN` device), toggle **No Policy (Usual)** vs **Plug & Play Policy**, then type random `Cap (kWh)` / `Power (kW)` numbers into **Custom Unseen Variant** and click **Test Custom Variant**.
4. **Tab 3 (`District Feeder`) — 40 sec:** Toggle **Coordinator** `Off` (RED `OVERLOAD`) → `On` (GREEN `SAFE`), and drag **Feeder Limit** down to `40 kW`.
