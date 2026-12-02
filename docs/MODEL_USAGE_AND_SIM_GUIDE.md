# Model Usage & Sim (`/app/use`) — Plain-English Viva & Demo Guide

> **In one sentence:** This page proves that **one** trained AI model (`generalist_v3_s44`, SAC) can control seen batteries, adapt **zero-shot** to brand-new unseen devices, enforce **zero safety violations**, and balance a **neighborhood grid feeder** in real time.

---

## 1. Plain-English Dictionary (Every Variable & Metric)

| Term on Screen | What It Means in Plain English |
|---|---|
| **SOC (State of Charge %)** | How full the battery/device is (`10%` = empty safety floor, `95%` = full safety ceiling). |
| **Grid Tariff (`$/kWh`)** | Electricity price at that hour. High during peak evening (`17:00–21:00`), cheap at night. |
| **Action (`Charge +kW` / `Discharge -kW`)** | What the AI decides: `+kW` = charge from grid/solar; `-kW` = discharge to power the building and cut grid import. |
| **`raw → safe` (e.g. `-0.38 → -0.38`)** | `raw` is what the AI wants (`-1` to `+1`); `safe` is after the **Safety Projection** checks battery limits so it never overcharges or drains below `10%`. |
| **Cost (`$`) & `vs Ref` (`%`)** | Total 24-hour electricity bill and % saved compared to doing nothing (**No control**). Negative (`-14.2%`) = money saved. |
| **Cost Ratio (e.g. `0.858×`)** | `AI Cost ÷ No-Control Cost`. Below `1.000×` means cheaper (`0.858×` = **14.2% savings**). |
| **Peak kW / Peak Demand Ratio** | Highest single-hour power drawn from the grid. Lower is better for the power grid. |
| **Peak Gate (`PASS` / `FAIL`)** | Production rule: Peak must stay **`<= 1.05×`** of the baseline. Above `1.05×` = **FAIL** (causes grid spikes). |
| **5-Dim Compat (`%`)** | How similar a new device is to the training fleet across 5 physical traits (capacity, power, efficiency, response speed, reversibility). |
| **Safety & Latency (`0 Violations · ms`)** | Confirms **0** physical rule violations and shows real API response time in milliseconds. |

---

## 2. The 3 Tabs (What Each One Does)

### Tab 1: `24h Asset Replay` (Hour-by-Hour Simulation)
- **What it tests:** **Residential Battery Storage (`10 kWh / 5 kW`)** (`residential_battery_10kwh`) across a 24-hour day (`Training-distribution day`, `Heatwave evening peak`, or `High solar surplus`).
- **Controls:** Change **Sample Day**, drag **Starting Battery SOC** (`10%–95%`), or click **Play 24h** to watch hour-by-hour charging/discharging.
- **3 Charts + Scorecard:**
  1. **Tariff & Battery Action:** Green bars = charging, blue bars = discharging, red background = expensive peak hours.
  2. **Power Drawn from Grid:** Compares `No control` vs `Price rule` vs `Trained model`.
  3. **Battery State of Charge (%):** Stays strictly inside `10%–95%`.
  4. **24h Performance Scorecard:** Shows `Cost`, `vs Ref`, `Peak kW`, and `Peak Gate`.

### Tab 2: `Plug & Play Transfer` (Live AI Predictions + Zero-Shot Transfer)
- **What it tests:** Plugging different **SEEN** (training) and **UNSEEN** (never trained on) devices into the same AI hub without retraining.
- **4 Dock Devices:**
  1. `Battery storage system` (`10 kWh / 5 kW`) — **SEEN**
  2. `Fleet EV charger` (`40 kWh / 7 kW`) — **SEEN**
  3. `Supercapacitor grid buffer` (`2.5 kWh / 15 kW`) — **UNSEEN**
  4. `Irrigation water pump` (`15 kW`) — **UNSEEN**
- **Controls:**
  - **Device SOC** & **Grid Tariff:** Live inputs sent directly to `POST /predict`.
  - **Policy Mode:** `Plug & Play Policy` (AI active) vs `No Policy (Usual)` (AI off → `0%` savings).
  - **Dispatch / Auto-Cycle:** Runs live `/predict` + 24h zero-shot replay (`POST /demo/transfer`).
  - **Custom Unseen Variant:** Pick any base device, enter **any** `Cap (kWh)` and `Power (kW)`, and click **Test Custom Variant** to prove live inference.

### Tab 3: `District Feeder` (Multi-Building Grid Protection)
- **What it tests:** 3 buildings sharing one **55 kW** neighborhood transformer (`Homes + battery` priority `1.0`, `Office + 50 kW chiller` priority `1.2`, `EV depot` priority `1.5`).
- **What happens:** During the `17:00–21:00` surge, turning **Coordinator → Off** overloads the transformer (**RED `OVERLOAD`**). Turning **Coordinator → On** caps total load under `55 kW` (**GREEN `SAFE`**) while protecting high-priority buildings first.

---

## 3. Chart-by-Chart Breakdown (What Every Line, Bar & Axis Means)

### Tab 1 — `24h Asset Replay` (3 Charts)
1. **Tariff & Battery Action**
   - **Axes:** Bottom = Hour (`00–23`); Left = Battery power (`kW`); Right = Electricity price (`$/kWh`).
   - **Green bars (pointing UP, `+kW`):** Battery is **charging** (storing cheap energy).
   - **Blue bars (pointing DOWN, `-kW`):** Battery is **discharging** (supplying the building to cut grid import).
   - **Step line & red bands:** The step line is the hourly price (`$/kWh`); **red shaded bands** (`06:00–09:00` and `17:00–21:00`) are expensive peak hours. Good AI behavior = charge outside red bands, discharge inside red bands.
2. **Power Drawn from Grid (`grid kW`)**
   - Shows `grid_kw = building_load - solar_pv + battery_action`.
   - **Dashed line (`No control`):** Raw building demand with no battery.
   - **Grey line (`Price rule`):** Often drops during peak, **but spikes high** at cheap hours when it charges aggressively.
   - **Orange line (`Trained model`):** Cuts peak grid draw smoothly without creating big rebound spikes.
3. **Battery State of Charge (`Battery %`)**
   - Shows battery % from `00:00` to `23:00` between **`Min 10%`** and **`Max 95%`**. Lines never cross those two bounds because the safety layer blocks overcharging/over-discharging.

### Tab 2 — `Plug & Play Transfer` (`Zero-Shot 24h Replay` Chart)
- **For Storage / Supercapacitor / Custom Variants (`Zero-Shot 24h Grid Import`):** Same `grid kW` lines (`No control`, `Price rule`, `Trained model`) on `Heatwave evening peak`, proving the single model controls unseen/custom devices with **0 retraining**.
- **For EV Chargers (`Overnight EV Session`):** Y-axis = `SOC %` from evening arrival (`18:00`) to morning departure (`08:00`) with a green **`Target 80%`** line. `Plug-and-charge` rushes to charge during expensive evening peak; `Trained model` shifts charging to cheaper overnight hours while still reaching `Target 80%` (`0.0 kWh` unserved).

### Tab 3 — `District Feeder` (`24h Feeder Demand vs Limit` Chart)
- **Red dashed line (`Without coordinator`):** Total demand of all 3 buildings uncoordinated — exceeds the transformer limit during `17:00–21:00`.
- **Green solid line (`With coordinator`):** Total demand after priority-weighted coordination — stays safely below the **black dashed `limit XX kW`** line.

---

## 4. Teacher Q&A Cheat Sheet ("If Asked...")

### Q1: *"Show me a live prediction right now."*
1. Open **Plug & Play Transfer**.
2. Move **Device SOC** (e.g. `30%` = wants to charge, or `80%` = ready to discharge) and **Grid Tariff** (e.g. `$0.40`).
3. Click **Dispatch** (or **Transfer & Dispatch** on any card).
4. Point to the center hub (`raw → act` and `kW`), **Safety & Latency** (`0 Violations · ~1 ms`), and the **Zero-Shot 24h Replay** chart below.

### Q2: *"Prove it works on an unseen / custom device (not pre-recorded)."*
1. In **Custom Unseen Variant**, select **`unseen supercapacitor buffer`**, type **`Cap = 10`**, **`Power = 5`**, and click **Test Custom Variant**.
2. Show the result: **`0.858×` cost (`-14.2%` saved)**, **`1.037×` peak (`PASS`)**, **`0 Violations`**, and **`91%` 5-Dim Compatibility** — all with **0 retraining steps**.
*(Good backup combinations: `residential battery` with `8 / 4` or `12 / 6`, or `fleet ev charger` with `40 / 11`.)*

### Q3: *"Why is your AI model best if `Price rule` sometimes has a slightly lower `$` cost?"*
Point directly to the **Peak kW** and **Peak Gate** columns:
- **`Price rule`** blindly charges at full power the moment off-peak starts, which saves a few extra cents (`-14.5%` vs `-14.2%`) **but spikes grid peak to `4.75 kW` (`1.188×`) → `FAILS` the `1.05×` Peak Gate**.
- **`Trained model`** optimizes **cost AND grid stability together**: it achieves nearly identical savings (`-14.2%`) while keeping peak at **`4.16 kW` (`1.04×`) → `PASSES` the Peak Gate**, and works **zero-shot** on new devices without anyone writing custom rules for each device.

### Q4: *"What stops the AI from damaging the battery?"*
- Every action passes through a deterministic **Safety Projection** layer (`[-1, 1]` + physical SOC bounds `10%–95%`). Even if the neural network outputs an aggressive action, it is clamped before reaching the device (`0 Violations`).

### Q5: *"How do I show multi-building coordination?"*
1. Open **District Feeder** at `18:00` (`High evening demand`, `55 kW` limit).
2. Click **Coordinator → Off** → transformer turns **RED (`OVERLOAD`)**.
3. Click **Coordinator → On** → transformer turns **GREEN (`SAFE`)**, capping demand under `55 kW` by priority (`EV depot > Office > Homes`).
