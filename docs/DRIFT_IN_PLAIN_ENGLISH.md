# EnergyRL drift monitoring in plain English

Imagine the battery controller usually sees a particular pattern of solar generation, building demand, and electricity prices. Then the utility changes its tariff, or a hotter week changes cooling demand. The model still receives numbers and returns an action. The question is whether the situation those numbers describe is different enough to investigate. Sometimes the change is real. Sometimes a thermometer started reporting Fahrenheit where the software expects Celsius. Those two cases call for different actions.

**Drift monitoring** compares what the system sees now with a reference that describes normal conditions. In EnergyRL it can support investigations, simulated replays, fallback decisions, or a retraining request. **Retraining produces a candidate. Approval decides whether the candidate may serve.** This guide follows the code at `b56ae3b`. All control, shadow actions, and retraining described here are within the project’s simulation and sandbox boundary. [Pipeline companion](MLOPS_PIPELINE_IN_PLAIN_ENGLISH.md) · [Governance companion](GOVERNANCE_IN_PLAIN_ENGLISH.md)

## 1. Keep the drift paths straight

```mermaid
flowchart TD
    A[Sandbox prediction clients] -->|Requests with asset state| R[Serving API]
    R -->|Recent observation vectors| B[Continuous traffic monitor]
    C[Reference envelope] -->|Baseline distribution| B
    B -->|PSI, KS findings and drift flag| D[Prometheus metrics]
    D -->|Scraped time series| E[Grafana]
    D -->|Firing drift rule| F[Alertmanager]
    F -->|Drift webhook| G[Remediation endpoint]
    B -->|Newly detected drift callback| H[Retraining worker]
    I[Prefect scheduled monitoring] -->|Readiness and serving log analysis| J[Temperature audit]
    J -->|Optional W&B monitoring run| K[Experiment tracking]
    J -->|Detected drift webhook| G
    L[Drift Lab controls] -->|Modes, severities and seed| M[Controlled data injection]
    M -->|Reference and changed arrays| N[Lab detector]
    N -->|Charts, recommendation and shadow example| O[Drift Lab UI]
    N -->|Lab metrics and run record| D
    O -->|Separate opt-in alert request| G
    G -->|Retraining request if applicable| H
    H -->|New checkpoint and measured KPIs| P[Candidate gate]
    P -->|Passing candidate pending approval| Q[Human review]
    Q -->|Approved checkpoint for reload| R
```

There are **three operational ways to spot or exercise a shift**. The continuous monitor uses live sandbox `/predict` observations. The Prefect audit reads recent temperature samples from serving logs. Drift Lab builds controlled synthetic windows so the audience can choose a change and inspect what the detector found. All three can contribute evidence, but they do not use identical reference data, features, or triggers. There are also offline utilities for experiments with injected faults. Mention which path you mean every time you quote a threshold or claim a result. [Continuous monitor](../src/monitor/continuous_monitor.py) · [Prefect monitoring](../src/pipeline/automated_monitoring_flow.py) · [Drift Lab](../src/monitor/drift_lab.py) · [Offline benchmark](../src/monitor/benchmark.py)

## 2. What kind of problem are we detecting?

| Term | Plain English example | What you would inspect |
| --- | --- | --- |
| Input or covariate drift | A heatwave gives the controller hotter conditions than it usually sees. | Temperature, cooling demand, load, and how policy performance changes. |
| Objective or tariff change | The cheapest charge hours move after a rate schedule change. | Tariff-by-hour and a replay under the new prices. |
| Population change | EVs arrive with much lower battery charge than the training fleet. | Arrival state, deadlines, charger capability, and unserved energy. |
| Data quality fault | A Celsius stream is accidentally reported in Fahrenheit. | Units, allowed range, exact repeated values, freshness, ingestion, and fallback. |
| Concept or relationship change | The same weather now produces different load after building equipment changes. | Outcomes and an updated physical or predictive relationship. Marginal input tests alone cannot prove this. |
| Performance degradation | The controller becomes more expensive or misses a charge target. | Measured cost, peak, comfort or service. The inputs can look similar even when performance worsens. |

An input alert says there is evidence of a shift. It never establishes the physical cause on its own. A failure to alert does not prove that every distribution or policy outcome is safe. A periodic monitor complements per-request input checks. A bad reading can trigger fail-closed handling even before the drift monitor has a useful window. [Ingestion and serving checks](../src/serving/api.py) · [Shadow telemetry checks](../src/serving/shadow_mode.py)

## 3. What the continuous monitor actually reads

A successful inference path provides the incoming observation vector to the in-process monitor. The API initializes a deterministic reference envelope with state of charge, price, building load, and sine and cosine of hour. The monitor keeps up to **200** recent rows and requires at least **20** plus a baseline before evaluating. The background check defaults to **30 seconds**, with the interval configurable. The buffer is process-local. Restarting or hitting another worker changes which samples are visible to a given instance. A 200-row buffer measures requests, not necessarily 200 distinct hours or 200 independent buildings. [API initialization and observation recording](../src/serving/api.py) · [Buffer and worker code](../src/monitor/continuous_monitor.py)

The implementation matches current vectors to the baseline width by truncating or padding. The baseline is a configured envelope, and the names are only meaningful when the supplied column order and units match. The monitor accepts an asset-family argument but uses a shared rolling buffer here. It does not create a separate validated baseline for every asset family. Ordinary traffic does not silently become the new reference by default. That protects against gradually teaching the monitor that an ongoing incident is normal. It also means a genuine seasonal shift needs an intentional baseline review. [Observation shaping and baseline behavior](../src/monitor/continuous_monitor.py)

The continuous detector marks a feature if PSI is at least `0.20`, or if the KS p-value is below `0.05` **and** PSI is at least `0.10`. An alert can follow if any feature is marked or the mean PSI meets the `0.20` threshold. There is no Drift Lab logistic regression or Evidently requirement in this loop. When there are too few samples the result is `INSUFFICIENT_DATA`. That is a statement about evidence, not a clean bill of health. The callback is triggered on the transition into drift, so one continuous episode does not cause another callback on every poll. Other dispatch paths can still report separately. [Live detector conditions](../src/monitor/continuous_monitor.py)

## 4. What the Prefect monitor adds

**Prefect** is the workflow runner. Its monitoring flow checks serving readiness, reads JSON lines from `logs/serving.log` or its configured equivalent, and looks for temperature samples. It examines the recent log tail and compares usable samples with a seeded temperature reference. The default audit window is **100** samples, with at least **20** required. It uses PSI and KS, optionally reports to **Weights & Biases**, and sends `/alerts/drift` only on a detected shift. If there is no suitable temperature data the code reports insufficient telemetry. It does not generate fake live readings to make the audit run. [Scheduled monitoring flow](../src/pipeline/automated_monitoring_flow.py) · [Prefect runner](../scripts/run_prefect_worker.py)

Prefect records which task ran, its output, and any failure; W&B can capture the resulting metrics and run details. Neither tool takes battery actions. A scheduled flow requires a running worker or served deployment, access to the right logs, and the correct API URL. A flow pointing to the wrong instance may confirm a healthy server while reading an unrelated or empty log. If asked whether Prefect drives every drift alert, point to the in-process monitor and Alertmanager as independent paths. [Orchestration and telemetry records](../src/pipeline/telemetry.py)

## 5. How Drift Lab builds the experiment

The lab’s control group is a **14-day reference of 336 hourly rows**, generated with a fixed seed of `0`. A typical current window is **7 days or 168 rows**, generated using the selected seed with an offset. The two windows have the same baseline generators before injection but contain different sample draws. The six analyzed columns are outdoor temperature in °C, cooling demand in thermal kW, building load in kW, rooftop solar in kW, electricity price in dollars per kWh, and EV state of charge on arrival as a fraction. The hour column helps generate profiles and make comparisons by hour. It is not a seventh detector feature. [Reference, windows and feature catalogue](../src/monitor/drift_lab.py)

An injection selects a seeded sample of rows. **60% severity means roughly 60% of the window’s rows are selected**, not that each measurement increases by 60%. The effect on a selected row is set by the mode. Multi-injection runs apply each setting in order to the same current window with separate seeded selections. Rows may overlap and later changes may act on earlier changes. The aggregate severity shown for a multi-mode run is an average of the supplied severities, not the percentage of distinct affected rows. Keeping the same seed and settings makes the experiment repeatable. A different active model can still change the policy-impact part of the output. [Injection implementation](../src/monitor/drift_lab.py)

| Mode | What the code changes on selected rows | What to look for |
| --- | --- | --- |
| No drift | Leaves the sampled current window clean. | Normal random differences and usually stable results. Useful as a negative control. |
| Heatwave | Adds `8 °C` and recomputes related cooling and building demand. | Correlated changes in weather-related features. |
| Winter | Subtracts `12 °C`, scales selected solar values to 35%, and recomputes loads. | Lower temperature and solar with a different heating/cooling pattern. |
| Tariff change | Sets `0.42` during hours 14–19, `0.11` during 9–13, and `0.05` otherwise. | Price can change without the building physics changing. |
| Sensor fault | Converts a temperature number to Fahrenheit without changing the expected unit, and sets solar to zero. | Impossible temperature values or excess daytime solar zeros. |
| Unseen fleet | Changes EV arrival charge to the range `0.02–0.12` on selected rows. | Arrivals are substantially more depleted. Check compatibility and departure energy. |

The injector and detector have separate jobs. The detector receives reference and current arrays, optional model access, and settings used for the calculation. It does not get the injection mode as an answer. The mode is attached afterward as known ground truth so you can see whether an alert was expected. `No drift` is one way to check false alarms. Multiple seeds and severity levels are needed to say anything stronger than one successful example. [Detector and reports](../src/monitor/drift_lab.py) · [Blind detection and reproducibility tests](../tests/test_drift_lab.py)

## 6. What the five signals mean and how their thresholds work

**KS** stands for Kolmogorov–Smirnov. Its statistic is the largest separation between the two samples’ accumulated fractions. For example, compare what fraction of each window is below `25 °C`, then do the same across all temperatures. The statistic reports the largest gap. The p-value expresses how surprising the observed separation is under the test’s null model and assumptions. It is not the probability that the site has drifted. The lab starts from family-wide alpha `0.05` and divides by six using a Bonferroni correction, giving about `0.00833` per feature. This limits false alarms across multiple comparisons under the test assumptions. It can also reduce sensitivity to subtle changes. [Lab detector](../src/monitor/drift_lab.py)

**PSI** stands for Population Stability Index. The lab builds bins from reference quantiles and asks how the proportions of records in the bins changed. Its formula sums `(current share − reference share) × log(current share / reference share)` across bins. A small floor avoids division by zero, and open endpoints catch values outside the reference range. A PSI of `0.20` is a divergence score, not 20% accuracy or 20% of rows drifting. Display histograms use common edges spanning both windows and need not match the numerical PSI bins. The live monitor uses the shared detector utility, which chooses bucket counts differently from the lab. [Lab PSI](../src/monitor/drift_lab.py) · [Shared PSI and KS](../src/monitor/detectors.py)

| Signal | Exact rule or interpretation in this checkout |
| --- | --- |
| Project feature drift | A feature needs KS p-value below `0.05 / 6` **and** PSI at least `0.10`. PSI bands begin at `0.10` for moderate and `0.25` for major. At least two flagged features out of six trigger this dataset-level signal. |
| Domain classifier | AUC at least `0.60` can produce a warning, and at least `0.70` triggers an alarm. It measures separation between the two windows. |
| Data quality | At least 5% outside the configured range in any feature, or at least a 25 percentage point increase in exact daytime solar zeros. The solar check uses hours 9 through 15. |
| Policy impact | The same available policy is replayed on the reference and current profiles. A rise greater than `0.05` in cost ratio triggers the signal. A ratio increase from `0.82` to `0.88` is `+0.06` against the respective scenario references. |
| Evidently | An optional independent report on the same columns. It chooses its own per-feature test and this setup uses a 50% dataset drift share. An unavailable result should be named rather than presented as agreement. |

The **domain classifier** is a small scikit-learn logistic regression. It learns whether a row looks like reference or current. Cross-validation produces probabilities for rows held out of each classifier fit, then ROC AUC measures how well they rank the window labels. AUC around `0.5` corresponds to limited separability in this experiment. AUC near `1` means the windows are easy to distinguish. It does not measure the energy controller’s prediction accuracy. The implementation standardizes the combined data before cross-validation and uses shuffled row folds, so present this as a diagnostic on the lab samples. It is not a strict forward-in-time generalization test. [Classifier implementation](../src/monitor/drift_lab.py)

For **policy impact**, the code builds an average 24-hour profile for each window using price, load and solar by hour. It replays a simulated 10 kWh battery policy and compares cost ratios against NoControl for each profile. That is more informative than an input shift score alone, but averaging can hide short extreme events. Battery cost impact cannot by itself establish EV service, heater comfort or field performance. The result may be absent if a compatible policy is unavailable. [Policy impact calculation](../src/monitor/drift_lab.py)

**Overall status** is `drift` when any of the five alarm signals is true. If none fires, a flagged feature or classifier AUC at least `0.60` produces `warning`. Otherwise the result is `stable`. These are engineering defaults used by this project, not universal statistical or safety limits. If asked why Evidently and the project detector could disagree, point to differences in feature tests, cutoffs, binning, and the number of features needed to trigger a dataset verdict. [Verdict and thresholds](../src/monitor/drift_lab.py)

## 7. Read the page from top to bottom

| UI section | What it shows | What to say when presenting |
| --- | --- | --- |
| Continuous Live Traffic Buffer | Last live evaluation, sample count, PSI and flagged features. | These are API observations. They are separate from the lab’s synthetic run. |
| Controlled Drift Lab | Selected modes, severities, seed, and optional retrain checkbox. | This is where you define the experiment. The checkbox governs an extra request. |
| Run header and signal cards | Window sizes, seed, detection status, and which of five signals voted for drift. | Identify the precise signal carrying the verdict. A red headline alone does not explain the cause. |
| Per-feature KS and PSI | Tested feature, means, KS statistic, p-value, PSI and flags. Selecting a row opens a histogram. | Compare the distributions and units before interpreting one number. |
| Response Timeline | Detection, replay or shadow response, and a recommended or contextual next action. | The lab can display an existing pending candidate. Verify its ID against the actual retrain response before claiming this run created it. |
| Shadow Mode & Safety Decision | Requested and applied sample action, mode and reason. | It is a simulated example of projection or fallback. It is not a live dispatch record. |
| Lab Run History | Summaries of controlled experiments. | Inspect the run’s mode, severity and seed when repeating it. |
| Drift Alert Incidents | Alert and remediation records from the serving path. | Check the incident and candidate before claiming a retrain happened. |

The browser calls `/demo/drift/catalogue` for options and `/demo/drift/run` for computation. `/demo/drift/latest` and `/demo/drift/history` expose the latest result and saved summaries. An auditor can open the Evidently report route when available. The live monitor has separate status and evaluation endpoints, and `/alerts/drift/history` supplies alert incidents. The lab writes `logs/drift_lab.jsonl` by default and can export an HTML report. The API writes operational drift incidents to a different JSON Lines file, and it may create governance incident rows where that storage is available. [Drift dashboard](../static/simulator/js/page_drift.js) · [Lab routes](../src/serving/demo_routes.py) · [Live routes and incident writer](../src/serving/api.py)

## 8. What happens on a drift or fault signal

Recommendations are chosen from the measured signature, not the selected scenario label. A data quality alarm suggests fixing ingestion first. A changed EV fleet suggests compatibility and zero-shot testing. A changed tariff suggests evaluating the same model under the new prices and considering retraining if measured cost worsens. Weather drift can merit watching more windows if measured policy cost still holds. An unfamiliar combination warrants investigation. The scripted shadow example can show an applied fallback action or a projected action limited by a simulated battery’s state of charge. In real sandbox `/shadow/telemetry` calls, the gateway independently checks freshness, numeric validity and schema. Its default staleness threshold is more than 300 seconds. Those checks do not wait for a drift verdict. [Recommendation and shadow example](../src/monitor/drift_lab.py) · [Shadow gateway](../src/serving/shadow_mode.py)

There is a current caveat worth saying clearly in a viva. The recommendation for a sensor fault is to fix the data rather than retrain. The Drift Lab UI’s optional **Auto-retrain** logic, however, checks for warning or drift and a checked box. It does not filter out the `fix_pipeline` recommendation before issuing the separate alert request. A HOLD shown in the lab timeline is therefore a recommendation, not proof of an enforced server-side quality block. Leave the auto-retrain checkbox off for a sensor-fault-only demonstration and show the fallback and investigation evidence. The tests and code distinguish the lab report from the actual remediation request. [UI dispatch conditions](../static/simulator/js/page_drift.js) · [Recommendation engine](../src/monitor/drift_lab.py)

**Prometheus** scrapes `/metrics`, stores time series, and evaluates rules. **Grafana** queries that data using PromQL. **Alertmanager** routes firing alerts to receivers. In this stack the continuous-drift rule is wired to the FastAPI `/alerts/drift` webhook. Alertmanager can send resolution notifications. Resolved alerts do not trigger another retrain. Separately, the in-process monitor can submit a newly flagged shift to its background worker, and Prefect can trigger the webhook. A training lock prevents concurrent retraining collisions within the serving process. That is different from persistent cross-process deduplication. [Prometheus config and alert rules](../monitoring/prometheus.yml) · [Alert rules](../monitoring/alert.rules.yml) · [Alertmanager routing](../monitoring/alertmanager.yml) · [Webhook and retraining](../src/serving/api.py)

Prometheus also has rules for P99 latency above 50 ms, safety projection events, a high fallback rate, and an unreachable API. Those are operational signals with different causes. The drift webhook requires the applicable auditor role or machine credential when authentication is enforced. Confirm the receiver can authenticate to the target before presenting a successful end-to-end alert delivery. The in-process callback does not depend on an Alertmanager HTTP request. [Rule thresholds](../monitoring/alert.rules.yml) · [Webhook authorization](../src/serving/api.py)

The worker assigns a timestamped model ID and writes a new checkpoint. It can try to warm-start compatible SAC weights from the current model or a known generalist checkpoint. If it cannot use a compatible warm start, the runner can train fresh. It trains in the custom multi-asset simulator. The alert sends a reason and feature names, not the entire drift window or a new tariff dataset. So a passing generic retrain does not automatically demonstrate adaptation to that exact incident. Test the candidate in the shifted scenario if you want to claim that. [Retrain entry point](../src/serving/api.py) · [Warm-start and evaluation code](../src/training/train_generalist_runner.py)

After training, the worker calculates empirical cost, peak, discomfort, and EV shortfall. An evaluation failure stops the release path, even if a ZIP was written. A failing gate leaves a rejected candidate. A passing gate stages it as `PENDING_APPROVAL`. Only an authorized human action on the serving release path can approve that candidate, recheck eligibility, and reload the checkpoint. An eligible rollback is also an operator decision. A drift alert, candidate ID, passing evaluation, approval and verified serving switch are five different stages of evidence. [Registry and gate](../src/registry/gate.py) · [Closed-loop tests](../tests/test_closed_loop.py) · [Governance companion](GOVERNANCE_IN_PLAIN_ENGLISH.md)

## 9. Why Grafana can show no data while the page works

The data chain is **requests → instrumented API process → `/metrics` → Prometheus → Grafana query**. Prometheus initiates the scrape. Grafana sends queries and displays the returned series. If Compose scrapes `controller-api:8000`, traffic sent to a separate Windows process at the same host port will not appear in those Docker series. A healthy `up` metric only demonstrates successful scraping. It does not establish that inference traffic, drift lab runs, or fallback events have occurred. [Compose configuration](../docker-compose.yml) · [Prometheus configurations](../monitoring/)

Check the scrape target and its last error, query the exact metric in Prometheus, then check the dashboard datasource and time range. A request-rate series needs requests in the selected window. A latency histogram can have zero observations, so a percentile may be unavailable. A Drift Lab gauge reports the latest exported run, while continuous drift and retraining metrics have their own names. Grafana permissions can also prevent reading the saved dashboard even when its Prometheus datasource is healthy. [Grafana datasource](../monitoring/grafana/provisioning/datasources/prometheus.yml) · [Grafana queries](../monitoring/grafana/dashboards/energy_controller.json)

## 10. A demo sequence that you can defend

1. Run **No drift** with auto-retrain off. Explain the reference versus current sizes and why identical generators produce small random differences.
2. Keep the same seed and choose **Tariff change**. Show the price histogram, per-feature results, and measured policy cost impact if present. Explain why a one-feature change can trigger caution without two features drifting.
3. Run **Sensor Fault** with auto-retrain off. Show the out-of-range fraction, daytime zeros, and the simulated fallback. Explain why a unit error should be corrected upstream.
4. Select **Heatwave + Tariff change**. Show the two severities and point out that affected rows can overlap. Identify which signal determined the overall verdict.
5. If showing remediation, use an authorized sandbox and an appropriate scenario. Show the alert response and candidate ID, then find the same ID in the registry. If it fails the gate, that is still a valid demo of governance. If approval is demonstrated, check the before/after fingerprints and active model.

The most useful code evidence is in the [Drift Lab tests](../tests/test_drift_lab.py), [continuous-monitor and retraining tests](../tests/test_closed_loop.py), [alert routing tests](../tests/test_alerting.py), [shadow fallback tests](../tests/test_shadow_mode.py), and [monitor and insufficient-data tests](../tests/test_monitor.py). The offline benchmark can use known injected fault labels and report true positives, false positives and delay. This is distinct from a single interactive lab run or a field accuracy claim. [Offline benchmark](../src/monitor/benchmark.py)

## 11. Viva cross-questions

| Question | Answer you can give |
| --- | --- |
| How do you prove the lab finds drift rather than reading the selected answer? | Detection receives the arrays, not the mode. The mode is attached to the report afterward. Show No drift and the test that checks the detector interface. |
| Is this drift on real grid data? | The lab is a controlled simulation. Live monitoring here sees real requests to a sandbox API. That does not imply physical grid instrumentation. |
| Why use both PSI and KS? | KS checks the separation of sample distributions. PSI measures how bin proportions moved. Combining them in the lab asks for statistical evidence and a useful effect size. |
| Is the same PSI threshold applied everywhere? | No. Lab per-feature flags require corrected KS and PSI at least `0.10`. The continuous monitor also accepts PSI at least `0.20` by itself. |
| Is `p = 0.003` a 99.7% chance of drift? | No. It is a probability about obtaining a sufficiently extreme statistic under the null assumptions. |
| What does a classifier AUC of `0.80` say? | The classifier separates reference from current rows in this diagnostic. It says nothing directly about the controller’s performance or causality. |
| How can a single shifted feature cause overall drift? | The feature-share rule needs two, but policy impact, data quality, the classifier or Evidently can independently fire. |
| What does a missing Evidently result mean? | That evidence is unavailable. The project detector still has independent signals. Quote the availability field. |
| Why might Evidently disagree? | It can choose a different test and uses its own dataset share threshold. Compare feature results rather than relying on the final color. |
| Why does severity differ from PSI? | Severity is how many rows the injector selects. PSI is the divergence the detector actually finds in the measured column. |
| Is multi-drift order independent? | Not necessarily. Injections are sequential, can overlap and may modify quantities derived from earlier values. |
| Can legitimate dark hours look like a failed solar sensor? | A whole-day zero count could confuse them. The lab checks the excess zero fraction in defined daytime hours, though context and weather still matter. |
| Why can a sensor fault need immediate fallback but drift takes time? | Fallback can act per request on corrupt or stale input. Distribution testing needs a sample window. |
| Does a missing sample imply no drift? | It implies not enough evidence to evaluate. Check traffic, log fields, and scrape configuration. |
| Can passing statistics guarantee no performance loss? | No. They can miss relationship changes, rare failures, or group differences. Measure cost, peak, comfort and EV service. |
| Can a stable result conceal an EV charging problem? | Yes. The optional policy-impact probe is a 10 kWh battery replay. Evaluate EV departure service directly. |
| Is normal summer-versus-winter change a failure? | It can be genuine drift without a failure. Compare a legitimate seasonal reference and examine policy performance before changing the controller. |
| Does marking drift automatically deploy a new model? | Drift can request retraining. A passing candidate still waits for authorized approval and a verified reload. |
| Does a retrained checkpoint prove it handled the new tariff? | No. The worker normally receives context and trains in the simulator. An explicit shifted-tariff evaluation is needed to demonstrate adaptation. |
| What if two drift sources fire? | Several paths can report the same conditions. A process-local lock serializes training, but it is not a distributed incident deduplication service. |
| Why can the timeline show a pending candidate before you retrained? | The lab can look up an existing pending registry entry. Correlate the actual alert response, candidate ID, and timestamps. |
| Why can Grafana be empty while the API is healthy? | It can scrape an idle API, have no event series in the time range, or lack dashboard access. Query `up` and the exact metric from the same target. |
| What experiment would prove the monitor is reliable? | Several severity levels and seeds, clean controls, held-out scenarios, detection delays, false-alarm rates, and checks against policy outcomes. |

### A short spoken answer

> Drift means the data the model sees now has changed relative to a reference. In the lab we know what we changed, but the detector only sees the two windows. It checks individual features, whether a classifier can separate the windows, physical data quality, and the cost impact on a battery replay. We use the results to decide whether to watch, fix the sensor, check compatibility, or request training. A trained candidate still needs measured results, the release gate, and human approval before it can serve.
