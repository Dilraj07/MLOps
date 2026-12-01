# Work Status: Done and Left

*Energy RL Controller (MLPOS), as of 1 Dec 2026.*
*Details: `PROJECT_STATUS_REVIEW.md` (what was broken) and `MODEL_PROGRESS_REPORT.md` (model results).*

---

## Done

### Model and evaluation
| Item | Where | Commit |
|---|---|---|
| KPI evaluator now measures real cost, peak, comfort and unserved energy against an uncontrolled reference (it used to give every model 0.40 / 0.50 / PASS) | `src/training/train_generalist_runner.py` | `a99a079` |
| Water heater physics fixed (heat loss was about 1000× too large) | `src/envs/custom_assets.py` | `a99a079` |
| Thermal storage reward: chiller must meet cooling demand | `src/envs/custom_assets.py` | `a99a079` |
| Battery reward: peak penalty above 4 kW, no credit for exports | `src/envs/custom_assets.py` | `a99a079` |
| v3 generalist trained: 200k steps, 5 seeds. Cost **0.850 ± 0.032**, zero unserved EV energy, 3/5 seeds pass the gate | `models/generalist_v3_s*_eval.json` | `a99a079` |
| **`generalist_v3_s44` promoted to Production** (cost 0.834, peak 1.030, zero violations) | `models/registry_state.json` | `0dfa760` |
| v3 models registered in W&B (Forge); `generalist_v3_s44` carries the `production` alias | W&B `dilraj07-r-v-c-e/energy-rl-controller` | teammate |

### Governance and safety
| Item | Where | Commit |
|---|---|---|
| Drift retraining no longer invents KPIs or promotes on its own; candidates are staged and a person approves via `POST /registry/approve` | `src/serving/api.py`, `src/registry/gate.py` | `a99a079` |
| Serving safety projection, monitoring and environment-space hardening | several | `20ee641` (teammate) |

### Dashboard (`http://localhost:8000/sim`)
| Chapter | Status | Commit |
|---|---|---|
| 01 Pipeline: 3 phases, 13 steps, live values from repo and API | Live | `5ec7b15` |
| 02 24-hour replay · 03 Transfer and safety probes · 04 Feeder | Live | `6616522` |
| 05 Drift lab: 6 injectable modes incl. no drift, KS + PSI + classifier + data quality + policy impact, Evidently cross-check and HTML report, recommended action | Live | `153964b`, `15893a8` |
| 06 Versions and gates (all seeds, measured scores) | Live | `6616522` |
| Switch / roll back Production from the dashboard, gate re-checked, before/after proof from the model in memory (`/serving/fingerprint`), every change recorded | Live | this commit |
| 07 Governance (risk tier, 8 policies, each marked in place or planned) | Draft | `6616522` |
| Design: QuestionCraft layout (MIT, credited) with our own colours and fonts | Done | `6616522` |

### CI/CD and tooling
| Item | Where | Commit |
|---|---|---|
| CI: tests, lint, container smoke test; CityLearn data pinned to v3.0.2 (fixed 3 failing tests) | `.github/workflows/ci.yml`, `scripts/fetch_data.py` | `9dc720a` |
| Prefect fallback gives tasks `.fn`, so tests pass with or without Prefect | `src/pipeline/*.py` | `7ee76b7` |
| Pipeline chapter: each tool step has proof links (live dashboards, API, Grafana, W&B, Prefect, Actions) and its code files on GitHub | `src/serving/demo.py` | `15893a8` |
| Grafana row "Drift Lab" (verdict, injected mode, PSI, drift share vs Evidently, policy cost, flagged features) | `monitoring/grafana/dashboards/energy_controller.json` | `153964b` |
| **CD: after CI passes, downloads the Production model from W&B, verifies the container serves it and the dashboard, publishes to GHCR** (`controller-api:production`) | `.github/workflows/ci.yml` (job `deliver`), `Dockerfile` | `0edab6c`, `3eef1a1`, merged into one workflow later |
| Python 3.11 environment with the full pinned stack (`.venv`, see AGENTS.md §2.2) | local | – |
| Tests: **129 passing** | `tests/` | – |

---

## Left

### Before the presentation
| # | Task | Notes |
|---|---|---|
| 1 | Remove invalid numbers from `PRESENTATION_CHEATSHEET.md` | It still quotes "cost ratio 0.40", which came from the broken evaluator |
| 2 | Do not present `reports/experiments/` (E1–E5) | None of them test a trained model (heuristics or fixed formulas) |

### Next builds (dashboard chapters still marked "not built yet")
| # | Task | What it needs |
|---|---|---|
| 3 | **Sync rollbacks to W&B** | Move the `production` alias in W&B and log a `model-rollback` run with the before/after evidence on every switch; needs this machine logged in to Forge |
| 4 | **Audit trail** (chapter 08) | Append-only, hash-chained log of promotions, rollbacks, gate decisions and drift alarms, with a verify step |
| 5 | **Sign-in and roles** | Promote and rollback recorded under the signed-in user |
| 6 | **Governance backend** | RACI, official sources for each policy (verify exact clauses), fairness check per building and asset type |
| 7 | **Versions page extras** | No-regression gate vs Production, model cards |
| 8 | End-to-end demo script in CI | drift → retrain → gate → rollback, run on every push |

### Model
| # | Task | Notes |
|---|---|---|
| 9 | Water heater heats in bursts (its peak is about 2.7× the thermostat's); caused 2 of the 5 seeds to fail the gate | Needs a peak term in its reward (needs approval, AGENTS.md §8.2) |
| 10 | EV charging is only partly price-aware ($4.22 vs $2.59 for the rule-based controller) | More training or reward shaping |
| 11 | H1 across families not tested: a real leave-one-family-out run | Train 4 generalists, each holding out one family |
| 12 | H2 (few-shot) and H3 (compatibility predicts transfer) not tested | Rebuild E2–E5 on trained models |

### Deployment and clean-up
| # | Task | Notes |
|---|---|---|
| 13 | Public demo URL | Deploy the GHCR image to a Hugging Face Space (needs an HF account and token) |
| 14 | GHCR package visibility | Private by default; make it public if teammates should pull without logging in |
| 15 | Old registry history | 49 of 53 entries carry fake KPIs and 15 are identical copies; mark or archive them |
| 16 | Smaller issues from the code review | Observation sizes differ across code paths (51 / 79 / 88 / 14), `GeneralistTrainer` uses only the first scenario, finetuner learning rate not applied, compatibility distance not normalised, Prometheus `reason` label unbounded, CI still uses `\|\| true` for dependency installs and data validation |
