# car-price-mlops

🚗 **End-to-end MLOps pipeline for US used-car price prediction.** Trained on
552,941 auction records from 2015, with a feedback loop that can retrain and
redeploy the model. It is a demo and says openly where it falls short:
see [assumptions](#assumptions-we-build-on) and [known limitations](#known-limitations).

[![CI](https://github.com/Osman-Ozcanli/car-price-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Osman-Ozcanli/car-price-mlops/actions/workflows/ci.yml)

---

## Live demo

👉 **[HuggingFace Space](https://huggingface.co/spaces/Osman-Ozcanli/car_price_prediction_space)**

Six questions (make, model, trim, age, mileage, condition) give a price and a
measured price range. State, colors and transmission are optional. If you know
the real sale price, you can submit it. A person approves every price before the
model can learn from it.

---

## Architecture

```mermaid
flowchart TD
    User([User]) -->|specs| App[Streamlit App<br/>HF Space]
    App -->|prediction| User
    User -->|actual price| Validator[3-layer validator<br/>schema · ratio · meta]
    Validator -->|accept| Pending[(HF Dataset<br/>pending/)]
    Pending -->|a person approves| Dataset[(HF Dataset<br/>approved.parquet)]
    Validator -->|reject| User

    Dataset -->|weekly cron| GHA[GitHub Actions<br/>retrain.yml]
    GHA --> A1[Agent 1<br/>Data Quality]
    A1 --> Drift[Drift detection<br/>KS-test, log-only]
    Drift --> A2[Agent 2<br/>Train + RMSE compare]
    A2 -->|better?| A3[Agent 3<br/>Deploy gate]
    A3 -->|yes| HFModel[(HF Model Hub<br/>versioned tag)]
    A3 -->|no| Skip[Keep current model]
    HFModel -->|restart_space| App
```

---

## Assumptions we build on

These are choices, not facts. We state them so you can disagree with them.

| Assumption | Why, and what it costs |
|---|---|
| **Old prices can be moved to today with general inflation.** The model learned 2015 auction prices; the app multiplies its output by **1.38**. | US consumer prices ([CPI-U](https://fred.stlouisfed.org/series/CPIAUCNS)) rose about 1.36× from 2015 to 2025 and 1.41× to 2026 (January–November average). Used-car prices alone ([CPI, used cars and trucks](https://fred.stlouisfed.org/series/CUUR0000SETA02)) rose only about 1.26× and 1.23×, so **our estimates may run roughly 10% high**. We have no current sales data to check this. |
| **One multiplier fits every car.** | Simple and transparent, but a pickup and a small sedan did not change price at the same rate. |
| **Auction price stands for market price.** | The data is wholesale auctions. Dealer retail prices are usually higher. |
| **Body type follows from the car.** The form fills it in from make, model and trim. | Correct for 96% of the training rows, and one question fewer for the user. |

## Known limitations

**Data**
- All sales are from 2015. Newer models, today's EV market and the price jump after 2020 are missing.
- **18 of the 51 states (including DC) have no sales in the data**: AK, AR, CT, DC, DE, IA, ID, KS, KY, ME, MT, ND, NH, RI, SD, VT, WV, WY. The app marks them and uses the national average.
- Pickups are in the data (the Ford F-150 is one of its most common models), but their body type was recorded as `Unknown`.

**Price range**
- The range shown held the real price for about 80% of cars the model had not seen (55,295 held-out rows, 2015 dollars). It does not include the uncertainty of the 1.38 multiplier.

**Retraining loop: open problems, not fixed yet**
- **The deploy gate favours the current model.** The validation split changes whenever feedback is added, so the current model gets scored on rows it was trained on. The same model scores $1,738 on its own held-out rows and $1,580 on a later split.
- **Feedback is in today's dollars, the training data in 2015 dollars.** They are mixed without conversion. The effect is small today (30 rows among 552,971).
- **The validator can block useful corrections.** If the model says $18K and the car really sold for $45K, the feedback is rejected.
- **`scripts/rollback.py` must not be used yet.** It restores the old model without its preprocessor, which breaks predictions.
- **`scripts/ab_report.py`** has the same mismatch for the previous model.
- A/B testing is paused until the next deploy stores a complete previous version.
- Drift is measured and logged, but nothing acts on it.

## Mistakes we made, and what we changed

| What happened | What we learned |
|---|---|
| From the 30 April 2026 release until 31 December, about half of the sessions crashed on "Estimate price". The previous model was run with the new model's preprocessor (12 features instead of 13). | A model and its preprocessor are one unit. They are now saved and loaded as a pair, and a test clicks the real button for both A/B arms. |
| Publishing that fix took the demo down for about 15 minutes: the Space's requirements were not pinned, and a new `pyarrow` needed a newer NumPy. | Every version is pinned, the file lives in this repo, and a test refuses unpinned packages. |
| The daily ping said the Space was healthy the whole time. | "The page responds" is not "the product works". |
| The weekly retraining did not run between 5 July and 27 December 2026, most likely because GitHub pauses schedules in repos without recent activity. | Check that a schedule really runs, not only that it is configured. |
| One failed read while saving feedback could have replaced all earlier feedback with a single row, and ten submissions from anyone could start a training run. | Visitors can only add files. A person approves, and only then the model may learn. |
| This README claimed version tags, a public dataset and other things that were not true. | Documentation is checked against the running system. |

---

## Why this is more than a notebook

Most "MLOps" portfolio projects stop at "train model + Streamlit demo." This
one closes the loop:

- **Feedback → validation → dataset:** every user submission is checked by a
  three-layer deterministic guard ([`common/validation.py`](common/validation.py)).
  Clearly wrong prices are stopped at the door.
- **Quarantine:** what passes is stored as a separate file under `pending/`.
  Training reads only approved feedback, so nobody can poison the model by
  sending many plausible but false prices.
- **Weekly cron:** retraining is set up to run every Sunday. Visitors cannot start it.
- **Deploy gate:** a new model is published only if its RMSE beats the current
  model's on the same validation slice (with the bias described above).
- **Previous version kept:** every deploy saves the outgoing model together with
  its preprocessor (`*_prev.pkl`) for A/B testing.
- **Keep-alive cron:** a daily ping prevents the free-tier Space from
  cold-starting in front of users.

---

## Model

| Field | Value |
|---|---|
| Algorithm | LightGBM (Optuna-tuned, 50 trials) |
| Target | Used-car selling price ($500–$78,000) |
| Error on 55,295 held-out sales | RMSE $1,738 · MAE $1,067 · R² 0.965 (2015 dollars, live model v20260428) |
| Inflation adjustment | ×1.38, applied only to the displayed price ([why](#assumptions-we-build-on)) |
| Numeric features | `age`, `odometer`, `condition`, `age_x_odo` |
| Ordinal features | `body`, `transmission`, `color`, `interior` |
| Target-encoded features | `make`, `model`, `trim`, `state` |
| Target transform | Yeo-Johnson (inverted at predict time) |

The validation rows come from a random split of the same 2015 data, so these
numbers say nothing about how well the model fits today's market.

---

## Repo layout

```
car-price-mlops/
├── app/                # Streamlit UI
├── common/             # Shared package: transformers, constants, validation, form data
├── training/           # train.py orchestrator, drift.py, original_data.parquet
├── agents/             # data_quality, performance, deploy
├── tests/              # pytest: app (real clicks), form, validation, transformers
├── hf_assets/          # README files and pinned requirements for HuggingFace
├── scripts/            # publish, form data, A/B report, rollback
├── .github/workflows/  # retrain, deploy_app, keepalive, ci
├── pyproject.toml      # ruff + pytest config
├── requirements.txt
├── CLAUDE.md           # notes for the AI coding assistant
└── README.md
```

---

## Run locally

```bash
git clone https://github.com/Osman-Ozcanli/car-price-mlops.git
cd car-price-mlops
pip install -r requirements.txt
streamlit run app/app.py
```

The app downloads model artifacts from the HF Model repo on first run; no
local training data needed.

### Run tests

```bash
pip install pytest ruff
pytest -q
ruff check . --extend-select=I --ignore=E501
```

### Trigger retraining manually

```bash
gh workflow run retrain.yml
```

(Or via the GitHub UI: Actions → Retrain Pipeline → Run workflow.)

---

## Retraining triggers

| Trigger | When | Mechanism |
|---|---|---|
| Weekly | Sunday 02:00 UTC (did not run July–December 2026, see above) | `retrain.yml` cron |
| Manual | On demand | `gh workflow run retrain.yml` or UI |

---

## Agents

| Agent | Role | On failure |
|---|---|---|
| Data quality | Null + outlier + range check on the feedback batch | Pipeline stops, no retrain |
| Performance | Train candidate, RMSE-compare to active model on shared validation slice | Deploy cancelled |
| Deploy | Save previous model + preprocessor, publish new artifacts, restart Space | Logs error |

The first migration after a schema change is the only case where the legacy
bundle cannot be evaluated — the new model deploys by default in that scenario.

---

## Safety rules

- New model only deployed if `new_rmse < old_rmse` (or first-migration default deploy).
- `original_data.parquet` is never modified.
- Feedback validated by three layers ([`common/validation.py`](common/validation.py))
  before reaching the dataset.
- Drift detection (KS-test, p<0.05) runs each retrain and logs to the run log.
- Every deploy records its version and RMSE in `deploy_meta.json`. Version tags are
  coded too, but the live model (v20260428) has none.

---

## HuggingFace resources

| Resource | Repo |
|---|---|
| Model | `Osman-Ozcanli/car_price_prediction` |
| Feedback dataset (private) | `Osman-Ozcanli/car_price_prediction_feedback` |
| Space | `Osman-Ozcanli/car_price_prediction_space` |

---

## Tech stack

| Need | Tool |
|---|---|
| UI | Streamlit |
| Model | LightGBM |
| Hyperparameter tuning | Optuna |
| Model registry | HuggingFace Model Hub |
| Data storage | HuggingFace Datasets (Parquet) |
| Drift detection | scipy (`ks_2samp`) |
| Scheduler | GitHub Actions |
| Versioning | HF model repo history + per-deploy `deploy_meta.json` |
| Lint / test | ruff + pytest |

---

## Required secrets

**GitHub Secrets** (used by retrain.yml, deploy_app.yml, keepalive.yml):
```
HF_TOKEN       HuggingFace write token (model + dataset + space)
HF_USERNAME    Osman-Ozcanli
```

**HuggingFace Space Secrets** (used by app.py at runtime):
```
HF_TOKEN       Write the feedback dataset
```
