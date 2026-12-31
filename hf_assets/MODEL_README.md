---
license: mit
language:
  - en
tags:
  - tabular-regression
  - lightgbm
  - mlops
  - automotive
  - feedback-loop
library_name: scikit-learn
pipeline_tag: tabular-regression
---

# Car Price Prediction (US Used-Car Auction)

LightGBM regression model that estimates the sale price of a used vehicle
from a small set of attributes. Part of the
[`car-price-mlops`](https://github.com/Osman-Ozcanli/car-price-mlops) pipeline, which can
retrain it from validated user feedback. The live version is v20260428.

## Intended use

- Rough estimation of fair market value for a US used vehicle.
- Demonstration of an end-to-end MLOps loop (feedback → validation →
  retraining → conditional deploy) — the model is the artifact, the system
  around it is the point.

**Not intended for:** legally binding valuations, insurance settlements, or
markets outside the United States.

## Inference pipeline (frozen)

```
input_dict → AddInteractions (age * odometer)
           → preprocessor (StandardScaler + OrdinalEncoder + TargetEncoder)
           → LightGBM model
           → PowerTransformer.inverse_transform (Yeo-Johnson)
           → clip(500, None)
           → × 1.38 general inflation (2015 → today)
           → estimated price
```

## Features

| Group | Columns | Encoding |
|---|---|---|
| Numeric | `age`, `odometer`, `condition`, `age_x_odo` | StandardScaler |
| Ordinal | `body`, `transmission`, `color`, `interior` | OrdinalEncoder (unknown → -1) |
| Target-encoded | `make`, `model`, `trim`, `state` | TargetEncoder (global-mean fallback) |

`age_x_odo = age × odometer` is added at runtime by the `AddInteractions`
transformer. `seller` is intentionally absent — it was dropped after evidence
that the production app could not reliably populate it.

## Artifacts in this repo

| File | Purpose |
|---|---|
| `lgbm_tuned.pkl` | Active LightGBM model |
| `lgbm_tuned_prev.pkl` | Previous model. Needs its own preprocessor (13 features, including `seller`), so do not combine it with `preprocessor.pkl` |
| `preprocessor_prev.pkl` | Preprocessor of the previous model. Added by the next deploy; not present yet |
| `preprocessor.pkl` | ColumnTransformer (num + ord + tgt) |
| `power_transformer.pkl` | Yeo-Johnson PowerTransformer for the target |
| `car_hierarchy.json` | make → model → trim taxonomy used by the UI |
| `deploy_meta.json` | Last deploy metadata (version tag, RMSEs, timestamp) |

`AddInteractions` is **stateless** and is constructed at inference time —
it is not pickled or downloaded.

## Training data

- 552,941 US used-car auction records (2015 vintage, public Kaggle dataset).
- 90/10 random train/validation split. The split changes when feedback rows are
  added, which currently favours the active model when a candidate is compared to it.

## Performance

- On 55,295 held-out sales, in 2015 dollars: RMSE **$1,738**, MAE **$1,067**,
  R² **0.965**. This says nothing about how well the model fits today's market.
- The ×1.38 is applied to the displayed price only, never during training. It follows
  general US inflation (CPI-U: about 1.36× from 2015 to 2025). Used-car prices rose
  less (about 1.26×), so displayed prices may run roughly 10% high.

## Best hyperparameters

```json
{
  "learning_rate": 0.01279,
  "num_leaves": 265,
  "min_child_samples": 15,
  "subsample": 0.671,
  "colsample_bytree": 0.700,
  "reg_alpha": 0.000455,
  "reg_lambda": 0.000275,
  "n_estimators": 3298
}
```

Tuned with Optuna over 50 trials.

## Limitations

- Trained on 2015-era data; market structure (EV mix, post-pandemic supply
  shocks) is partially captured by the inflation multiplier but not learned.
- 18 of the 51 states (including DC) have no sales in the data and fall back to the
  global mean: AK, AR, CT, DC, DE, IA, ID, KS, KY, ME, MT, ND, NH, RI, SD, VT, WV, WY.
- Pickups are in the data (the Ford F-150 is one of its most common models), but
  their body type was recorded as `Unknown`.
- The full list of assumptions, open problems and past mistakes is in the
  [project README](https://github.com/Osman-Ozcanli/car-price-mlops#known-limitations).

## Versioning and rollback

`deploy_meta.json` holds the version and error of the live model, and the commit
history of this repo holds every earlier one. There are no version tags yet.
Automatic rollback is not safe yet: see the project README.

## License

MIT. The training data is from a public Kaggle dataset; check the original
source for any attribution requirements before commercial use.
