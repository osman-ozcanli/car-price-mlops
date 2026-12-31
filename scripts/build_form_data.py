"""Build ``common/form_data.json``: everything the form knows beyond the hierarchy.

- ``states``: states that have at least one sale in the training data
- ``cars``: per make/model, the most common trim and the body type (per trim
  when it differs), so the user never has to pick a body
- ``price_bands``: 10%/90% quantiles of actual / predicted price, measured on
  the rows the live model did NOT train on

Usage: ``python scripts/build_form_data.py --n-feedback 10``

``--n-feedback`` is the number of feedback rows the live model was trained with
(``n_feedback`` in deploy_meta.json). It decides which rows were held out, so a
wrong value leaks training rows and makes the range look better than it is.
Re-run after every model deploy.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.constants import INFLATION_MULTIPLIER, MODEL_REPO  # noqa: E402
from common.transformers import AddInteractions  # noqa: E402

BAND_EDGES = [0, 5_000, 10_000, 20_000, 40_000]  # displayed (inflated) dollars


def _top(s: pd.Series) -> str:
    return s.value_counts().index[0]


def build_cars(df: pd.DataFrame) -> dict:
    cars: dict = {}
    for (make, model), g in df.groupby(["make", "model"]):
        body = _top(g["body"])
        by_trim = g.groupby("trim")["body"].agg(_top)
        entry = {"trim": _top(g["trim"]), "body": body}
        if (other := by_trim[by_trim != body].to_dict()):
            entry["body_by_trim"] = other
        cars.setdefault(make, {})[model] = entry
    return cars


def build_price_bands(df: pd.DataFrame, n_feedback: int) -> list[dict]:
    # Ask for the exact live revision: with plain "main", hf_hub_download silently
    # falls back to an old cached model when the request fails (e.g. expired login).
    # The repo is public, so no token is sent.
    sha = HfApi(token=False).model_info(MODEL_REPO).sha

    def fetch(name: str) -> str:
        return hf_hub_download(MODEL_REPO, name, revision=sha, token=False)

    # Pickles come from our own model repo only.
    model, pre, pt = (joblib.load(fetch(f)) for f in
                      ("lgbm_tuned.pkl", "preprocessor.pkl", "power_transformer.pkl"))
    # Same split call as agents/performance_agent.py; feedback rows come last.
    held_out = train_test_split(np.arange(len(df) + n_feedback),
                                test_size=0.1, random_state=42)[1]
    val = df.iloc[held_out[held_out < len(df)]]
    X = pre.transform(AddInteractions().transform(val))
    pred = pt.inverse_transform(model.predict(X).reshape(-1, 1)).ravel()
    actual = val["sellingprice"].to_numpy()

    # The deploy recorded its held-out RMSE. A different number here means a wrong
    # --n-feedback or a wrong model, and the range would be misleading.
    rmse = float(np.sqrt(((pred - actual) ** 2).mean()))
    expected = json.loads(Path(fetch("deploy_meta.json")).read_text())["new_rmse"]
    if abs(rmse - expected) > 1:
        raise SystemExit(f"Held-out RMSE {rmse:,.1f} != deployed {expected:,.1f}; not writing.")

    ratio = actual / pred
    band = np.digitize(pred * INFLATION_MULTIPLIER, BAND_EDGES[1:])
    return [{"from": edge, "low": round(float(lo), 3), "high": round(float(hi), 3)}
            for i, edge in enumerate(BAND_EDGES)
            for lo, hi in [np.quantile(ratio[band == i], [0.1, 0.9])]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-feedback", type=int, required=True)
    args = parser.parse_args()

    df = pd.read_parquet(ROOT / "training" / "original_data.parquet")
    data = {
        # Two letters only: a few raw rows hold a VIN in the state column.
        "states": sorted(s for s in df["state"].unique() if len(s) == 2),
        "price_bands": build_price_bands(df, args.n_feedback),
        "cars": build_cars(df),
    }
    out = ROOT / "common" / "form_data.json"
    out.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n",
                   encoding="utf-8")
    print(f"{out}: {len(data['states'])} states, bands {data['price_bands']}")


if __name__ == "__main__":
    main()
