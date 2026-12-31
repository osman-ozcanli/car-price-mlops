"""Click "Estimate price" in the real app for both A/B arms (no network)."""
import json
import random
from pathlib import Path

import huggingface_hub
import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from category_encoders import TargetEncoder
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, PowerTransformer, StandardScaler
from streamlit.testing.v1 import AppTest

from agents import deploy_agent
from agents.performance_agent import NUM_COLS, ORD_COLS, TGT_COLS
from common.constants import INFLATION_MULTIPLIER
from common.transformers import AddInteractions

APP = Path(__file__).resolve().parent.parent / "app" / "app.py"


def _bundle(tgt_cols, price, pt):
    """Tiny real preprocessor + LightGBM pair whose predictions sit near ``price``."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "age": rng.integers(0, 20, n), "odometer": rng.integers(0, 200_000, n),
        "condition": rng.uniform(1, 5, n),
        **{c: rng.choice(["a", "b"], n) for c in ORD_COLS + tgt_cols},
    })
    y = pt.transform((price + rng.normal(0, 50, n)).reshape(-1, 1)).ravel()
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ORD_COLS),
        ("tgt", TargetEncoder(), tgt_cols),
    ])
    X = pre.fit_transform(AddInteractions().transform(df), y)
    return pre, LGBMRegressor(n_estimators=3, verbose=-1, random_state=0).fit(X, y)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Fake model repo: active pair has 12 features, previous model has 13 (+seller)."""
    pt = PowerTransformer().fit(np.linspace(500, 78_000, 500).reshape(-1, 1))
    pre, model = _bundle(TGT_COLS, 10_000, pt)
    old_pre, old_model = _bundle([*TGT_COLS, "seller"], 30_000, pt)
    for name, obj in {"preprocessor.pkl": pre, "lgbm_tuned.pkl": model,
                      "lgbm_tuned_prev.pkl": old_model, "power_transformer.pkl": pt}.items():
        joblib.dump(obj, tmp_path / name)
    (tmp_path / "car_hierarchy.json").write_text(json.dumps({"Kia": {"Rio": ["LX"]}}))

    def fake_download(repo_id, filename, **_):
        path = tmp_path / filename
        if not path.exists():
            raise FileNotFoundError(filename)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    st.cache_resource.clear()
    st.cache_data.clear()
    yield tmp_path, old_pre
    st.cache_resource.clear()
    st.cache_data.clear()


def _click_estimate(monkeypatch, arm):
    monkeypatch.setattr(random, "choice", lambda _: arm)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    next(b for b in at.button if "Estimate price" in b.label).click().run()
    assert not at.exception, at.exception[0].message
    price = at.session_state["last_prediction"] / INFLATION_MULTIPLIER
    return price, at.session_state["model_version"]


@pytest.mark.parametrize("arm", ["v_current", "v_previous"])
def test_unpaired_previous_model_falls_back_to_current(hub, monkeypatch, arm):
    # State of the live model repo on 2026-12-31: no preprocessor_prev.pkl.
    price, label = _click_estimate(monkeypatch, arm)
    assert price == pytest.approx(10_000, rel=0.1)
    assert label == "v_current"  # feedback must be logged under the model that ran


def test_paired_previous_model_uses_its_own_preprocessor(hub, monkeypatch):
    repo, old_pre = hub
    joblib.dump(old_pre, repo / "preprocessor_prev.pkl")
    price, label = _click_estimate(monkeypatch, "v_previous")
    assert price == pytest.approx(30_000, rel=0.1)
    assert label == "v_previous"


def test_deploy_snapshots_model_and_preprocessor_together(tmp_path, monkeypatch):
    commits = []

    class FakeApi:
        def __init__(self, **_):
            pass

        def create_commit(self, operations, **_):
            commits.append({op.path_in_repo: Path(op.path_or_fileobj).read_text()
                            for op in operations})

        def __getattr__(self, _):
            return lambda **__: None

    def fake_download(repo_id, filename, **_):
        path = tmp_path / filename
        path.write_text(f"live {filename}")
        return str(path)

    monkeypatch.setenv("HF_TOKEN", "dummy")
    monkeypatch.setattr(deploy_agent, "HfApi", FakeApi)
    monkeypatch.setattr(deploy_agent, "hf_hub_download", fake_download)
    assert deploy_agent.run("m", "p", None, None, 1.0, 2.0)[0]
    assert commits == [{"lgbm_tuned_prev.pkl": "live lgbm_tuned.pkl",
                        "preprocessor_prev.pkl": "live preprocessor.pkl"}]
