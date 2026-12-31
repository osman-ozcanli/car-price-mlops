"""Streamlit UI for the car price prediction MLOps demo.

This file runs both locally and on a HuggingFace Space. It is mirrored to the
Space by the deploy_app.yml GitHub Actions workflow on every push that touches
this file.

The Space runs each file as ``__main__``. Shared modules (common/) are bundled
alongside via the same workflow.
"""
import json
import os
import random
import sys
import tempfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import HfApi, hf_hub_download

# Ensure ``common`` package is importable when this file runs as a script
# inside an HF Space (where the working directory is /home/user/app).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from common.constants import (  # noqa: E402
    DATASET_REPO,
    GITHUB_OWNER,
    GITHUB_REPO,
    GITHUB_WORKFLOW,
    INFLATION_MULTIPLIER,
    MODEL_REPO,
    PRICE_MAX,
    PRICE_MIN,
    THRESHOLD,
)
from common.form import (  # noqa: E402
    CONDITION_LABELS,
    STATE_NAMES,
    STATES,
    STATES_WITHOUT_DATA,
    body_for,
    default_trim,
    display_name,
    price_range,
    state_label,
    usd,
)
from common.transformers import AddInteractions  # noqa: E402
from common.validation import validate_feedback  # noqa: E402

FEEDBACK_FILE = "feedback.parquet"

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered",
)

# ── Categorical option lists (US market, 2015-era auction taxonomy) ─────────
TRANSMISSIONS = ["automatic", "manual"]
COLORS = ["beige", "black", "blue", "brown", "burgundy", "charcoal",
          "gold", "gray", "green", "lime", "off-white", "orange",
          "pink", "purple", "red", "silver", "turquoise", "white", "yellow"]
INTERIORS = ["beige", "black", "blue", "brown", "burgundy", "gold",
             "gray", "green", "off-white", "orange", "purple", "red",
             "silver", "tan", "white", "yellow"]
# The form opens on the most common car and the most common details in the data.
DEFAULT_MAKE, DEFAULT_MODEL = "nissan", "altima"
DEFAULT_STATE, DEFAULT_COLOR = "fl", "black"
REPO_URL = f"https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}"


def index_of(options: list, value) -> int:
    """Position of ``value`` for a selectbox default, or the first option."""
    return options.index(value) if value in options else 0


# ── Loaders ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_hierarchy():
    path = hf_hub_download(repo_id=MODEL_REPO, filename="car_hierarchy.json")
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def load_models():
    """Download and cache the active and previous models plus preprocessing.

    ``interactions.pkl`` is intentionally not loaded — ``AddInteractions`` is
    stateless, so it is constructed fresh in :func:`predict`. This avoids the
    pickle module-path coupling that previously caused load failures.
    """
    files = ["lgbm_tuned.pkl", "preprocessor.pkl", "power_transformer.pkl"]
    loaded = {}
    for fname in files:
        path = hf_hub_download(repo_id=MODEL_REPO, filename=fname)
        loaded[fname] = joblib.load(path)

    # A model only works with the preprocessor it was trained on, so the previous
    # version is loaded as a pair or not at all. (Pickles: our own repo only.)
    try:
        loaded.update({
            fname: joblib.load(hf_hub_download(repo_id=MODEL_REPO, filename=fname))
            for fname in ("lgbm_tuned_prev.pkl", "preprocessor_prev.pkl")
        })
    except Exception as exc:
        print(f"[app] Previous model pair unavailable, A/B disabled: {exc}")
    return loaded


# ── Inference ────────────────────────────────────────────────────────────────
def predict(input_dict: dict, artifacts: dict, model_version: str = "v_current") -> float:
    df_input = pd.DataFrame([input_dict])
    interact = AddInteractions()
    suffix = "_prev" if model_version == "v_previous" else ""
    preproc = artifacts[f"preprocessor{suffix}.pkl"]
    model = artifacts[f"lgbm_tuned{suffix}.pkl"]
    pt = artifacts["power_transformer.pkl"]

    X_inter = interact.transform(df_input)
    X_proc = preproc.transform(X_inter)
    y_yj = model.predict(X_proc)
    y_pred = pt.inverse_transform(y_yj.reshape(-1, 1)).ravel()
    return float(np.clip(y_pred * INFLATION_MULTIPLIER, 500, None)[0])


# ── Feedback persistence ─────────────────────────────────────────────────────
def save_feedback(row: dict) -> int:
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    try:
        path = hf_hub_download(
            repo_id=DATASET_REPO, filename=FEEDBACK_FILE,
            repo_type="dataset", token=token,
        )
        df_existing = pd.read_parquet(path)
    except Exception:
        df_existing = pd.DataFrame()

    df_new = pd.concat([df_existing, pd.DataFrame([row])], ignore_index=True)
    tmp_path = os.path.join(tempfile.gettempdir(), FEEDBACK_FILE)
    df_new.to_parquet(tmp_path, index=False)
    api.upload_file(
        path_or_fileobj=tmp_path,
        path_in_repo=FEEDBACK_FILE,
        repo_id=DATASET_REPO,
        repo_type="dataset",
        token=token,
    )
    return len(df_new)


def trigger_retraining_workflow() -> None:
    """Fire-and-forget dispatch of the GitHub Actions retraining workflow."""
    import requests
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        return
    url = (f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}"
           f"/actions/workflows/{GITHUB_WORKFLOW}/dispatches")
    requests.post(
        url,
        headers={"Authorization": f"token {token}",
                 "Accept": "application/vnd.github.v3+json"},
        json={"ref": "main"},
        timeout=10,
    )


# ── A/B assignment (per session) ─────────────────────────────────────────────
if "model_version" not in st.session_state:
    st.session_state.model_version = random.choice(["v_current", "v_previous"])


# ── UI ───────────────────────────────────────────────────────────────────────
st.title("🚗 Car Price Predictor")
st.markdown("What is a used car worth in the US? Pick the car and get an estimate in seconds.")

try:
    with st.spinner("Loading model..."):
        artifacts = load_models()
        hierarchy = load_hierarchy()
except Exception as exc:
    st.error(
        "The model is temporarily unavailable. This usually means the "
        "HuggingFace model repo is briefly unreachable — please retry in a "
        "few minutes."
    )
    st.caption(f"Technical detail: `{type(exc).__name__}: {exc}`")
    st.stop()

# No previous pair to test against: log feedback under the model that really ran.
if "preprocessor_prev.pkl" not in artifacts:
    st.session_state.model_version = "v_current"

with st.container(border=True):
    col1, col2 = st.columns(2)
    with col1:
        makes = sorted(hierarchy)
        make = st.selectbox("Make", makes, index=index_of(makes, DEFAULT_MAKE),
                            format_func=display_name)
        models = sorted(hierarchy[make])
        model_name = st.selectbox("Model", models, index=index_of(models, DEFAULT_MODEL),
                                  format_func=display_name)
        trims = hierarchy[make][model_name] or ["unknown"]
        trim = st.selectbox("Trim", trims,
                            index=index_of(trims, default_trim(make, model_name)),
                            format_func=display_name,
                            help="The equipment version of the car. If you are not sure, "
                                 "keep the default: it is the most common one.")
    with col2:
        age = st.number_input("Age (years)", min_value=0, max_value=30, value=5, step=1)
        odometer = st.number_input("Mileage (miles)", min_value=0, max_value=300_000,
                                   value=50_000, step=5_000)
        condition = st.select_slider("Condition", options=list(CONDITION_LABELS), value=3,
                                     format_func=CONDITION_LABELS.get)

    # Body type is known from the car, so nobody has to answer it.
    body = body_for(make, model_name, trim)

    with st.expander("More details (optional)"):
        col3, col4 = st.columns(2)
        with col3:
            state = st.selectbox("State", STATES, index=index_of(STATES, DEFAULT_STATE),
                                 format_func=state_label)
            transmission = st.selectbox("Transmission", TRANSMISSIONS,
                                        format_func=str.capitalize)
        with col4:
            color = st.selectbox("Exterior color", COLORS,
                                 index=index_of(COLORS, DEFAULT_COLOR),
                                 format_func=str.capitalize)
            interior = st.selectbox("Interior color", INTERIORS,
                                    index=index_of(INTERIORS, DEFAULT_COLOR),
                                    format_func=str.capitalize)
        body_text = "not recorded in the data" if body == "Unknown" else body
        st.caption(f"Body type: **{body_text}** (set automatically from the car). "
                   f"{len(STATES_WITHOUT_DATA)} of the {len(STATES)} states (including DC) have "
                   "no sales in our data; they are marked and use the national average.")
        if state in STATES_WITHOUT_DATA:
            st.warning(f"We have no sales from {STATE_NAMES[state]}. "
                       "The estimate uses the national average instead.")

    clicked = st.button("Estimate price", use_container_width=True, type="primary")

if clicked:
    input_dict = {
        "make": make, "model": model_name, "trim": trim,
        "body": body, "transmission": transmission, "state": state,
        "color": color, "interior": interior,
        "age": int(age), "odometer": int(odometer), "condition": float(condition),
        # ``seller`` is dropped by the current preprocessor (remainder='drop');
        # we still provide a placeholder for backwards compatibility with any
        # legacy artifact that references the column.
        "seller": "unknown",
    }
    price = predict(input_dict, artifacts, st.session_state.model_version)
    st.session_state["last_prediction"] = price
    st.session_state["last_input"] = input_dict
    st.session_state["feedback_given"] = False
    st.session_state["show_feedback_form"] = False

if "last_prediction" in st.session_state and not st.session_state.get("feedback_given", True):
    pred = st.session_state["last_prediction"]
    car = st.session_state["last_input"]
    low, high = price_range(pred)
    with st.container(border=True):
        # Name the car: the result stays on screen while the form is edited.
        st.metric(f"{display_name(car['make'])} {display_name(car['model'])} "
                  f"{display_name(car['trim'])} · {car['age']} years · "
                  f"{car['odometer']:,} miles", f"${pred:,.0f}")
        st.markdown(f"Likely between **{usd(low)}** and **{usd(high)}**")
        st.caption("About 8 in 10 cars the model had never seen sold inside this range. "
                   "It does not cover the uncertainty of the inflation adjustment.")
        st.markdown("Do you know the real sale price?")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Yes, share it", use_container_width=True):
                st.session_state["show_feedback_form"] = True
        with col_b:
            if st.button("No", use_container_width=True):
                st.session_state["feedback_given"] = True
                st.session_state["show_feedback_form"] = False
                st.info("No problem, thanks for trying it.")

if st.session_state.get("show_feedback_form") and not st.session_state.get("feedback_given", False):
    with st.form("feedback_form"):
        real_price = st.number_input(
            "Actual sale price (US dollars)", min_value=PRICE_MIN, max_value=PRICE_MAX,
            # Displayed estimates can exceed PRICE_MAX because of the inflation factor.
            value=min(int(st.session_state["last_prediction"]), PRICE_MAX), step=100,
        )
        submitted = st.form_submit_button("Submit")

        if submitted:
            result = validate_feedback(
                price=real_price,
                odometer=st.session_state["last_input"]["odometer"],
                predicted=st.session_state.get("last_prediction"),
            )
            if not result.accepted:
                reason = result.reason_message.replace("$", "\\$")
                st.error(f"Feedback rejected ({result.layer}/{result.reason_code}): {reason}")
            else:
                row = {
                    **st.session_state["last_input"],
                    "sellingprice": real_price,
                    # model_version is recorded for downstream A/B analysis but
                    # not surfaced to the user — keeps internal state private.
                    "model_version": st.session_state["model_version"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    # Layer 2.5: soft market-range flag. Does not reject but
                    # marks rows outside median±3σ for optional filtering at retraining.
                    "flagged": result.flagged,
                    "flag_reason": result.flag_reason,
                }
                try:
                    total_new = save_feedback(row)
                    st.success("Thanks! Your feedback was recorded.")
                    st.session_state["feedback_given"] = True
                    st.session_state["show_feedback_form"] = False
                    # Trigger retraining silently every THRESHOLD-th feedback.
                    # No user-facing message — internal pipeline state must not
                    # leak into the UI.
                    if total_new >= THRESHOLD and total_new % THRESHOLD == 0:
                        trigger_retraining_workflow()
                except Exception as e:
                    st.error(f"Failed to save feedback: {e}")

st.caption(f"Learned from 552,941 US auction sales from 2015, raised by "
           f"{INFLATION_MULTIPLIER - 1:.0%} for general inflation. A demo, not a valuation. "
           f"[Assumptions and known limits]({REPO_URL}#known-limitations)")
