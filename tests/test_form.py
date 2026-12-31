"""The form as a visitor sees it, plus the helpers and the publish script behind it."""
import json
import re
from pathlib import Path

import huggingface_hub
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from common import form
from scripts import push_app_to_space
from tests.test_app_predict import APP, hub  # noqa: F401

CARS = {"ford": {"f-150": ["xlt"]}, "kia": {"rio": ["lx"]},
        "nissan": {"altima": ["2.5", "2.5 s"], "cube": ["1.8"]}}


@pytest.fixture
def app(hub):  # noqa: F811
    (hub[0] / "car_hierarchy.json").write_text(json.dumps(CARS))
    return AppTest.from_file(str(APP), default_timeout=30).run()


def _select(at, label):
    return next(s for s in at.selectbox if s.label == label)


def _estimate(at):
    next(b for b in at.button if b.label == "Estimate price").click().run()
    assert not at.exception, at.exception[0].message
    return at.session_state["last_input"]


def test_opens_on_a_well_known_car(app):
    assert not app.exception
    sent = _estimate(app)
    assert (sent["make"], sent["model"], sent["trim"]) == ("nissan", "altima", "2.5 s")
    assert sent["body"] == "Sedan"


def test_condition_is_whole_numbers_one_to_five(app):
    slider = app.select_slider[0]
    assert slider.options == list(form.CONDITION_LABELS.values())
    slider.set_value(4).run()
    assert _estimate(app)["condition"] == 4.0


def test_body_is_never_asked_and_follows_the_car(app):
    assert "Body type" not in [s.label for s in app.selectbox]
    _select(app, "Make").select("ford").run()
    # Every F-150 row in the training data has body "Unknown".
    assert _estimate(app)["body"] == "Unknown"


def test_states_without_data_are_marked_and_explained(app):
    state = _select(app, "State")
    assert sum("(no data)" in o for o in state.options) == 18
    assert len(state.options) == 51
    assert not app.warning
    state.select("ak").run()
    assert "Alaska" in app.warning[0].value


def test_dollar_signs_never_turn_into_latex(app):
    _estimate(app)
    next(b for b in app.button if b.label == "Yes, share it").click().run()
    app.number_input[-1].set_value(78_000).run()
    app.button[-1].click().run()
    assert app.error, "far-off price should be rejected"
    texts = [e.value for kind in (app.caption, app.markdown, app.error, app.info) for e in kind]
    assert any("\\$" in t for t in texts)
    assert not [t for t in texts if re.search(r"(?<!\\)\$", t)]


def test_feedback_form_opens_for_estimates_above_the_price_cap(app):
    _estimate(app)
    app.session_state["last_prediction"] = 100_000.0
    next(b for b in app.button if b.label == "Yes, share it").click().run()
    assert not app.exception, app.exception[0].message


def test_accepted_feedback_is_saved_with_the_car_on_screen(app, monkeypatch):
    saved = []

    class FakeApi:
        def __init__(self, **_):
            pass

        def upload_file(self, path_or_fileobj, **_):
            saved.append(pd.read_parquet(path_or_fileobj))

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    _estimate(app)
    next(b for b in app.button if b.label == "Yes, share it").click().run()
    app.button[-1].click().run()  # submit the suggested price unchanged
    assert not app.exception and not app.error
    row = saved[0].iloc[0]
    assert (row["model"], row["body"], row["condition"]) == ("altima", "Sedan", 3.0)
    assert row["sellingprice"] == int(app.session_state["last_prediction"])


@pytest.mark.parametrize("raw, shown", [
    ("bmw", "BMW"), ("mercedes-benz", "Mercedes-Benz"), ("land rover", "Land Rover"),
    ("altima", "Altima"), ("f-150", "F-150"), ("cl", "CL"), ("2.5 s", "2.5 S"),
    ("328i", "328i"), ("mazda3", "Mazda3"), ("santa fe", "Santa Fe"), ("cr-v", "CR-V"),
])
def test_display_names(raw, shown):
    assert form.display_name(raw) == shown


def test_price_range_contains_the_estimate_and_is_wider_for_cheap_cars():
    def width(price):
        low, high = form.price_range(price)
        assert low < price < high
        return (high - low) / price

    assert width(3_000) > width(15_000) > width(30_000)


def test_publish_sends_everything_the_app_needs_in_one_commit(monkeypatch):
    commits = []

    class FakeApi:
        def __init__(self, **_):
            pass

        def create_commit(self, operations, **_):
            commits.append({op.path_in_repo: Path(op.path_or_fileobj) for op in operations})

    monkeypatch.setenv("HF_TOKEN", "dummy")
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(push_app_to_space, "HfApi", FakeApi)
    push_app_to_space.main()
    assert len(commits) == 1
    files = commits[0]
    assert {"app.py", "README.md", "requirements.txt", ".streamlit/config.toml",
            "common/form.py", "common/form_data.json", "common/__init__.py"} <= set(files)
    assert all(p.is_file() for p in files.values())
    pins = [ln for ln in files["requirements.txt"].read_text().splitlines()
            if ln and not ln.startswith("#")]
    assert all("==" in ln for ln in pins), "an unpinned package broke the Space on 2026-12-31"
