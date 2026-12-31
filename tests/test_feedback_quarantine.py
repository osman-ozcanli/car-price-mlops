"""Anyone may send feedback; nothing reaches training or old rows without approval."""
import io
import json

import huggingface_hub
import pandas as pd
import pytest
import requests
from huggingface_hub.errors import EntryNotFoundError

from tests.test_app_predict import hub  # noqa: F401
from tests.test_form import _estimate, app  # noqa: F401
from training import train


@pytest.fixture
def dataset(monkeypatch):
    """In-memory dataset repo that starts with nine old feedback rows."""
    old = io.BytesIO()
    pd.DataFrame({"sellingprice": range(9)}).to_parquet(old)
    files = {"feedback.parquet": old.getvalue()}

    class FakeApi:
        def __init__(self, **_):
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, **_):
            if not isinstance(path_or_fileobj, bytes):
                with open(path_or_fileobj, "rb") as f:
                    path_or_fileobj = f.read()
            files[path_in_repo] = path_or_fileobj

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    return files


def _send(app, times=1):  # noqa: F811
    for _ in range(times):
        _estimate(app)
        next(b for b in app.button if b.label == "Yes, share it").click().run()
        app.button[-1].click().run()
        assert not app.exception and not app.error


def test_old_feedback_survives_when_it_cannot_be_read(app, dataset):  # noqa: F811
    # The fake hub has no feedback.parquet to download: same as a network error.
    before = dataset["feedback.parquet"]
    _send(app)
    assert dataset["feedback.parquet"] == before


def test_every_submission_is_its_own_pending_file(app, dataset):  # noqa: F811
    _send(app, times=3)
    pending = [json.loads(v) for k, v in dataset.items() if k.startswith("pending/")]
    assert len(pending) == 3
    assert {p["model"] for p in pending} == {"altima"}
    assert len({p["session_id"] for p in pending}) == 1  # same visitor, easy to group


def test_visitors_cannot_start_a_training_run(app, dataset, monkeypatch, hub):  # noqa: F811
    calls = []
    monkeypatch.setenv("GITHUB_TOKEN", "dummy")
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(a))
    (hub[0] / "feedback.parquet").write_bytes(dataset["feedback.parquet"])
    _send(app)  # nine old rows + this one = the old trigger point
    assert calls == []


def test_training_reads_only_approved_feedback(monkeypatch, tmp_path):
    approved = tmp_path / "approved.parquet"
    pd.DataFrame({"sellingprice": [1, 2]}).to_parquet(approved)
    asked = []

    def fake_download(repo_id, filename, **_):
        asked.append(filename)
        return str(approved)

    monkeypatch.setattr(train, "hf_hub_download", fake_download)
    assert len(train.load_feedback()) == 2
    assert asked == ["approved.parquet"]


def test_no_approved_feedback_means_no_training(monkeypatch):
    def missing(*_, **__):
        raise EntryNotFoundError("no approved.parquet yet")

    def must_not_run(*_, **__):
        raise AssertionError("trained without approved feedback")

    monkeypatch.setattr(train, "hf_hub_download", missing)
    monkeypatch.setattr(train, "performance_run", must_not_run)
    train.main()


def test_unreachable_dataset_is_an_error_not_an_empty_dataset(monkeypatch):
    def offline(*_, **__):
        raise ConnectionError("offline")

    monkeypatch.setattr(train, "hf_hub_download", offline)
    with pytest.raises(ConnectionError):
        train.load_feedback()
