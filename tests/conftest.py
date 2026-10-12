"""Keep tests away from the real quota counter and prediction log."""
import pytest


@pytest.fixture(autouse=True)
def isolated_files(monkeypatch, tmp_path):
    monkeypatch.setenv("FDP_QUOTA_FILE", str(tmp_path / "quota.json"))
    monkeypatch.setenv("FDP_LOG_FILE", str(tmp_path / "predictions.jsonl"))
    monkeypatch.setenv("AERODATABOX_MONTHLY_UNITS", "100000")
    yield
