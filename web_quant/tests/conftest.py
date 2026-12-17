import pytest


@pytest.fixture(autouse=True)
def isolated_web_data(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("QUANTLAB_AUDIT_DIR", str(tmp_path / "audit"))
