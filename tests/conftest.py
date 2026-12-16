import pytest

from benchmarks.market import seed_market
from Config import ApiConfig


@pytest.fixture(scope="session")
def offline_market_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic_market")
    seed_market(directory, 10_000)
    return directory


@pytest.fixture
def offline_market(offline_market_dir, monkeypatch):
    # The strategy and Qt worker open this shared fixture in read-only mode.
    monkeypatch.setattr(ApiConfig, "LOCAL_DATA_SQLITE_DIR", str(offline_market_dir))
    return offline_market_dir
