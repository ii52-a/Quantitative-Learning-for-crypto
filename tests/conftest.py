import sqlite3
from contextlib import closing

import pytest

from quantlab.data.synthetic import synthetic_bars


@pytest.fixture
def offline_market(tmp_path):
    data = synthetic_bars(1000)
    data["open_time"] = data.index.as_unit("ms").asi8
    data["close_time"] = data["close_time"].dt.as_unit("ms").astype("int64")
    with closing(sqlite3.connect(tmp_path / "ETHUSDT_aggerate.db")) as db:
        data.to_sql("kline_30min", db, index=False)
    return tmp_path
