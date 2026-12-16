import sqlite3
from pathlib import Path

from Config import ApiConfig
from Data.consolidate_database import consolidate
from Data.database import DatabaseConfig, KlineRepository


def test_merge_preserves_existing_bars_and_legacy_writes(tmp_path):
    source = tmp_path / "source.db"
    target = tmp_path / "target.db"
    with sqlite3.connect(source) as conn:
        conn.execute("""CREATE TABLE kline (
            timestamp INTEGER PRIMARY KEY,open REAL,high REAL,low REAL,close REAL,
            volume REAL,close_time INTEGER,quote_asset_volume REAL,number_of_trades INTEGER,
            taker_buy_base_asset_volume REAL,taker_buy_quote_asset_volume REAL)""")
        conn.executemany("INSERT INTO kline VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
            (60000, 1, 3, 1, 2, 5, 119999, 10, 2, 2, 4),
            (120000, 2, 4, 1, 3, 6, 179999, 18, 3, 3, 9)])
    with sqlite3.connect(target) as conn:
        for table in ("kline_1min", "kline_15min"):
            conn.execute(KlineRepository.TABLE_SCHEMA.format(table_name=table))
        conn.execute("INSERT INTO kline_1min VALUES (60000,1,4,1,3,5,119999,10,2,2,4)")
        conn.execute("INSERT INTO kline_15min VALUES (0,1,4,1,3,5,899999,10,2,2,4)")
    report = consolidate(source, target, tmp_path / "backups")
    assert report["inserted"] == 1
    assert report["integrity"] == "ok"
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT close FROM kline_1min WHERE timestamp=60000").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM kline_15min").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM kline").fetchone()[0] == 2
        conn.execute("INSERT OR REPLACE INTO kline VALUES (180000,3,4,2,3,5,239999,10,2,2,4)")
        assert conn.execute("SELECT COUNT(*) FROM kline_1min").fetchone()[0] == 3
    with sqlite3.connect(tmp_path / "backups" / "canonical_before.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM kline_1min").fetchone()[0] == 1
    with sqlite3.connect(source) as conn:
        assert conn.execute("SELECT COUNT(*) FROM kline").fetchone()[0] == 2


def test_default_database_location_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    expected = Path(ApiConfig.PROJECT_ROOT) / "LocalData"
    monkeypatch.chdir(tmp_path)
    assert DatabaseConfig().base_dir == expected
    assert Path(ApiConfig.LOCAL_DATA_SQLITE_DIR) == expected
