"""Read and write the canonical SQLite layout used by legacy presets."""

import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from Config import ApiConfig


@dataclass
class DatabaseConfig:
    base_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("QUANTLAB_LEGACY_DATA") or ApiConfig.LOCAL_DATA_SQLITE_DIR
        )
    )


class KlineRepository:
    TABLE_SCHEMA = """CREATE TABLE IF NOT EXISTS {table_name} (
        timestamp INTEGER PRIMARY KEY,open REAL NOT NULL,high REAL NOT NULL,low REAL NOT NULL,
        close REAL NOT NULL,volume REAL NOT NULL,close_time INTEGER,quote_volume REAL,
        trades INTEGER,taker_buy_base REAL,taker_buy_quote REAL)"""
    INDEX_SCHEMA = (
        "CREATE INDEX IF NOT EXISTS idx_{table_name}_timestamp ON {table_name}(timestamp DESC)"
    )


class DatabaseManager:
    def __init__(self, config):
        self.config = config

    def location(self, symbol, interval):
        if not re.fullmatch("[A-Z0-9_]{2,32}", symbol) or not re.fullmatch(
            "[0-9]+[A-Za-z]+", interval
        ):
            raise ValueError("Invalid market identifier")
        return self.config.base_dir / f"{symbol}_aggregate.db", f"kline_{interval}"

    def read(self, symbol, interval, count, end):
        path, table = self.location(symbol, interval)
        if not path.exists():
            return pd.DataFrame()
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute("select 1 from sqlite_master where name=?", (table,)).fetchone():
                return pd.DataFrame()
            frame = pd.read_sql_query(
                f"select * from {table} where timestamp<=? order by timestamp desc limit ?",
                db,
                params=(end, count),
            )
        frame.index = pd.to_datetime(frame.pop("timestamp"), unit="ms", utc=True)
        return frame.iloc[::-1]

    def save(self, frame, symbol, interval, replace):
        if frame.empty:
            return
        path, table = self.location(symbol, interval)
        path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.execute(KlineRepository.TABLE_SCHEMA.format(table_name=table))
            mode = "REPLACE" if replace else "IGNORE"
            db.executemany(
                f"insert or {mode} into {table} values (?,?,?,?,?,?,?,?,?,?,?)",
                frame.itertuples(index=False, name=None),
            )
