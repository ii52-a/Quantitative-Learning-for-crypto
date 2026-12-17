"""Back up and merge a legacy minute database into the canonical database.

Run as a module from the project root. Existing canonical rows win conflicts.
The source is never edited or deleted by this utility.
"""

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from Data.database import KlineRepository


def consolidate(source: Path, target: Path, backup_dir: Path) -> dict:
    source, target = source.resolve(), target.resolve()
    backup_dir = backup_dir.resolve()
    if source == target or not source.is_file() or not target.is_file():
        raise ValueError("Source and target must be distinct existing database files")
    backup_dir.mkdir(parents=True, exist_ok=False)
    source_backup = backup_dir / "legacy_source.db"
    target_backup = backup_dir / "canonical_before.db"
    for original, backup in ((source, source_backup), (target, target_backup)):
        with sqlite3.connect(original.as_uri() + "?mode=ro", uri=True) as src:
            with sqlite3.connect(backup) as dst:
                src.backup(dst)

    with sqlite3.connect(target.as_uri(), uri=True, timeout=30) as conn:
        conn.execute("ATTACH DATABASE ? AS legacy", (source_backup.as_uri() + "?mode=ro",))
        try:
            conn.execute("BEGIN IMMEDIATE")
            before = {
                name: conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                for (name,) in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
                if name.startswith("kline_") and name.replace("_", "").isalnum()
            }
            conn.execute(KlineRepository.TABLE_SCHEMA.format(table_name="kline_1min"))
            conn.execute(KlineRepository.INDEX_SCHEMA.format(table_name="kline_1min"))
            old_object = conn.execute(
                "SELECT type FROM sqlite_master WHERE name='kline'"
            ).fetchone()
            if old_object and old_object[0] == "table":
                raise ValueError(
                    "Target contains a physical legacy kline table; explicit reconciliation required"
                )
            source_count = conn.execute("SELECT COUNT(*) FROM legacy.kline").fetchone()[0]
            before_minutes = conn.execute("SELECT COUNT(*) FROM kline_1min").fetchone()[0]
            conn.execute("""
                INSERT OR IGNORE INTO kline_1min
                SELECT timestamp, open, high, low, close, volume, close_time,
                       quote_asset_volume, number_of_trades,
                       taker_buy_base_asset_volume, taker_buy_quote_asset_volume
                FROM legacy.kline
            """)
            missing = conn.execute("""SELECT COUNT(*) FROM legacy.kline s
                LEFT JOIN kline_1min t ON t.timestamp=s.timestamp WHERE t.timestamp IS NULL""").fetchone()[
                0
            ]
            if missing:
                raise ValueError(
                    f"Migration validation failed: {missing} source timestamps missing"
                )
            # Old readers/writers see the same rows, not a second copy of minute data.
            conn.execute("""CREATE VIEW IF NOT EXISTS kline AS SELECT
                timestamp, open, high, low, close, volume, close_time,
                quote_volume AS quote_asset_volume, trades AS number_of_trades,
                taker_buy_base AS taker_buy_base_asset_volume,
                taker_buy_quote AS taker_buy_quote_asset_volume FROM kline_1min""")
            conn.execute("""CREATE TRIGGER IF NOT EXISTS legacy_kline_insert
                INSTEAD OF INSERT ON kline BEGIN
                INSERT OR REPLACE INTO kline_1min VALUES (
                    NEW.timestamp, NEW.open, NEW.high, NEW.low, NEW.close, NEW.volume,
                    NEW.close_time, NEW.quote_asset_volume, NEW.number_of_trades,
                    NEW.taker_buy_base_asset_volume, NEW.taker_buy_quote_asset_volume);
                END""")
            after = {
                name: conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                for name in set(before) | {"kline_1min"}
            }
            for name, count in before.items():
                if name != "kline_1min" and after[name] != count:
                    raise ValueError(f"Unexpected change to {name}")
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise ValueError(integrity)
            span = conn.execute("SELECT MIN(timestamp),MAX(timestamp) FROM kline_1min").fetchone()
            report = dict(
                source=str(source),
                target=str(target),
                backup_dir=str(backup_dir),
                source_rows=source_count,
                inserted=after["kline_1min"] - before_minutes,
                before=before,
                after=after,
                timestamp_span=span,
                integrity=integrity,
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.execute("DETACH DATABASE legacy")
    (backup_dir / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    archive = (
        args.target.parent
        / "backups"
        / ("consolidation-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    )
    print(json.dumps(consolidate(args.source, args.target, archive), indent=2))
