import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
from pandas.tseries.frequencies import to_offset

from app_logger.logger_setup import Logger
from Config import ApiConfig, TradeMapper
from Data.sqlite_oper import SqliteBase, SqliteOper
from urlibs import FormatUrlibs

logger = Logger("kline_process")

AGG_COLUMNS = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "close_time": "last",
    "quote_asset_volume": "sum",
    "number_of_trades": "sum",
    "taker_buy_base_asset_volume": "sum",
    "taker_buy_quote_asset_volume": "sum",
}


class KlineProcess:
    """把 1min 基准库聚合成各周期 K 线库（读写同一目录）。"""

    LOCAL_PATH: Path = Path(ApiConfig.LOCAL_DATA_SQLITE_DIR)
    symbol: str | None = None

    @classmethod
    def main(cls, symbol: str) -> int:
        cls.symbol = symbol
        base_db = cls.LOCAL_PATH / f"{symbol}_base.db"
        if not base_db.exists():
            raise FileNotFoundError(f"基础数据库不存在: {base_db}")

        logger.debug("[2]<klineProcess-main>:kline聚合开始")
        with closing(sqlite3.connect(f"file:{base_db.as_posix()}?mode=ro", uri=True)) as conn:
            rows = conn.execute("SELECT * FROM kline ORDER BY timestamp ASC").fetchall()
        if not rows:
            logger.warning(f"[2,1error]<klineProcess-main>:{symbol}基础数据集为空")
            return 0

        df = pd.DataFrame(
            rows,
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_asset_volume",
                "number_of_trades",
                "taker_buy_base_asset_volume",
                "taker_buy_quote_asset_volume",
            ],
        )
        logger.debug(f"[2,2]<klineProcess-main>:df{symbol}基础数据集pandas完成")
        df = FormatUrlibs.standard_timestamp(df)
        logger.debug("[2,3]<klineProcess-main>:开始聚合k线数据")
        written = cls._agg_useful_kline(df=df)
        logger.debug(f"[2,end]<klineProcess-main>聚合成功，写入 {written} 行")
        return written

    @classmethod
    def _agg_useful_kline(cls, df: pd.DataFrame) -> int:
        agg_db = cls.LOCAL_PATH / f"{cls.symbol}_aggerate.db"
        agg_db.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with closing(sqlite3.connect(agg_db)) as conn:
            cursor = conn.cursor()
            for rule in TradeMapper.data_time:
                logger.debug(f"[2,4]<klineProcess-main>:{rule}级k线开始聚合")
                total += cls._agg_kline(df, rule, cursor)
                logger.info(f"[2,4success]<klineProcess-main>:{rule}级k线聚合成功")
            conn.commit()
        return total

    @classmethod
    def _agg_kline(cls, df: pd.DataFrame, rule: str, cursor: sqlite3.Cursor) -> int:
        kline = f"kline_{rule}"
        # 表结构先建好：即使本次没有完整桶，策略侧也能给出"数据为空"而不是"表不存在"
        SqliteBase.init_sqlite(cursor=cursor, kline=kline)

        # A minute at the end of a bucket does not prove that its interior is complete.
        if not df.index.is_unique or not df.index.floor("min").equals(df.index):
            raise ValueError("基础 K 线时间戳必须唯一并对齐分钟")
        closed = df[df["close_time"] < pd.Timestamp.now(tz="UTC")]
        if closed.empty:
            return 0
        if rule in ("1ME", "1W"):
            # Calendar bins are right-labelled by the last local day.
            days = closed.index.normalize()
            labels = (
                days + pd.offsets.MonthEnd(0)
                if rule == "1ME"
                else days + pd.offsets.Week(0, weekday=6)
            )
            grouped = closed.groupby(labels)
        else:
            grouped = closed.resample(rule=rule, origin="start_day")
        data = grouped.agg(AGG_COLUMNS)
        if rule == "1ME":
            expected = data.index.days_in_month * 1440
        elif rule == "1W":
            expected = 7 * 1440
        else:
            expected = to_offset(rule).nanos // 60_000_000_000
        data = data[grouped.size() == expected].dropna(subset=["open", "close"])
        if data.empty:
            return 0

        data = data.copy()
        data.index.name = "timestamp"
        written = SqliteOper.insert_or_update_data(
            symbol=cls.symbol, data=data, kline=kline, cursor=cursor
        )
        logger.debug(f"[2,4,2]<klineProcess-main>:{kline} 写入 {written} 行")
        return written
