import React, { useEffect, useRef, useState } from "react";
import {
  CandlestickSeries,
  HistogramSeries,
  LineSeries,
  createChart,
  createSeriesMarkers,
} from "lightweight-charts";
import {
  ArrowUpRight,
  ArrowDownRight,
  Maximize2,
  Minimize2,
  Database,
  RefreshCw,
  ShieldCheck,
  FlaskConical,
} from "lucide-react";
import { api, numberText } from "./api";

const periods = [
  "1m",
  "3m",
  "5m",
  "15m",
  "30m",
  "1h",
  "2h",
  "4h",
  "6h",
  "8h",
  "12h",
  "1d",
  "3d",
  "1w",
  "1mo",
];
const dateText = (ms) => new Date(ms).toISOString().slice(0, 16).replace("T", " ");
export const price = (n) => numberText(n, Math.abs(n) < 1 ? 6 : 2);
const preview = {
  symbol: "ETHUSDT",
  synthetic: true,
  source: "sample",
  intervals: Object.fromEntries(["1m", "5m", "15m", "30m", "1h", "4h"].map((k) => [k, {}])),
};
const green = "#16bd91",
  red = "#f35469";

export function useMarkets(notify) {
  const [catalog, setCatalog] = useState(null);
  const [choice, setChoice] = useState(() => localStorage.getItem("ql.dataset"));
  const [period, setPeriod] = useState(() => localStorage.getItem("ql.period"));
  const [failure, setFailure] = useState("");
  const [pending, setPending] = useState(false);
  const [revision, setRevision] = useState(0);
  const reload = () => setRevision((i) => i + 1);
  useEffect(() => {
    const ctrl = new AbortController();
    api("/research/markets", { signal: ctrl.signal })
      .then((items) => {
        setCatalog(items);
        setFailure("");
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setFailure(e.message);
      });
    return () => ctrl.abort();
  }, [revision]);
  const market =
    catalog?.find((x) => x.dataset === choice) ||
    catalog?.find((x) => !x.synthetic) ||
    catalog?.[0] ||
    preview;
  const intervals = periods.filter((k) => market.intervals[k] && market.intervals[k].rows !== 0);
  const interval = intervals.includes(period) ? period :
    (!market.dataset || market.intervals["15m"]?.rows >= 2800 ? "15m" : intervals[0]);
  function select(dataset) {
    setChoice(dataset);
    localStorage.setItem("ql.dataset", dataset);
  }
  async function create() {
    setPending(true);
    try {
      const item = await api("/research/markets/sample", { method: "POST", timeoutMs: 60000 });
      setCatalog((old) => [...(old || []).filter((m) => m.dataset !== item.dataset), item]);
      select(item.dataset);
      return item;
    } catch (e) {
      notify(e);
    } finally {
      setPending(false);
    }
  }
  return {
    market,
    interval,
    intervals,
    catalog,
    failure,
    pending,
    select,
    reload,
    create,
    change: (k) => {
      setPeriod(k);
      localStorage.setItem("ql.period", k);
    },
  };
}

function movingAverage(rows, n) {
  let sum = 0;
  return rows.flatMap((r, i) => {
    sum += r.close - (i >= n ? rows[i - n].close : 0);
    return i >= n - 1 ? [{ time: r.time, value: sum / n }] : [];
  });
}

const noMarkers = [];
export function Klines({ bars, markers = noMarkers, height = 310 }) {
  const ref = useRef(null);
  const [hover, setHover] = useState(null);
  useEffect(() => {
    if (!bars?.length) return;
    setHover(null);
    const chart = createChart(ref.current, {
      autoSize: true,
      layout: {
        background: { color: "transparent" },
        textColor: "#8e9ab4",
        fontSize: 11,
        fontFamily: "Inter, sans-serif",
      },
      grid: { vertLines: { color: "#232830" }, horzLines: { color: "#232830" } },
      rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.07, bottom: 0.24 } },
      timeScale: { borderVisible: false, timeVisible: true, secondsVisible: false, rightOffset: 3 },
      localization: { timeFormatter: (t) => dateText(t * 1000) },
      crosshair: { vertLine: { color: "#7889a8" }, horzLine: { color: "#7889a8" } },
    });
    const series = chart.addSeries(CandlestickSeries, {
      upColor: green,
      downColor: red,
      borderVisible: false,
      wickUpColor: green,
      wickDownColor: red,
      priceFormat:
        bars[0].close < 1
          ? { type: "price", precision: 6, minMove: 0.000001 }
          : { type: "price", precision: 2, minMove: 0.01 },
    });
    const rows = bars.map((r) => ({ ...r, time: Math.floor(r.open_time / 1000) }));
    series.setData(rows);
    const vol = chart.addSeries(HistogramSeries, {
      priceScaleId: "volume",
      priceFormat: { type: "volume" },
      lastValueVisible: false,
      priceLineVisible: false,
    });
    vol.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    vol.setData(
      rows.map((r) => ({
        time: r.time,
        value: r.volume,
        color: (r.close >= r.open ? green : red) + "66",
      })),
    );
    for (const [n, color] of [
      [7, "#f5b861"],
      [25, "#9686ff"],
    ]) {
      chart
        .addSeries(LineSeries, {
          color,
          lineWidth: 1,
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: false,
        })
        .setData(movingAverage(rows, n));
    }
    if (markers.length)
      createSeriesMarkers(
        series,
        markers.map((m) => {
          const buy = ["OPEN_LONG", "CLOSE_SHORT", "BUY", "ADD_LONG", "LONG"].includes(m.side);
          return {
            time: m.time,
            position: buy ? "belowBar" : "aboveBar",
            color: buy ? green : red,
            shape: buy ? "arrowUp" : "arrowDown",
            text:
              { OPEN_LONG: "开多", CLOSE_LONG: "平多", OPEN_SHORT: "开空", CLOSE_SHORT: "平空" }[
                m.side
              ] || m.side,
          };
        }),
      );
    const byTime = new Map(rows.map((r) => [r.time, r]));
    chart.subscribeCrosshairMove((e) => setHover(byTime.get(e.time)));
    const size = Math.min(rows.length, Math.max(38, Math.floor(ref.current.clientWidth / 8)));
    chart.timeScale().setVisibleLogicalRange({ from: rows.length - size, to: rows.length + 3 });
    return () => chart.remove();
  }, [bars, markers]);
  const r = hover || bars?.at(-1);
  const index = hover
    ? bars.findIndex((bar) => bar.open_time === r.open_time)
    : (bars?.length || 0) - 1;
  const average = (n) =>
    index < n - 1
      ? "—"
      : price(bars.slice(index + 1 - n, index + 1).reduce((sum, bar) => sum + bar.close, 0) / n);
  return (
    <>
      {r && (
        <div className="ohlc">
          <span>{dateText(r.open_time)} UTC</span>
          {["开", "高", "低", "收"].map((k, i) => (
            <span key={k}>
              {k} <b>{price(r[["open", "high", "low", "close"][i]])}</b>
            </span>
          ))}
          <span className="ma">MA7 {average(7)}</span>
          <span className="ma long">MA25 {average(25)}</span>
        </div>
      )}
      <div className="candle-area" ref={ref} style={{ height }} />
    </>
  );
}

function Coin({ symbol }) {
  return (
    <span className="coin">
      {symbol.startsWith("ETH") ? (
        <svg width="22" height="27" viewBox="0 0 24 36" aria-hidden="true">
          <path fill="white" d="M12 1 2 18l10 6 10-6zM2 20l10 15 10-15-10 6z" />
          <path fill="#a7b4ff" d="M12 1v23l10-6zM12 26v9l10-15z" />
          <path fill="#5266ba" d="M2 18l10-5 10 5-10 6z" opacity=".55" />
        </svg>
      ) : (
        symbol.slice(0, 1)
      )}
    </span>
  );
}

export function useCandles(state) {
  const { market, interval, catalog } = state;
  const [chart, setChart] = useState(null);
  const params = new URLSearchParams({
    period: interval,
    ...(market.dataset ? { dataset: market.dataset, version: market.version } : {}),
  }).toString();
  const ready = catalog !== null && !!interval;
  useEffect(() => {
    if (!ready) return;
    const ctrl = new AbortController();
    api("/research/candles?" + params, { signal: ctrl.signal })
      .then((data) => setChart({ params, ...data }))
      .catch((e) => {
        if (!ctrl.signal.aborted) setChart({ params, error: e.message });
      });
    return () => ctrl.abort();
  }, [params, ready]);
  return chart?.params === params ? chart : null;
}

export function MarketPanel({ state, large = false }) {
  const { market, interval, intervals, change, failure } = state;
  const [expanded, expand] = useState(false);
  const data = useCandles(state);
  useEffect(() => {
    if (!expanded) return;
    const close = (e) => {
      if (e.key === "Escape") expand(false);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [expanded]);
  const rows = data?.bars,
    last = rows?.at(-1);
  const move = last ? 100 * (last.close / last.open - 1) : 0;
  const Arrow = move >= 0 ? ArrowUpRight : ArrowDownRight;
  return (
    <section className={"panel market-panel" + (expanded ? " expanded" : "")}>
      <div className="market-heading">
        <div className="ticker">
          <Coin symbol={market.symbol} />
          <div>
            <strong>{market.symbol}</strong>
            <span className="source">
              {market.synthetic ? "合成行情" : "历史行情"} · {market.dataset || "离线预览"}
            </span>
          </div>
        </div>
        {last && (
          <div className="price">
            {price(last.close)}
            <span className={move >= 0 ? "up" : "down"} title="末根 K 线涨跌幅">
              <Arrow size={14} />
              {move >= 0 ? "+" : ""}
              {move.toFixed(2)}%
            </span>
          </div>
        )}
        <div className="periods">
          {intervals.map((k) => (
            <button key={k} aria-pressed={interval === k} onClick={() => change(k)}>
              {k}
            </button>
          ))}
        </div>
        <button
          className="bare expand"
          aria-label={expanded ? "退出全屏" : "展开图表"}
          onClick={() => expand(!expanded)}
        >
          {expanded ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
        </button>
      </div>
      {failure || data?.error || !last ? (
        <div className="chart-wait">
          {failure || data?.error || (rows || !interval ? "该周期暂无可用收盘行情" : "加载行情…")}
        </div>
      ) : (
        <Klines
          key={data.params}
          bars={rows}
          height={expanded ? "calc(100dvh - 195px)" : large ? 400 : 310}
        />
      )}
    </section>
  );
}

function CsvImport({ state, close }) {
  const [error, fail] = useState("");
  const [pending, setPending] = useState(false);
  async function upload(e) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    fail("");
    setPending(true);
    try {
      const file = form.get("candles");
      if (file.size > 16 * 1024 * 1024) throw Error("文件超过 16 MiB，可用 CLI 导入较大文件。");
      const item = await api("/research/markets/import", {
        method: "POST",
        timeoutMs: 90000,
        body: {
          dataset: form.get("dataset").trim(),
          symbol: form.get("symbol").trim().toUpperCase(),
          synthetic: form.get("kind") === "synthetic",
          period: form.get("period"),
          csv: await file.text(),
        },
      });
      state.select(item.dataset);
      state.change(item.base);
      state.reload();
      close();
    } catch (err) {
      fail(err.message);
    } finally {
      setPending(false);
    }
  }
  return (
    <form className="panel csv-import" onSubmit={upload}>
      <h2>导入到新数据集</h2>
      <p>
        CSV 需含 open_time（UTC 毫秒）、open、high、low、close、volume。支持 UTF-8 文件，最大 16
        MiB。分钟数据自动聚合常用周期。
      </p>
      <div className="line wrap">
        <label>
          数据集名称
          <input name="dataset" required placeholder="eth-history" maxLength={80} />
        </label>
        <label>
          交易对
          <input name="symbol" required placeholder="ETHUSDT" />
        </label>
        <label>
          K 线周期
          <select name="period">
            {periods.map((p) => (
              <option key={p}>{p}</option>
            ))}
          </select>
        </label>
        <label>
          行情类型
          <select name="kind" required defaultValue="">
            <option value="">请选择</option>
            <option value="historical">真实历史</option>
            <option value="synthetic">合成数据</option>
          </select>
        </label>
        <label>
          选择 CSV
          <input name="candles" type="file" accept=".csv,text/csv" required />
        </label>
      </div>
      {error && (
        <p role="alert" className="negative">
          {error}
        </p>
      )}
      <div className="line">
        <button className="primary" disabled={pending}>
          {pending ? "校验中…" : "确认导入"}
        </button>
        <button type="button" onClick={close} disabled={pending}>
          取消
        </button>
      </div>
    </form>
  );
}

export function MarketCenter({ state, start, backtest }) {
  const { market, interval, select, reload, create, catalog, pending } = state;
  const [check, setCheck] = useState(null);
  const [upload, setUpload] = useState(false);
  const key = market.version + interval;
  const result = check?.key === key ? check : null;
  async function validate() {
    setCheck({ key, pending: true });
    try {
      const params = new URLSearchParams({
        dataset: market.dataset,
        version: market.version,
        period: interval,
      });
      setCheck({
        key,
        ...(await api("/research/markets/quality?" + params, { timeoutMs: 90000 })),
      });
    } catch (e) {
      setCheck({ key, error: e.message });
    }
  }
  const stats = market.intervals[interval];
  return (
    <div className="stack">
      <div className="line wrap">
        <select
          aria-label="选择行情数据集"
          className="dataset-picker"
          disabled={!catalog?.length}
          value={market.dataset || ""}
          onChange={(e) => select(e.target.value)}
        >
          {!catalog?.length && <option value="">ETHUSDT · 合成预览</option>}
          {catalog?.map((m) => (
            <option key={m.dataset} value={m.dataset}>
              {m.symbol} · {m.dataset} · {m.source}
              {m.synthetic ? " · 合成" : ""}
            </option>
          ))}
        </select>
        <button onClick={() => setUpload(true)} disabled={upload}>
          导入 CSV
        </button>
        <button onClick={reload}>
          <RefreshCw size={14} />
          刷新目录
        </button>
        {!catalog?.some((x) => x.dataset === "web-demo") && (
          <button disabled={pending} onClick={create}>
            <Database size={15} />
            创建示例数据集
          </button>
        )}
        {market.dataset && (
          <button className="push" disabled={!interval} onClick={() => backtest(market, interval)}>
            载入回测
          </button>
        )}
        {market.dataset && (
          <button
            className="primary"
            disabled={!interval}
            onClick={() => start(0, { ...market, base: interval })}
          >
            <FlaskConical size={15} />
            用此快照研究
          </button>
        )}
      </div>
      {upload && <CsvImport state={state} close={() => setUpload(false)} />}
      <MarketPanel state={state} large />
      {market.dataset ? (
        <section className="panel">
          <div className="panel-heading">
            <h2>数据质量 · {interval}</h2>
            <button disabled={result?.pending || !interval} onClick={validate}>
              <ShieldCheck size={16} />
              {result?.pending ? "校验中…" : "检查完整性"}
            </button>
          </div>
          <div className="facts">
            <div>
              行情来源
              <strong>
                {market.source} · {market.synthetic ? "合成" : "历史"}
              </strong>
            </div>
            <div>
              开盘区间 UTC
              <strong>
                {stats?.rows ? dateText(stats.first) + " — " + dateText(stats.last) : "暂无数据"}
              </strong>
            </div>
            <div>
              总根数<strong>{stats?.rows?.toLocaleString()}</strong>
            </div>
            <div>
              版本<strong title={market.version}>{market.version.slice(0, 12)}</strong>
            </div>
          </div>
          {result && !result.pending && (
            <div className="quality" role="status">
              {result.error ||
                (result.valid ? (
                  <span className="positive">校验通过 · 无缺口</span>
                ) : (
                  <>
                    <span className="negative">发现 {result.gap_count} 处缺口</span>
                    {result.gaps.map((g) => (
                      <p key={g.from_ms}>
                        {dateText(g.from_ms)} — {dateText(g.to_ms)} UTC
                      </p>
                    ))}
                  </>
                ))}
            </div>
          )}
        </section>
      ) : (
        <div className="note">
          预览使用合成数据。创建示例后可在本地研究，也可以导入真实市场的 CSV 文件。
        </div>
      )}
    </div>
  );
}
