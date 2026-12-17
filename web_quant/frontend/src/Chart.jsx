import React, { useEffect, useRef } from "react";
import { AreaSeries, ColorType, createChart } from "lightweight-charts";

export default function Chart({ points = [], identity, height = 340, negative = false }) {
  const element = useRef(null);
  const state = useRef(null);
  useEffect(() => {
    const chart = createChart(element.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: "#131a27" },
        textColor: "#89939e",
        fontFamily: "Inter, Microsoft YaHei, sans-serif",
        attributionLogo: true,
      },
      grid: {
        vertLines: { color: "#20252d" },
        horzLines: { color: "#20252d" },
      },
      rightPriceScale: { borderColor: "#2a3039" },
      timeScale: {
        borderColor: "#2a3039",
        timeVisible: true,
        secondsVisible: false,
        tickMarkFormatter: (time, type) =>
          new Date(Number(time) * 1000).toLocaleString(
            "zh-CN",
            type <= 2
              ? { month: "2-digit", day: "2-digit", timeZone: "Asia/Shanghai" }
              : {
                  hour: "2-digit",
                  minute: "2-digit",
                  hour12: false,
                  timeZone: "Asia/Shanghai",
                },
          ),
      },
      localization: {
        locale: "zh-CN",
        timeFormatter: (time) =>
          new Date(Number(time) * 1000).toLocaleString("zh-CN", {
            hour12: false,
            timeZone: "Asia/Shanghai",
          }),
      },
      crosshair: {
        vertLine: { color: "#708189" },
        horzLine: { color: "#708189" },
      },
    });
    const series = chart.addSeries(AreaSeries, {
      lineColor: negative ? "#ed8f82" : "#839bff",
      topColor: negative ? "#ed8f8228" : "#839bff2c",
      bottomColor: "#131a2700",
      lineWidth: 2,
    });
    state.current = { chart, series, points: [], fitted: false };
    return () => {
      chart.remove();
      state.current = null;
    };
  }, [identity, negative]);
  useEffect(() => {
    if (!state.current) return;
    const current = state.current;
    const old = current.points;
    // Some ledgers mark both the last candle and its settlement at the same instant.
    const byTime = new Map();
    for (const { time, value } of points) {
      if (Number.isFinite(time) && Number.isFinite(value)) byTime.set(time, { time, value });
    }
    const ordered = Array.from(byTime.values()).sort((a, b) => a.time - b.time);
    const prefixMatches =
      old.length > 0 &&
      ordered.length >= old.length &&
      old
        .slice(0, -1)
        .every(
          (point, index) =>
            point.time === ordered[index].time && point.value === ordered[index].value,
        );
    if (prefixMatches)
      ordered.slice(old.length - 1).forEach((point) => current.series.update(point));
    else current.series.setData(ordered);
    current.points = ordered;
    if (!current.fitted && ordered.length > 1) {
      current.chart.timeScale().fitContent();
      current.fitted = true;
    }
  }, [points, identity, negative]);
  return (
    <div className="chart-wrap" style={{ height }}>
      <div ref={element} className="chart" />
      {points.length === 0 && <div className="chart-empty">运行任务后显示权益曲线</div>}
    </div>
  );
}
