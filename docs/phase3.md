# Phase 3 · 多周期 MACD 与回测规则

> P9.1F　旧单多示例与结果保留供追溯。现行回测各周期独立预热 300 根，须另备连续 1m 撮合数据。见[逐仓规则](p8-directional.md)。

## 离线运行

```bash
uv run --locked quant data sample --dataset demo --json
uv run --locked quant config validate configs/multiframe.yaml --json
uv run --locked quant experiment run --config configs/multiframe.yaml --jsonl
uv run --locked quant experiment run --config configs/multiframe.yaml --mode any --jsonl
```

示例是合成分钟线，只用于验证流程。用真实行情时可从空工作区开始，以下命令需要公开网络接口。

```bash
uv run --locked quant experiment run --study eth-mtf --origin agent \
  --hypothesis "比较两个快线周期在双周期确认下的费用与回撤" \
  --strategy macd.long --dataset eth-perp --symbol ETHUSDT \
  --interval 1m --confirm 5m --confirm 15m --mode all --bars 2000 \
  --leverage 1 --fee-rate 0.0004 --slippage-bps 2 \
  --candidate 12,26,9 --candidate 8,26,9 --jsonl
```

每批固定一个数据版本、主周期窗口和确认组合。调整确认周期或模式时另开批次，比较前固定输出中的 dataset、dataset_version、start、interval 和 bars，分别对应 --dataset、--dataset-version、--from、--interval 和 --bars。实际数据源以 scenario.source 为准。省略 market 时使用合成 1m 样本。

## 信号和数据

- 指定 market 且未指定策略时默认使用 macd.long。主周期由 market.interval 设置，confirm 是比主周期更高的周期列表。重复 --confirm 会覆盖配置中的列表。留空时仅按主周期交易。
- 所有周期使用同组 fast、slow、signal。每个周期独立读取 300 根预热，要求 slow + signal ≤ 301。预热不产生订单。高周期历史从正式起点所在高周期桶的左边界向前取。在线按需补足分钟线，本地导入及固定版本应事先用 data aggregate 生成所需周期。
- 每根主周期收盘只决策一次。MACD 柱从负转正时尝试入场，跨越连续零值只触发一次。高周期只看决策时已收盘且已可用的最新柱。all 要求全部为正，any 要求至少一个为正。未获确认的事件不延后重试。主周期由正转负时退出，不受确认过滤。历史缺口、预热不足及影响决策的延迟会阻止回测。
- 例如 10:04 开盘的分钟线在 10:05 决策，此时可以使用 10:00 开盘的 5 分钟线。10:03 开盘的分钟线只能使用 09:55 开盘的 5 分钟线。

## 成交和统计

场景为 `quantlab.market.v3`，执行规则为 `isolated_minute_v2`。默认仅多。所有方向在信号收盘时决定数量，下一根开盘成交，并沿连续 1m 路径处理资金费、强平和风控。账户、成本、结算与统计见[统一执行规则](p8-directional.md)。
