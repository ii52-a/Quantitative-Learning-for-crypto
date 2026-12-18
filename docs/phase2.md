# Phase 2.1 · 行情目录、时间对齐与实验回放

在项目根目录执行 `uv sync --locked`。下文的 `quant` 命令都可通过 `uv run --locked quant` 运行。源码安装默认读取仓库根目录的 `workspace/market/`，独立安装默认使用用户目录下的 `.quantlab/workspace/market/`。环境变量 `QUANTLAB_WORKSPACE` 优先于已选择路径和默认值。先用 `quant workspace status --json` 核对实际位置。只有高周期 CSV 时仍须补齐连续 1m 撮合数据。数据集名称只能由字母、数字、点、下划线和连字符组成，以字母或数字开头，最长 80 字符。

## 离线开始

```bash
uv run --locked quant data sample --dataset demo --json
uv run --locked quant data list --json
uv run --locked quant data inspect --dataset demo --json
uv run --locked quant data validate --dataset demo --json
uv run --locked quant data aggregate --dataset demo --interval 1d --interval 1w
uv run --locked quant data query --dataset demo --interval 5m --align 15m --align 1h \
  --from 2025-01-01T00:55Z --limit 2 --json
uv run --locked quant experiment run --config configs/market.yaml --jsonl
```

默认样本是从 2025-01-01 UTC 起的 10,080 根合成分钟线，同时生成 5m、15m、30m、1h 和 4h。样本标记 `synthetic=true`。重复导入相同数据不会增加行数。自定义 `--from` 会从指定时间重新开始样本波形，适合独立测试。

## 本地行情迁移

```bash
uv run --locked quant data import Data/LocalData/ETHUSDT_base.db \
  --dataset eth-local --symbol ETHUSDT
uv run --locked quant data validate --dataset eth-local
uv run --locked quant data aggregate --dataset eth-local --interval 5m --interval 30m --interval 4h
uv run --locked quant data import Data/LocalData/ETHUSDT_aggerate.db \
  --dataset eth-old-30 --symbol ETHUSDT --interval 30m
uv run --locked quant data import candles.csv --dataset eth-csv --symbol ETHUSDT --interval 1m
```

以上命令需要已有文件。SQLite 用只读连接打开，1m 读取 `kline`，其他周期读取 `kline_30m` 等对应表。单个数据集有一个交易对、来源、基础周期和合成标记。导入合成文件请显式传入 `--synthetic`。本地文件的来源和交易对由调用方确认，未提供交易所信息时标记 local / unspecified。

旧聚合库只证明有聚合记录，无法从中判断原始分钟是否完整。优先从基础库重新生成。旧日线、周线、月线可能使用本地时区或周期末标签，未对齐 UTC 的记录会被拒绝。只有 1m 基础数据可继续聚合。

CSV 使用带表头的逗号分隔文件，时间字段为 UTC 毫秒整数。最小示例为

```csv
open_time,open,high,low,close,volume
1735689600000,100,102,99,101,50
1735689660000,101,103,100,102,60
```

- `timestamp` 可替代 `open_time`。默认 `close_time` 为右边界减 1 毫秒，默认 `available_at` 为右边界。可显式提供延迟可用时间。
- 可选字段有 `quote_asset_volume`、`number_of_trades`、`taker_buy_base_asset_volume` 和 `taker_buy_quote_asset_volume`。源分钟内任一值缺失时，聚合后该字段保持 null。
- 拒绝重复开盘时间、错误时间边界、未来数据、未完成标记、非法价格、负成交量、越界主动买入量等。输入按时间排序，内部缺口保留，绝不填造价格。
- 再次导入相同来源、周期和交易对时，按开盘时间合并。相同时间的新行完整替换旧行。未包含的行继续保留。修正前先记录原版本，确保可以回放。

## 查询与对齐

周期支持 `1m 3m 5m 15m 30m 1h 2h 4h 6h 8h 12h 1d 3d 1w 1mo`。周一 UTC 零点开始一周，月线按日历月，3d 以 Unix 纪元对齐。

- `--from` 和 `--to` 按开盘时间左闭右开筛选，支持 ISO 8601 或毫秒整数。无时区按 UTC 处理。有起点取最早 N 根，无起点取最近 N 根，结果都按时间升序。默认 100 根，最多 10,000 根。
- `--as-of` 限制可用时间。多次指定 `--align` 可关联多个已生成的高周期。每个决策点仅使用 `available_at <= 决策时间` 的最近高周期收盘价。高周期缺失时，旧值在下一应收盘时间失效。
- `1h_new` 等标记只在首次观察到该高周期时为真。查询会额外取前一根决策行情判断边界，避免分页重放。举例来说，00:55 开盘的 5m 线在 01:00 首次看到 00:00 开盘的 1h 收盘价。01:00 开盘的下一根 5m 不会重复触发。
- `data validate` 检查指定周期的文件摘要、数据约束与连续性。发现缺口返回退出码 4，标准输出提供 gap_count 和前 100 段缺口的毫秒范围。基础数据检查仅覆盖已存首尾之间，无法推断数据集之外的缺失。派生周期另检查基础数据范围内缺失的完整首尾桶。空周期报错。先验证基础周期，再验证实验所需周期。

## 合约行情按需缓存

```bash
uv run --locked quant data download --dataset eth-usdm --symbol ETHUSDT \
  --from 2025-01-01 --to 2025-01-03 --interval 5m --interval 1h
uv run --locked quant data update --dataset eth-usdm --to 2025-01-04
uv run --locked quant data validate --dataset eth-usdm
uv run --locked quant data repair --dataset eth-usdm
```

下载、查询和回测共用同一个轻量本地行情库（DuckDB 查询，Parquet 持久化）。新数据集带上交易对，例如以下任一命令均可独立启动。

```bash
quant data query --dataset eth-perp --symbol ETHUSDT --interval 1m --align 5m --limit 10 --json
quant experiment run --dataset eth-perp --symbol ETHUSDT --interval 1m --bars 60 \
  --study eth-minute --origin agent --hypothesis "检查最近一分钟行情窗口" --jsonl
```

- 先检查同名及其备用数据集的完整缓存。缺失时按 Binance USD-M → OKX USDT SWAP → Bitget USDT Futures 依次请求公开接口，无需密钥。备用交易所支持 ETHUSDT 形式的 USDT 永续合约。网络错误、地区拒绝、空响应或无法提供完整查询窗口时尝试下一来源。全部失败则报错。不同交易所价格、成交量可能不同。
- 每个数据集只保存一个来源。首个可用来源占用指定名称，切换时使用带交易所后缀的独立数据集，例如 eth-perp-bitget。每个来源只下载自身缺失的分钟段，禁止跨交易所拼接。以返回的 dataset、source 和 version 为准。update 和 repair 固定原交易所，分别追加和修补原库。下载指定整分钟边界，结束时间不含在内，默认截止到最后已收盘分钟。
- 查询根据起止、limit、as-of 及高周期对齐的前置上下文计算需求。回测另取 300 根目标周期预热。未指定起点时，在线数据集以最新已收盘的目标周期为准。高周期由本地分钟线生成，已有完整分钟数据时无需联网。指定版本、样本和本地文件导入的数据集始终离线。无 market 的实验仍使用合成基准。
- 自动建库，同名请求按锁排队并重新检查缺口。每 45 页提交一次，中途失败后重跑可复用已提交部分。大周期和长预热可能需要大量分钟行情。公开接口有历史范围和速率限制。时间不连续或尚未收盘的窗口不能用于回测。

## 实验与版本

[配置示例](../configs/market.yaml)中的 market 可包含 dataset、symbol、interval、start、version。对应命令参数是 `--dataset`、`--symbol`、`--interval`、`--from`、`--dataset-version`，显式参数覆盖配置中的相应字段。省略 market 时使用明确标记的合成分钟行情。指定数据集后默认周期为 1m。起点需要精确命中正式区间第一根开盘时间，省略时取最新窗口。正式区间前还要有 300 根连续预热行情。历史不足、窗口内缺口或延迟行情均会阻止回测。

一批实验固定同一清单和窗口。结果保存 `scenario.source`、`scenario.dataset_version`、`scenario.start` 和 `scenario.end_exclusive` 等字段。重复实验时应指定原版本和时间范围，不能仅依据父 ID。查询历史行情时使用 `data query --version`。多周期决策、逐周期预热和成交规则见 [Phase 3](phase3.md)。

## 存储与性能

每个数据集有一个 HEAD 和按 SHA-256 命名的版本清单。清单引用按周期和 UTC 月份分区的 Zstandard Parquet 文件。写入按数据集加锁，先写新分区和清单，再原子替换 HEAD。读者固定清单。新增周期首次全量生成，以后源数据更新时只对受影响的周期范围重新聚合，按月合并并复用未变分区。旧版本继续占用磁盘，尚无自动回收策略。频繁写入建议合批。

运行 `uv run --locked python -m benchmarks.market_pipeline` 可在临时目录测量 100 万根分钟线及 5 个派生周期的写入、追加一根和最近 2,000 行查询。计时排除样本生成、进程启动和用户网络。与旧版策略回测耗时属于不同工作负载。
