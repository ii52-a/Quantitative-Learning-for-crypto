# P8.4.1–6 · 多空策略、逐仓执行与映射复用

[策略示例](../configs/p8-directional.yaml)对同一行情分别评估做多、做空、双向和反手。批量回测和 [P7 动态模拟](p7-practice.md) 共用逐仓账户。P7 继续允许交易员在事件发生时自主调整计划，[P8 经验参考](phase8.md) 仍由交易员决定是否采纳。

## P8.4.1 · 方向与执行时点

显式设置 `strategy.direction` 即使用 `rules/isolated-minute/v2`。单品种单净仓，禁止同时持有多空两仓。信号只能读取已经收盘且可用的行情，每个周期独立预热 300 根。在信号收盘决定数量，下一根开盘按市价撮合，期间逐分钟检查资金费、强平和账户风险。末根信号丢弃，剩余仓位在区间末尾结算。

| 方向 | 空仓时 | 持仓时 |
| --- | --- | --- |
| `long` | 只接受开多 | 按多头退出条件卖出 |
| `short` | 只接受开空 | 按空头退出条件买回 |
| `both` | 任一方向可以入场 | 先按本侧退出条件平仓。同轮出现反向入场，最多保留到下一轮，须已平仓且无新信号 |
| `reverse` | 任一方向可以入场 | 有效反向入场可直接触发先平后开，两笔分别计费。未平完时不开新仓 |

本侧退出信号会否决同侧入场。多空同时满足入场时不选边。反手开仓可能因保证金不足被拒，已完成的平仓保留，拒单不会留到以后成交。P7 可提交 `{"op":"reverse","qty":0.02}`，数量为新仓的基础币数量，须已有持仓且无其他交易委托。

## P8.4.2 · 自定义规则

`entry` 和 `exit` 定义多头，`short_entry` 和 `short_exit` 定义空头。每对均可独立使用分组、投票、因子和高周期确认。仅空可以只写空头规则。需要空头但省略整对空头规则时，默认以多头退出开空、多头入场平空。使用有方向性的高周期过滤时，建议显式写出空头条件。

内置 MACD 通过 `macd.short`、`macd.both`、`macd.reverse` 选择方向，空头使用下穿和空头确认。传入风险设置的 `macd.long` 使用新账户。未提供风险设置的原有 `macd.long` 与未指定方向的旧规则沿用历史计算口径，便于回放。旧版单多统计与逐仓单多统计应分开比较。

## P8.4.3 · 搜索空间

固定方向或写 `direction: $direction` 并在 `space` 中给出可选值。网格、随机和 TPE 都按有效规则去重。示例中仅多和仅空分别有两组，双向和反手分别有四组，共 12 组。未激活一侧的独立参数不占预算。

在仓库根目录执行以下命令，使用隔离的合成数据检查全流程。保存范围会固定行情版本、时间、成本、规则及预算约束。预览和估算不执行回测。

```bash
export QUANTLAB_WORKSPACE="$(mktemp -d)"
uv run --locked quant data sample --json
uv run --locked quant schema risk --json
uv run --locked quant search validate configs/p8-directional.yaml --json
uv run --locked quant mapping plan --config configs/p8-directional.yaml --save --json > "$QUANTLAB_WORKSPACE/preview.json"
id=$(python -c 'import sys,json; print(json.load(open(sys.argv[1]))["saved_id"])' "$QUANTLAB_WORKSPACE/preview.json")
uv run --locked quant mapping estimate --scope "$id" --json
uv run --locked quant mapping fill --scope "$id" --max-new 4 --request-key demo84 --workers 2 --json
uv run --locked quant search run --config configs/p8-directional.yaml --actor agent --workers 2 --jsonl
uv run --locked quant mapping check --json
```

## P8.4.4 · 账户和风险口径

- 初始下单名义金额取 `max_notional` 和 `allocation × 当前权益 / (1 / leverage + fee_rate)` 的较小值，按信号收盘价换算数量。跳空时复核保证金。批量市价成交计滑点，手续费按实际成交金额计算。
- `participation` 限制普通订单占当分钟成交量的比例，反手两笔共享余量，市价余量撤销。风险处置与期末结算强制执行。
- `funding_rate` 为固定八小时费率，默认零。UTC 0、8、16 时按期初持仓和分钟开盘价结算，正费率时多付空收。净支付为负表示收入。
- `maintenance` 控制维持保证金，`liquidation_fee` 控制强平罚金。初始保证金率须高于维持保证金率。`max_loss` 和 `max_drawdown` 分别约束相对初始本金的亏损和相对权益峰值的回撤，均填小数比例。
- 任一训练折或验证折发生强平或风险停止，候选不入榜。每个验证折还须满足最低交易次数。`summary.isolated` 记录多空交易数和净损益、资金费、罚金、成交与拒单次数、结算状态。期末结算与风险停止可由状态和成交原因区分。

分钟成交价代替标记价格。分钟内高低点顺序未知时，分别模拟两条路径，选权益更低的一条，权益相同则选回撤更大的一条。模型未接入交易所逐期资金费、阶梯保证金、真实盘口队列或逐笔成交数据。

## P8.4.5 · P6F 映射、Agent 与网页

运行 `quant capabilities --json` 和 `quant schema strategy --json` 查看当前版本能力。接上面的合成工作区，可按方向查映射、运行内置策略或生成自定义计划。

```bash
printf '%s\n' '{"direction":"short"}' > "$QUANTLAB_WORKSPACE/short.json"
uv run --locked quant mapping browse --view evaluations --filters "$QUANTLAB_WORKSPACE/short.json" --json
uv run --locked quant experiment run --study demo-short --origin agent --actor agent \
  --hypothesis "检查 MACD 空头成交" --strategy macd.short --dataset demo --interval 5m \
  --bars 500 --leverage 3 --funding-rate 0.0001 --slippage-bps 2 --jsonl
uv run --locked quant search plan --study demo-four --dataset demo --interval 5m \
  --direction long --direction short --direction both --direction reverse \
  --funding-rate 0.0001 --json > "$QUANTLAB_WORKSPACE/four.json"
uv run --locked quant search validate "$QUANTLAB_WORKSPACE/four.json" --json
```

方向与生效规则参与策略标识，账户版本和风险参数参与评估标识。方向信号每根占四位，顺序为开多、平多、开空、平空。旧引擎信号仍占两位。签名大小按对应引擎计入[缺口预算和续跑](p6f04-fill.md)。普通搜索可以复用同一评估的补全结果，复用不构成新的独立验证。

预览按生效规则的实际周期检查预热和同品种保护区。逐仓模式需要连续的同版本 1m 行情，缺失时阻塞，不能用高周期线虚构分钟路径。网页研究台可编辑方向、空头条件和风险参数，在映射库按方向筛选，在模拟页反手并回放。

## P8.4.6 · 一致性验收

运行 `uv run --locked pytest tests/unit/test_directional.py -ra`。测试以同一行情、数量、指令和成本逐笔对照 P7 日志，比较加速路径与逐分钟路径的成交、权益和回撤。还覆盖高周期预热保护、资金费、部分成交、反手拒单、强平、风险停止、保存与续跑、映射复用、封存和跨市场验证。批量规则仅在决策周期收盘后发出新指令，动态模拟可由交易员在中途事件后改变动作，两种决策过程可能产生不同结果。

### P6F 网页补全验收

`web_quant/tests/test_mapping_console.py` 同时检查旧版和反手模式。网页预览后申请预算 3，领取中暂停，恢复后由 CLI 续跑到累计 9 条。重启网页核对每条归属、事件游标、重复请求、保护区变化和重新预览。预览 ID 绑定计划所选的执行引擎。

可用以下命令复查实时覆盖。去掉 `--direction` 可测历史口径，也可以换成其他三个方向。

```bash
uv run --locked python -m benchmarks.fill_console --width 10 --windows 10 --direction reverse
```

本次 Linux 隔离验收使用合成 1m 行情和 5m 确认，五种模式各 1,000 个目标。每组 900 个目标与相邻留出段重叠，剩下 100 个可评估。另一个范围写入 3 条后，五组的实时覆盖总数和热力图计数均为 3。预热后每组取 20 次进程内 HTTP 请求，四种逐仓模式的 P95 在 6.9 至 14.7 毫秒之间。该指标仅反映此次条件下的覆盖查询，未包含网络、渲染或回测耗时。

## P8F02 · 账户指标口径 v1

回测、每折训练与验证、模拟和新归档均按账户权益统计。各段独立起算。净收益率与排名评分分开显示，运行中的 TPE 图只用训练评分。

| 字段 | 显示及计算 |
| --- | --- |
| `initial` / `final` | 期初与期末权益，单位 USDT。模拟未平仓按当时价格计入浮盈亏 |
| `net_pnl` | 净盈亏，期末权益减期初权益。手续费、资金费、强平罚金已体现在权益中，滑点已计入成交价 |
| `return_pct` | 净收益率，未舍入净盈亏除以期初权益再乘 100。金额保留 6 位，收益率保留 4 位 |
| `fees` | 手续费，累计实际成交手续费，模拟按挂单与吃单合计 |
| `max_drawdown_pct` | 最大回撤，逐点计算权益相对历史峰值跌幅的最大值，单位为百分数。逐仓采样分钟内价格路径，旧单多沿用原引擎采样 |
| `trades` / `fills` | 交易次数按仓位归零计，成交笔数按每次成交计。逐仓回测在 `isolated.fills` 保存成交笔数，模拟导出从逐轮成交重建交易次数 |

例如期初 1,000 USDT，成交毛利 12，手续费 2，资金费净支出 1，期末权益为 1,009，净盈亏 9，净收益率 0.9%。开仓后两次部分平仓至零共 3 笔成交、1 次交易。反手先平后开，新仓未平时只增加 1 次交易。空仓且无成交时净收益率为 0%，胜率显示为「—」。同一评估被多次复用时，运行进度按提交计，新增评估与复用分别统计。

### P8.5.1 补充核对项

| 字段 | 计量规则 |
| --- | --- |
| funding_paid / funding | 正数为净支出，负数为净收入。按结算前的带符号数量乘结算价及费率累计 |
| liquidation_penalties / penalties | 强平罚金单列。逐仓损失上限产生的 isolated_credit 记入该方向损益。费用不再从净收益中重复扣除 |
| liquidations / status | 强平记为 liquidated，风控停止为 risk_stop。期末仍有持仓的正常结算为 completed，末笔原因 end。forced_exit 不能单独用来统计强平 |
| reused / evaluation_id | 用评估 ID 去重后计独立计算量。相同区间的多种参数仍共享行情。经验样本按预注册采样，验证中的有效样本量另见 effective_n |

手算用例均以 1000 USDT 起算，忽略未列费用。以 100 买入 2，分别以 101、103 卖出 1，毛利 4，累计 3 次成交、1 次闭合交易。若以 100 买入 1，以 102 平多并反手开空 1，期末以 101 买回，费率 0.001，则 4 次成交、2 次闭合交易、毛利 3、手续费 0.405、净利 2.595。无成交时两种计数及费用均为零。带精度和结算价的手算验证见 [test_p85.py](../tests/unit/test_p85.py)。
