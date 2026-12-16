# 公开参数参考库

收集日期：2026-11-13。5 个 JSON 可由桌面端和 Web 端的「加载参数」读取。

这些是有公开来源的指标设置，尚未在本项目的 ETHUSDT 数据上验证收益，也没有经过独立样本测试。文件名和名称不表示收益排名。完整来源、适配规则和本地假设保存在各 JSON 的 reference_metadata 中。

| 文件 | 指标设置 | 实际使用的项目策略 |
| --- | --- | --- |
| 01_macd_12_26_9.json | MACD 12/26/9 | MACDStrategy，仅做多，柱值过零开平仓 |
| 02_bollinger_20_2.json | 布林带 20/2 | BollingerBandsStrategy，下轨回归开多、上轨回归平多 |
| 03_bollinger_10_1_9.json | 布林带 10/1.9 | 同上，较短观察窗口 |
| 04_bollinger_50_2_1.json | 布林带 50/2.1 | 同上，较长观察窗口 |
| 05_rsi_14_30_70_bollinger_20_2.json | RSI 14，阈值30/70；布林带20/2 | MeanReversionStrategy，本地组合规则 |

## 统一的本地回测假设

- ETHUSDT、30分钟K线、10000根K线、初始资金10000。这些选择用于方便比较，不是来源对该市场或周期的推荐；指标周期的单位是K线根数。
- 1倍杠杆、10%仓位；不设额外固定止损和止盈，按策略信号退出。
- 手续费率0.0004，即每次成交0.04%，开平仓分别计费；滑点0.0001，即0.01%。这些是配置假设，需按实际交易费用调整。
- 保存参数不会启动回测或实盘，也不会请求行情。

## 来源和适配边界

- [Fidelity MACD](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/macd)：支持12/26/9和交叉信号解释。
- [John Bollinger 官方规则](https://www.bollingerbands.com/bollinger-band-rules)：规则9和11支持20/2、10/1.9、50/2.1。官方也指出单纯触轨不能独立视作买卖信号；本项目实际执行的是已有的轨外回归规则。
- [StockCharts RSI](https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/relative-strength-index-rsi)：支持14周期和30/70阈值。RSI与布林带的组合入场条件属于本项目实现，来源未验证这套组合的收益。

当前均值回归入场要求：前根RSI<30、本根RSI>30，并且本根收盘价仍在布林下轨或以下。此交集可能很少出现；没有交易并不表示参数文件加载失败。

建议在相同数据区间、手续费和仓位下比较交易次数、扣费后收益、最大回撤，再用不重叠的独立区间验证。
