# Phase 4 · 自定义策略与可恢复搜索

> 独立多空条件、方向搜索、逐仓成本与风险约束请参阅 [P8.4.1–6](p8-directional.md)。

## 先跑通离线示例

在仓库根目录用 Python 3.12 执行 `uv sync --locked`。以下示例使用合成分钟行情，适合验证研究流程，不用于交易决策。需要隔离时先设 `export QUANTLAB_WORKSPACE=$(mktemp -d)`，续跑时保持这个目录不变。

```bash
uv run --locked quant data sample --dataset demo --json
uv run --locked quant schema strategy --json
uv run --locked quant schema search --json
uv run --locked quant search validate configs/search.yaml
uv run --locked quant search run --config configs/search.yaml --budget 4 --jsonl
uv run --locked quant search list --json
uv run --locked quant search run --study eth-rules --budget 8 --workers 2 --jsonl
uv run --locked quant search rank --study eth-rules --limit 3 --json
uv run --locked quant search inspect --study eth-rules --limit 2 --json
```

[示例](../configs/search.yaml) 有 12 个组合。预算是研究累计完成的不同候选数，第二次只新增 4 个。中断后按研究名续跑即可。用 `search inspect --study eth-rules --trial-id ID` 查看一条记录及完整展开的规则。确定结束探索时才执行以下命令。

```bash
uv run --locked quant search finalize --study eth-rules --json
```

这会用验证集第一名评估一次末尾测试段，并将该研究设为只读。重复执行返回原结果。即使预算未耗尽，执行此命令也会封存。没有符合交易门槛的候选时无法封存。若根据测试反馈重新研究，应留出新的未见数据，换研究名无法消除数据窥探。

## Agent 生成计划

```bash
uv run --locked quant search plan --study eth-explore --symbol ETHUSDT \
  --dataset eth-perp --interval 1m --confirm 5m --confirm 15m \
  --indicator macd --indicator rsi --indicator ema --indicator bb --indicator atr \
  --periods 6:16:2 --method tpe --seed 42 --budget 30 > plan.json
uv run --locked quant search validate plan.json
uv run --locked quant search run --config plan.json --jsonl
```

前两条只生成和校验计划。最后一条使用 [P2.1 行情解析](phase2.md)，首次执行可能联网。省略 dataset 时有 symbol 则使用小写交易对加 `-perp`，两者都没有则使用 demo。固定历史回放时在 market 中填入实际 dataset、version、interval 和 start，按需要指定 symbol。固定版本和本地导入需事先聚合所有用到的周期。每个周期要有 300 根预热。市场信息记录在返回值 market，包含实际来源、合成标记、版本和 UTC 毫秒边界。

生成器独立选择入场和退出分支，支持逗号列表和含末端的起点:终点:步长。EMA 用价格上穿和下穿，MACD 用柱穿零轴（快线 n、慢线 2n+2、信号 9），RSI 上穿 30 和下穿 70，布林带上穿下轨和下穿上轨，ATR 比较 n 和 2n 周期。重复 --confirm 加入各高周期收盘价高于 EMA20 的入场过滤。生成的 JSON 可直接编辑，改成任意合法规则。用户指定的研究应填写 origin=user 和相应 hypothesis。

## 规则语法

`quant schema strategy` 描述变量展开后的 entry 和 exit。可用 YAML 或 JSON。只运行一条自定义策略时省略 space。以下规则在 1m 收盘上穿 5m EMA 后尝试入场，RSI 超过 70 时退出。

```yaml
study_id: single
origin: agent
hypothesis: 查看跨周期突破的交易成本
market: {dataset: demo, interval: 1m}
strategy:
  entry: {op: cross_up, left: {indicator: close}, right: {indicator: ema, interval: 5m, period: 20}}
  exit: {op: gt, left: {indicator: rsi, period: 14}, right: 70}
```

- 左侧是序列，右侧可以是数字或另一序列。可选 gt、ge、lt、le、cross_up、cross_down。序列默认主周期，也可以指定任意更高周期。按可用时间对齐后计算穿越，连续相等延续此前非零符号。预热末根为首个决策提供前值。
- 序列支持 open、high、low、close、volume。ema、rsi、atr、bb_middle、bb_upper、bb_lower 需要整数 period（2 到 299）。EMA 以首段均值初始化。RSI 与 ATR 使用 Wilder 平滑，价格完全不变时 RSI 取 50。布林带采用总体标准差，外轨 deviations 默认 2。
- macd、macd_signal、macd_hist 分别是快慢线差、信号线、两者之差。可添加 `macd: {fast: 12, slow: 26, signal: 9}`。快线小于慢线，慢线与信号之和不超过 301。
- 组合节点形如 `{op: vote, minimum: 2, rules: [...]}`，也可用 all、any、not。只有 vote 使用 minimum，not 只接受一条子规则。允许嵌套。入场与退出重合时退出优先。沿用 [P3](phase3.md) 的单仓做多、下一开盘、成交费用、滑点和期末结算。
- 在任意值位置填 `"$变量名"`，在 space 用同名键列出候选值。可替换周期、阈值、比较符、指标对象或完整条件树。分支也可继续引用其他变量。拒绝循环引用、未知参数和未使用的轴。只支持声明式规则，不执行配置中的代码。
- 校验会展开全部组合。最多 32 个轴、50,000 个原始组合，每个展开模板最多 4096 个节点。按展开后规则的规范 JSON 哈希去重。未选分支的参数不会造成重复回测。等价的不同数学表达式仍可能算作不同规则。

## 数据切分和选择标准

默认 1,000 根训练、每折 500 根验证、两折、500 根最终测试，共 2,500 根正式行情。第 k 折（从 0 开始）从 k × validation 开始训练 train 根，随后验证 validation 根。各段独立开账，指标沿连续历史因果计算，不继承前段持仓或订单。最后一根产生的订单不会跨段成交。总长度最多 1,000,000 根。

每段分数为收益率减去 drawdown_weight 乘最大回撤，两者均用百分数。权重默认 1。候选需在每个验证段至少完成 min_trades 笔交易（默认 1），按各验证段分数的算术平均降序排名，同分按候选哈希升序。inspect 包括未入榜结果。每折保留费用、交易次数、回撤、持仓占比及期末结算标记。

- grid 按轴名排序，依次枚举各轴给定的顺序。random 用固定种子无放回打乱。两者支持 --workers 1 到 32。父进程按提案顺序写入，各子进程只读固定快照，按需计算并缓存指标。小批次通常用一个进程更快。
- tpe 使用 Optuna 分类分布，前 5 次为启动采样，重复建议从剩余候选中按种子顺序补位。只使用首个训练段的分数，防止后续滚动训练窗重叠早期验证段而影响提案。逐条反馈，使用一个进程。恢复时按已提交的顺序重建历史。
- 初次搜索固定完整窗口，搜索时只给求值器加载训练和验证行情。最后测试段不参与指标搜索、提案和排名。最终评估只计算胜出策略的测试表现。反复观察验证分数仍可能过拟合。
- 计划和结果位于工作区 search 目录的独立 SQLite 文件。每个研究同一时间只允许一个写进程。候选完成即提交，--jsonl 仅输出新提交。失败或中断时未提交的候选可重新计算。预算可提高，其他输入变化需新研究名。不同研究间不共享去重状态。复现实验需保留行情分区、清单、工作区和相同代码及依赖。

## 性能边界

当前采用 CPU 数组、每进程 48 项序列缓存和 Numba 编译的 Wilder 递推。首次编译和进程启动均有成本。4 核配额环境中以 100,000 个 float64 输入、周期 14，预热后取 5 次中位数，单次 Wilder 递推约 0.85 ms，原 Python 循环约 33 ms，结果数值一致。这是单个内核的测量。当前实例无可用 GPU，未测 GPU 端到端收益。后续应把行情传输、指标批量计算和 CPU 撮合都纳入同一基准。延续 P3 的模型限制，未模拟资金费率、强平、维持保证金或盘口深度。
