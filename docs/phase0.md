# Phase 0 · 旧版基准与迁移验收

> 本文记录当时的实现。旧运行入口、依赖与迁移范围以 [P6F03](p6f03.md) 为准。

基线来自 `d88e0fec4083765e288c4aa7231223f80bdb12ce`。本阶段保留旧版行情、策略、仓位、撮合与 PyQt5 运行代码。快照记录旧版实际行为，迁移测试单独定义目标行为。**合成行情只用来验证软件，不能用于评估策略收益。**

## 离线复现

在仓库根目录使用 Python 3.12。当前云环境可先执行 `source /workspace/crypto-venv/bin/activate`。其他环境可在独立虚拟环境安装以下已验证的直接依赖。完整锁文件留给工程重构阶段。

```bash
python -m pip install numpy==2.5.5 pandas==2.3.3 python-binance==1.0.38 requests==2.34.2 tenacity==9.2.1 python-dotenv==1.2.4 PyQt5==5.15.11 typing_extensions==4.16.0 pytest==9.2.0
python -m pytest -ra tests/regression tests/test_*.py
python -m benchmarks.phase0 snapshot
python -m benchmarks.phase0 bench --bars 10000 --repeat 5
```

运行无需密钥、联网或本地行情。策略与界面测试使用临时 SQLite，仅填充 ETHUSDT，保留 BTCUSDT 缺库路径。每次命令独立创建并清理临时库，拒绝覆盖同名文件。旧版日志仍写入忽略目录 `Logs/`。PyQt 测试默认使用 offscreen。

原始环境缺库时有 28 项通过、1 项失败、3 项跳过。临时行情使原有 32 项测试全部可执行。新增迁移目标在旧版上会报告严格 XFAIL，详见下表。运行 `python -m pytest --runxfail -q tests/regression tests/test_ui.py` 可直接查看差异，此命令在旧版应返回非零。

## 固定场景与对照

- [旧版输出](../benchmarks/baselines/d88e0fe.json) 使用 `synthetic-triangle-v1`，从 2025-01-01 00:00 UTC 开始，整数分构造的双周期波动与确定性扰动。使用 ETHUSDT 作为旧版查表标识。前 300 根预热，随后 2,000 根 30 分钟 K 线回测，MACD 12/26/9，初始 1,000 USDT，5 倍杠杆，费率 0.0004。
- 旧版按信号收盘价成交，开平仓费用均按开仓名义价值计算。共 64 笔，25 胜 39 负，期末 1015.09777 USDT。保存完整汇总、首尾交易、读回行情与逐笔账本的 SHA-256。交易时间统一为 UTC。快照对比不含机器时间、运行 ID 或耗时。
- [CPU 实测](../benchmarks/baselines/d88e0fe.cpu.json) 在 Linux x86_64、4 核配额、32 GiB 云实例上采集。每项先预跑一次，再取 5 次中位数。计时排除数据生成、进程启动与首次导入。各项独立测量，不能相加。跨机器比较前应在同机重跑。

| 操作 | 工作量 | 中位毫秒 |
| --- | --- | ---: |
| SQLite 查询、转 DataFrame、时间处理 | 10,300 根 | 40.202 |
| 1m 聚合为 30m，含内存 SQLite 写入 | 30,000 根分钟线 | 10.045 |
| MACD 计算与去空值 | 10,300 根 | 15.788 |
| 从 SQLite 读取到回测汇总，不含 CSV | 10,000 根正式行情 | 1273.112 |

性能不设固定毫秒断言。修改计算实现后先检查交易时间、数量和资金差异，再比较耗时。保留旧快照，新增版本独立存档，避免直接重写基准掩盖行为变化。

## Agent 与用户的同一条研究路径

`probe` 是离线协议样例，仅支持旧版单周期 MACD。候选参数由调用方提供。一个进程中按输入顺序去重，复用同一个临时库，每组使用独立账户。从 Phase 1 起，非默认参数通过显式传入 BaseMacd 实例配置。此适配器面向单进程串行测试，不能直接作为并发服务。

下面先记录用户指定的基准，再记录 Agent 围绕该基准探索的两个变体。

```bash
trace=$(mktemp)
python -m benchmarks.phase0 probe --study demo --origin user \
  --hypothesis "用户指定默认 MACD" --candidate 12,26,9 > "$trace"
parent=$(python -c 'import json,sys; print(json.load(sys.stdin)["trial_id"])' < "$trace")
python -m benchmarks.phase0 probe --study demo --parent "$parent" --origin agent \
  --hypothesis "只改变快线长度，观察交易次数和费用" \
  --candidate 8,26,9 --candidate 16,26,9 >> "$trace"
cat "$trace"
```

正常输出每行一个 JSON，完成一组立即刷新。调用方负责保存记录和校验父节点归属。参数错误返回 2，整批不启动。运行中某个候选报错时输出该候选的 failed 记录并以非零状态退出。日志走 stderr。默认 2,000 根，允许 30 至 1,000,000 根。三个周期为整数，2 ≤ fast < slow，signal ≥ 2，slow + signal ≤ 302，以容纳预热。

| 字段 | 共享语义 |
| --- | --- |
| study_id / trial_id / parent_trial_id | 一次研究、一次尝试、上一轮参考尝试。网页可以用这三个字段重建树。 |
| origin / hypothesis | 参数来源 user 或 agent，以及公开的研究假设。未来由网页发起的机器学习优化应另记优化器、搜索空间、目标、种子和数据划分。 |
| scenario / scenario_id | 固定行情、参数和执行约定及其规范 JSON 摘要。相同配置重跑保持相同摘要，每次 trial_id 独立。只在相同版本内去重。 |
| started_at / completed_at / status | UTC 时间与终态。当前记录 completed 或 failed。 |
| summary / error | 成功时为旧版统计，return_pct 与 win_rate 以百分数表示，费用与盈亏以 USDT 表示。失败时为异常类型与消息。 |

后续 CLI 负责快速提交与分析，网页负责显示探索树、组合条件、回放和优化比较。两端共用研究记录。自动搜索、持续任务、机器学习训练和网页呈现留待后续阶段。

## 迁移目标与数据规则

时间采用 UTC 毫秒，K 线区间为左闭右开。原始字段保留开盘时间、OHLC、成交量、成交额、成交笔数、主动买入量和收盘时间。旧库的 close_time 是区间结束前 1 毫秒。迁移后另记交易所、市场、交易对、周期、完整性、数据版本和 available_at。策略只读取已完整且 available_at 不晚于决策时间的数据。多周期按可用时间向后查找，每个收盘事件只消费一次。缺口显式报告，禁止静默补齐。

| 编号 | 旧版实测 | 迁移验收 |
| --- | --- | --- |
| C01 | 取消后按未处理的末尾价格 125 平仓 | 只按已处理末根价格 101 和对应时间结算 |
| C02 | 取消仍报告 5 根 | 只计已观察的 3 根，含首根上下文 |
| C03 | 生成信号的收盘价 100 成交 | 下一可成交开盘价 103 成交，末根无下一次开盘则不新开仓 |
| D01 | 缺少第 11 分钟仍写入首个 30 分钟桶 | 丢弃缺口桶，保留后续完整桶 |
| D02 | 指定起点后多取 300 根 | 起点前 300 根预热，起点起 200 根正式行情，预热不计收益 |
| A01 | 50 单位从 100 到 120，费用 4 | 线性合约按每次成交数量乘价格计费，合计 4.4，净盈亏 995.6 |
| A02 | 两次各投入 1000，均价 150 | 按数量 10 和 5 加权，均价 2000/15 |
| S01 | 负、零、零、正序列漏掉穿越 | 以最近非零符号判断，只触发一次 |
| U01 | 用户取消仍显示完成 | 单独展示取消状态，不能计入正常完成的排名 |

Phase 2 已修复 D01 和 D02，两项已转为正常测试。Phase 3 已将其余 7 项全部转为正常测试，保留目标断言。旧快照与 legacy.macd_long 显式使用历史撮合和费用规则。[新策略说明](phase3.md) 记录当前规则。MACD 初始值保留旧实现的独立参考点，另以 TA-Lib 0.8.4 对照第 300 号索引的预热值。未来数据扰动与追加测试分别检查历史指标、决策和已平仓交易，排除窗口末端的强制结算。

在强平、保证金、滑点、资金费率与同一根 K 线内的成交顺序明确并验证前，禁止将此基准解释为真实合约表现。
