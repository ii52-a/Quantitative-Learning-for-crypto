# QuantLab · 加密行情量化研究

**[P9F07 · 专业回测工作台与 Agent 可视化](docs/p9f07.md)**　左侧设置行情与参数，右侧查看报告、成交与日志。点顶栏「Agent 可视化」查看运行轨迹和参数散点。

**[P9F01–06 · 第一次回测与联合调参](docs/p9f01.md)**　Windows 便携包解压后双击 `Start.cmd`，点击「开始回测」。修改快线后再次回测，或选择「MACD + RSI 趋势确认」尝试联合调参。设置风险底线与预算后，从榜单选择「回填并复算」核对成交，再保存策略。合成示例仅用于学习操作。

**[P9.3 · 我的策略](docs/p9.3.md)**　保存指定候选，在同一工作区跨浏览器复现。按需解锁参数微调，保留父版本、差异和独立报告。

**跨窗口版本规则**　P10 前，所有窗口对旧框架的补齐、修复和复验始终使用 **P9.1F** 版本号。即使某个窗口已完成 P9.1F 或主线已进入 P9.2 及后续阶段，也继续追加或重开原台账条目，提交标注 P9.1F，不随主线升号。

**[P9.2 · 参数优化与前十名](docs/p9.2.md)**　按收益、回撤和交易样本筛选候选。可切换评分标准重排，查看落榜原因或用 CLI 续跑。

**[P9.0–1 · 回测工作台](docs/p9-workbench.md)**　[启动网页](web_quant/README.md) 后选择学习日期和策略，固定或搜索参数，查看权益、成交与验证结果。CLI 可用 `quant search desk --json` 获取同一参数契约。

**[P9 · 用户工作台与 Agent 自主研究规划](docs/p9.md)**　进入 P10 前，所有改动统一归入 P9。P9 之前所有阶段的遗留事项统一登记在 [P9.1F 遗留台账](docs/p9.1f.md)。下文保留已发布功能和当前运行方式，规划中的新功能按阶段验收。

**[P8.5F · 统一研究标准](docs/p85f.md)**　项目遵循“非必要不兼容”原则。

**当前版本有破坏性变更。** 实验、搜索、回放统一用 1m 逐仓撮合。使用新的空工作区，例如 `export QUANTLAB_WORKSPACE="$PWD/../quantlab-workspace-current"`。实验库、搜索库、补全库和报告库使用格式 2，映射库使用格式 3。旧库不升级、不合并，保持原目录不动。用 `uv run --locked python -m benchmarks.current` 可离线生成并验证[合成基线](benchmarks/baselines/isolated-macd.json)。

**[P8.5.1–5 · 工作区与合约研究标准](docs/p85.md)**　用 `uv run --locked quant workspace status --json` 核对 CLI、Agent 与网页路径。支持离线迁移、历史资金费、合约精度、研究暴露检查和模拟经验审计。[合成回归示例](configs/p85-contract.yaml)

**[P8F01 · 回测与调参](docs/p8f01.md)**　首页选择交易对和策略即可[运行回测](docs/screenshots/p8f01-single.png)或[机器学习调参](docs/screenshots/p8f01-tune.png)。[简版报告](docs/screenshots/p8f01-report.png)优先展示盈亏、收益率、回撤和交易次数。查看[启动方法](web_quant/README.md)。

**[P8.4.1–6 · 多空回测和逐仓风控](docs/p8-directional.md)**　研究台与 Agent 可分别配置开多、平多、开空、平空，在同一份行情中比较仅多、仅空、双向和反手。支持按方向预览缺口、补全、复用和回放。[四方向搜索示例](configs/p8-directional.yaml)

**[P8.1–P8.4 · 模型接力与经验验证](docs/phase8.md)**　模拟中按需查看长周期事实、相似历史与经验证的条件统计。模型可独立决定是否参考。支持登记研究、逐轮复盘和会话对照。查看[示例配置](configs/p8-relay.yaml)。

**[P7 · 历史行情动态模拟](docs/p7-practice.md)**　在「交易模拟」手动推进或交给 Agent 逐轮决策。支持事件提前唤醒、固定快照复算和报告归档。查看 [工作台截图](docs/screenshots/simulation.png) 与 [原始要求](docs/phase7.md)。

**[P6F04.5.5 · 网页补全任务](docs/p6f04-fill.md#网页补全)**　在「更多工具 → 补全预览」核对缺口，设置预算后提交。在[补全任务](docs/screenshots/fills.png)查看 CLI 和网页进度、下钻参数、暂停、续跑或取消。查看 [F04.6 验收记录](docs/p6f04-acceptance.md)。

**[P6F04.5.3–.4 · Agent 补全控制与恢复](docs/p6f04-fill.md#agent-操作流程)**　用 `quant mapping list --json` 发现任务，按序号跟踪事件、暂停或取消。支持缺口建议、空间和耗时估算、资源压力降并发及显式启动的故障接管。

**[P6F04.5.1–.2 · 范围保存与自动补全](docs/p6f04-fill.md)**　用 `quant mapping plan --study NAME --save --json` 保存范围，再用 `quant mapping fill --scope SAVED_ID --max-new 100 --jsonl` 按新增评估预算补缺。支持网格、轮转和低覆盖优先，可按运行 ID 查询和续跑。

**[P6F04.3–.4 · 映射库与缺口预览](docs/p6f04-mapping.md)**　在「映射库」按时间和策略家族浏览开发段评估，或按两个参数查看[覆盖热力图](docs/screenshots/coverage.png)。Agent 可用 `quant mapping plan --study NAME --json` 核对全局缺口。预览不会下载数据、回测或封存研究。


**[P6F04.1–.2 · Agent 运行](docs/p6f04.md)**　在「更多工具 → Agent 运行」查看 CLI 和网页搜索、批量实验与续跑。Agent 执行时加 `--actor agent`，用 `quant runs list --json` 获取运行 ID。可查看[桌面时间线](docs/screenshots/runs.png)和[手机页面](docs/screenshots/runs-mobile.png)。

[F02.4 百万映射实测](docs/p6f02-4.md) 比较了精确查重、日期翻页、并发复用和 DuckDB 分析。

**[P6F03 · 第三代独立运行](docs/p6f03.md)**。当前版本 0.3.0 只提供 QuantLab CLI 和 [Web 研究台](web_quant/README.md)。首次升级请重新同步依赖并构建前端。工作区只读取当前格式的实验和报告。

[P6F02.1–.3 策略库与自定义因子](docs/p6f02.md) 支持跨周期因子和策略去重。Agent 可以按指标反查、导出策略、比较家族和开发段信号。可直接运行[因子定义](configs/factor-strength.yaml)和[搜索示例](configs/search-factor.yaml)。

[P6F01 交易所式研究台](docs/p6f01.md) 的 K 线与近期行情已移至「行情中心 → 行情看板」。Agent 可用 `search coverage`、`search next` 和 `search lookup` 查覆盖率、预览提案和追溯已复用的计算。[桌面截图](docs/screenshots/terminal.png) · [手机截图](docs/screenshots/terminal-mobile.png)

[P6.5 研究工作台](docs/phase6.5.md) 支持网页导入行情、检查缺口、创建策略版本、固定快照回测与候选对比。CLI 和网页可以共同检索[研究记录](docs/screenshots/records.png)，按当时的结果归档和下载报告。查看 [界面截图](docs/screenshots/overview.png) 和 [启动方法](web_quant/README.md)。

[P6 性能与鲁棒性](docs/phase6.md) 支持逐笔性能对照、Pareto 排名、参数邻域与费用冲击、留出区间复用审计和跨市场独立验证。参阅 [基准实测](benchmarks/baselines/p6.cpu.json) 和 [压力情景配置](configs/robustness.yaml)。

P5 统一研究工作台支持 CLI 与 Web 接力搜索、条件树编辑、候选对比、固定版本回放和封存。参阅 [Web 启动与使用](web_quant/README.md)和 [P5 跨端实验](docs/phase5.md)。

[Phase 4](docs/phase4.md) 支持自定义跨周期规则、网格和随机搜索、Optuna TPE、滚动验证与断点续跑。[配置示例](configs/search.yaml) 展示如何搜索完整的信号分支。

Phase 3 提供多周期 MACD 回测、版本化行情目录、跨周期查询和面向 Agent 的实验 CLI。用一份配置提交多组 MACD 参数，保存每组的输入、汇总和父实验 ID，下一次运行可接着上次记录继续探索。

CLI 可导入 SQLite、CSV，生成离线示例，或按需获取合约分钟线。查询和回测优先读本地缓存，缺失时依次尝试 Binance、OKX、Bitget。MACD 实验支持 `macd.long`、`macd.short`、`macd.both` 和 `macd.reverse`，自定义规则通过 `search run` 运行。

## 标准分支

`main` 是后续开发、验证和发布的统一基线，包含 P6F 映射与补全、P7 历史交易模拟、P8 经验参考和多空策略研究。

## 快速开始

安装 Python 3.12 和 [uv](https://docs.astral.sh/uv/)，在仓库根目录执行以下命令。依赖安装完后，以下合成实验无需联网或 API 密钥。

```bash
uv sync --locked
uv run --locked quant doctor --json
uv run --locked quant capabilities --json
uv run --locked quant config validate configs/default.yaml
uv run --locked quant experiment run --config configs/default.yaml --jsonl
uv run --locked quant experiment list --study macd-demo --json
```

[示例配置](configs/default.yaml) 在相同的 2,000 根合成 K 线上比较三组快线周期。每次执行创建新的 trial。默认参数 12/26/9 应得到 64 笔交易，完整统计可与[升级前的第三代基准](benchmarks/baselines/p6-macd.json)核对。

仅运行 CLI 可用 `uv sync --locked --no-dev`，随后使用 `uv run --locked --no-dev quant`。未指定行情时，实验会在当前工作区创建或复用固定的合成 1m 快照。合成结果仅用于软件验证。

## 行情管理和多周期分析

```bash
uv run --locked quant data sample --dataset demo --json
uv run --locked quant data validate --dataset demo --json
uv run --locked quant data query --dataset demo --interval 5m --align 15m --align 1h --limit 3 --json
uv run --locked quant experiment run --config configs/market.yaml --jsonl
```

查询最近 10 根已收盘的 ETHUSDT 永续合约分钟线，再自动补足回测窗口。首次使用新数据集时传入 `--symbol`，已有交易所数据集可省略。

```bash
uv run --locked quant data query --dataset eth-perp --symbol ETHUSDT --limit 10 --json
uv run --locked quant experiment run --dataset eth-perp --symbol ETHUSDT --bars 60 \
  --study eth-example --origin agent --hypothesis "检查近期分钟线的成交次数" --jsonl
```

[Phase 2.1 操作指南](docs/phase2.md) 包含 SQLite 导入、CSV 格式、下载与补缺、历史版本回放和性能测量。示例保存在本地工作区，数据可供后续实验复用。

## 多周期策略

```bash
uv run --locked quant data sample --dataset demo --json
uv run --locked quant experiment run --config configs/multiframe.yaml --jsonl
```

[多周期配置](configs/multiframe.yaml) 使用 1m 主周期和 5m、15m 入场确认。支持 `--mode all` 或 `--mode any`，同一批次复用行情窗口、周期对齐和 EMA。每个周期独立预热 300 根。成交、滑点、回撤口径和模型限制见 [Phase 3 指南](docs/phase3.md)。

## 继续探索

```bash
parent=$(uv run --locked quant experiment run --config configs/default.yaml \
  --candidate 12,26,9 --json | python -c 'import json,sys; print(json.load(sys.stdin)[0]["trial_id"])')
uv run --locked quant experiment run --study macd-demo --origin agent \
  --parent "$parent" --hypothesis "只调整信号周期，比较费用和交易次数" \
  --candidate 12,26,5 --candidate 12,26,12 --jsonl
uv run --locked quant experiment inspect "$parent" --json
```

`--candidate` 可重复指定，替换文件中的整组候选。其余显式选项逐项覆盖文件。只指定父 ID 会建立关联，参数和行情长度仍由当前请求决定。每个批次先校验，再依次执行去重后的候选。

实验索引保存在仓库根目录的 `workspace/experiments.sqlite3`，结构化日志保存在 `workspace/logs/quantlab.jsonl`。CLI、Agent 和网页从任意目录启动均按仓库根目录解析相对路径。独立安装包默认使用 `~/.quantlab/workspace`。多份安装共享数据时请指定相同的绝对路径 `QUANTLAB_WORKSPACE`。变更后重启服务，用 `quant capabilities --json` 核对网页研究记录顶部的路径。旧数据库不会自动搬迁或合并。不要在假设或配置中填写密钥。

## 验收与文档

```bash
uv run --locked pytest -ra
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked quant data sample --dataset demo --json
uv run --locked quant benchmark search --config configs/benchmark-p6.yaml --workers 2 --repeat 1 --json
```

- [Agent 操作与开发约定](AGENTS.md)
- [模块依赖、数据和实验生命周期](ARCHITECTURE.md)
- [当前基线与复算步骤](docs/p85.md#当前合成验收)
- [原项目学习记录](docs/history/learning.md)
- [P4.1 工程整合计划与 P5、P6 展望](docs/phase4.1.md)
- [P5 统一研究工作台与验收记录](docs/phase5.md)
