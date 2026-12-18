# QuantLab Agent 指南

在仓库根目录使用 Python 3.12 和 uv。执行 `uv sync --locked` 安装完整开发环境。仅变更依赖时才更新 `pyproject.toml` 并执行 `uv lock`。

## 阶段归属

**跨窗口版本规则**　P10 前，所有窗口对旧框架的补齐、修复和复验始终使用 **P9.1F** 版本号。即使某个窗口已完成 P9.1F 或主线已进入 P9.2 及后续阶段，也继续追加或重开原台账条目，提交标注 P9.1F，不随主线升号。

- 正式进入 P10 前，所有改动统一归入 [P9](docs/p9.md)，包括功能、修复、重构、配置、数据契约、测试、文档、构建、依赖和 CI。
- P9 之前所有阶段的遗留缺陷、未完需求、旧路径和技术债统一归入 [P9.1F 遗留台账](docs/p9.1f.md)。旧编号仅追溯来源。阻断项可提前修复，仍登记在 P9.1F。
- P9 新能力和本阶段引入的回归归对应子阶段。混合任务分别标注遗留编号与新增阶段。变更说明写明归属和验证结果，更新相关台账。规划中尚未交付的命令不能当成可用接口。

## 项目标准

- **非必要不兼容。** 默认只维护当前契约，修改时同步更新核心、CLI、Web、配置、测试和文档。仅在有明确需求时保留最小兼容范围，并记录原因、适用范围和移除条件。
- 遇到不支持的持久化格式，明确拒绝并保留原件。新建空工作区验证，禁止覆盖用户数据或把旧结果当作新基线。同版本备份与恢复也要校验格式。
- 缺少实现时直接补齐当前实现。缺少回归材料时生成可复现的合成样本并标注来源，禁止冒充真实行情或历史实测。用 `uv run --locked python -m benchmarks.current` 复算[当前基线](benchmarks/baselines/isolated-macd.json)。

## P9.3 策略版本

使用 `quant search save --study NAME --trial-id TRIAL --name TITLE --request-key KEY --json` 保存已完成的候选。重试沿用请求键。用 `search versions` 和 `search version ID` 查找版本，`search reproduce ID --force` 复算开发段，`search tune ID FILE --json` 生成微调计划。参阅[策略版本指南](docs/p9.3.md)。禁止用榜单序号充当持久标识。分开汇报复用、复算和测试期模拟。

## 运行研究

1. 用 `uv run --locked quant capabilities --json` 发现可用功能。用 `quant schema experiment --json`、`quant schema trial --json` 和 `quant strategy list --json` 查看约束。下文省略命令前缀 `uv run --locked`。
2. 用 `quant experiment list --study NAME --limit 50 --offset 0 --json` 检查已有结果，列表按新到旧分页。用 `quant experiment inspect TRIAL_ID --json` 读取具体记录。
3. 使用 `configs/default.yaml` 作为模板。用户指定的参数标记 origin=user，Agent 提出的新候选标记 origin=agent。保留用户约束，在 hypothesis 记录可展示的研究目的，避免写入秘密或私密上下文。
4. 用 `quant config validate FILE --json` 校验。执行 `quant experiment run --config FILE --jsonl`，同轮尽量批量提交。每行返回一个完成的候选。通过 `--study NAME --parent TRIAL_ID` 接续同一研究中的已完成实验，显式传入本轮参数。参考 [README](README.md) 的完整示例。
5. 汇报试验 ID、变动参数、费用和交易数。未指定 market 时使用合成基准。报告数据来源、版本与 synthetic 标记，不得根据合成结果推荐真实交易参数。return_pct 和 win_rate 使用百分数，价格、盈亏和费用以 USDT 计。

输出默认为缩进 JSON，`--json` 为紧凑 JSON，`experiment run --jsonl` 为逐条输出。CLI 错误对象写入 stderr。退出码 0 表示成功，1 表示运行错误，2 表示参数或配置错误，3 表示文件或实验不存在，130 表示中断。批次出错后先查已有记录，避免整批重跑。跨进程用相同工作目录或 `QUANTLAB_WORKSPACE`。

## P9.0–1 工作台

用 `quant search desk --json` 获取参数约束，用 `quant search desk --config configs/p9-desk.yaml --json` 检查本地 demo 的日期、组合数和固定计划。只把返回的 `plan` 交给 `search run`。工作台默认没有封存段，显式留出至少 30 根才可封存。操作和回归入口见 [工作台指南](docs/p9-workbench.md)。

## P6F04 运行跟踪

Agent 调用 `search run` 或 `experiment run` 时加 `--actor agent`，包括按用户参数执行和续跑。配置中的 `origin` 仍表示提案来源。使用 `quant runs list --study NAME --json` 查运行 ID，`quant runs watch RUN_ID --after SEQ --jsonl` 读取增量事件。共享工作区可在网页「更多工具 → Agent 运行」查看假设、参数、历史尝试和开发段结果。详情见 [F04](docs/p6f04.md)。

## P6F04 映射库

用 `quant mapping browse --view stats --json` 查看已有评估。用 `quant schema scope --json` 检查范围，用 `quant mapping plan --study NAME --json` 查看固定研究的全局覆盖，用 `--jsonl` 获取逐项结果并核验最后的 summary。区分待算、阻塞与受保护目标。预览不会执行补全。详见 [F04.3–.4](docs/p6f04-mapping.md)。

需要执行补全时，在预览中加 `--save` 并记录 `saved_id`。用 `quant mapping fill --scope SAVED_ID --max-new N --request-key KEY --jsonl` 启动，保存首行的 run_id。重发同一请求使用原键。用 `quant mapping status RUN_ID --json` 核对状态，`quant mapping resume RUN_ID --max-new N --jsonl` 按累计新增预算续跑。先检查保护区、数据和已有预算，不要把普通搜索预算与补全次数相加。详见 [补全指南](docs/p6f04-fill.md)。

用 `quant mapping scopes --json` 和 `quant mapping list --json` 查找范围与任务。用 `mapping gaps`、`mapping estimate`、`mapping suggest` 加 `--scope SAVED_ID --json` 查看候选和成本。建议不会领取任务。用 `mapping watch RUN_ID --after SEQ --jsonl` 跟随事件，保存最后处理的序号。`mapping pause RUN_ID` 可续跑，`mapping cancel RUN_ID` 终止该任务。用 `mapping recover` 接管当前工作区失去协调进程的运行，`--follow` 会持续检查。运行前核实工作区和范围。预算耗尽或主动停止的任务不会被自动续跑。

网页「更多工具 → 补全任务」和 CLI 使用同一工作区账本。用 `mapping status RUN_ID --json` 核对累计新增和在途数量，`channel` 指最初发起端。网页的全库覆盖还包含其他任务的新增。交接时提供 `run_id` 和 `saved_id`，避免重复启动。详见 [F04.6 验收](docs/p6f04-acceptance.md)。

## Phase 2.1 行情

- 先用 `quant data list --json` 和 `quant data inspect --dataset NAME --json` 发现数据。按 [数据操作指南](docs/phase2.md) 验证基础和目标周期。validate / repair 检出缺口时退出码 4，报告写入 stdout。
- 使用 `quant schema market --json` 检查选择器。比较多组参数时固定相同的 dataset、interval、version、start 和 bars。需要预留 300 根连续预热行情。
- 本地 CSV 和 SQLite 导入不会修改原文件。新交易所数据集用 --dataset NAME --symbol ETHUSDT 自动建库。download、query 和 experiment run 缺行情时按 Binance、OKX、Bitget 顺序获取，记录返回的实际 dataset、source 和版本。update 和 repair 保持原交易所。固定版本时离线回放。不要将网络失败当作空行情或改用未标记的模拟数据。

## Phase 3 多周期研究

使用 [多周期示例](configs/multiframe.yaml) 和 [回测契约](docs/p8-directional.md)。每个周期独立预热 300 根。比较实验时固定实际来源和版本，报告确认模式、杠杆、费率、滑点、最大回撤、持仓比例和是否强制结算。所有方向共用逐仓分钟撮合。

## P8.4.1–6 多空与逐仓

通过 `quant capabilities --json`、`quant schema strategy --json` 和 `quant schema risk --json` 检查当前能力。MACD 实验支持 `macd.long`、`macd.short`、`macd.both`、`macd.reverse`。自定义搜索设置 `strategy.direction` 并按需独立定义 `short_entry`、`short_exit`。比较方向时统一使用逐仓引擎、相同的成本和连续 1m 快照。报告各方向净损益、资金费假设、强平及风控停止情况，区分映射复用与新评估。参阅[执行规则](docs/p8-directional.md)和[四方向配置](configs/p8-directional.yaml)。

## 修改项目

- 除非用户另有说明，每次完成修改并验证后，自动提交本次任务的变更，推送到当前分支对应的远端分支并核对远端提交号。保留其他未提交改动。若远端有并发更新，先整合并复验，禁止强推。
- 先读 [架构](ARCHITECTURE.md) 和 [当前验收](docs/p85.md)。新逻辑放入 `src/quantlab/` 相应模块，CLI 只负责输入输出。避免在前端或 CLI 重写收益算法。
- 行情、实验记录、密钥和本机日志留在忽略目录。保留用户数据。需要隔离实验时指定临时的 `QUANTLAB_WORKSPACE`。
- 新增行为要有测试。运行 `uv run --locked pytest -ra`、`uv run --locked ruff check` 和 `uv run --locked ruff format --check`。Ruff 目前覆盖新模块及单元、集成测试。
- 修改成交口径必须说明原因，复核逐笔和汇总差异，更新当前验收基线并保留历史快照。

## Phase 4 自定义策略搜索

先用 `quant search list --json` 检查工作区。按 [P4 指南](docs/phase4.md) 用 `search plan` 生成 JSON 或编写 YAML，检查 `schema strategy` 和 `search validate FILE`。用 `search run --config FILE --actor agent --jsonl` 启动，`search run --study NAME --actor agent --budget N --jsonl` 按累计预算续跑。通过 `search rank` 和 `search inspect` 比较验证结果。确定结束研究后才用 `search finalize`，它会封存该研究。区分训练、验证与最终测试结果，报告市场版本、来源、合成标记、交易成本和风险。不要根据测试反馈在相同留出数据上调参。

## Phase 6 性能与鲁棒性

使用 [P6 指南](docs/phase6.md)。通过 `quant benchmark search --config configs/benchmark-p6.yaml --workers 2 --repeat 3 --gpu --json` 在本地 demo 快照上比较性能和账本摘要。设备不可用时明确报告未验证。用 `quant search robustness --study NAME --config configs/robustness.yaml --json` 检查开发段，以 `quant search audit --study NAME --json` 排查区间复用。确认结束研究后才封存。独立标的测试使用 `quant search verify --study NAME --dataset DATASET --version VERSION --from UTC --json`，会保存验证记录。分开汇报训练、验证、封存和跨市场结果，保留真实来源与合成标记。
