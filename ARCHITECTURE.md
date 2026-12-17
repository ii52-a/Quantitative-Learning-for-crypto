# QuantLab 工程结构

## 当前执行路径

```mermaid
flowchart LR
    A[quant CLI] --> B[Experiment 请求]
    B --> C[application.experiments.run]
    C --> D[TrialStore]
    D --> E[(SQLite 实验记录)]
    C --> K[application.backtest.prepare_batch]
    K --> I2
    K --> H
    C --> F[legacy.prepare]
    F --> G[合成基准或固定行情窗口与旧版 MACD]
    F --> I2[Snapshot / DuckDB]
    I2 --> J[Parquet 月分区]
    G --> H[Summary]
    H --> C
    C --> I[Trial JSON / JSONL]
```

| 位置 | 职责 |
| --- | --- |
| `src/quantlab/domain/experiments.py` | Pydantic 参数、场景、状态和输出契约。仅依赖标准库与 Pydantic |
| `src/quantlab/application/experiments.py` | 校验跨实验关系，协调批次、账户隔离、运行记录与终态 |
| `src/quantlab/infrastructure/settings.py` | 解析 YAML/JSON、工作目录和滚动 JSONL 日志 |
| `src/quantlab/infrastructure/store.py` | 参数化 SQLite 查询、分页及终态保护 |
| `src/quantlab/infrastructure/legacy.py` | 复用一批合成行情，为每个参数组创建独立策略与账户 |
| `src/quantlab/cli/` | Typer 命令、Schema 导出、输出格式、退出码 |
| `benchmarks/` | 固定样本、历史快照与性能基准 |
| `Data/`、`Strategy/`、`UI/`、`Config.py` | 兼容旧版业务、桌面端与历史数据布局 |
| `tests/unit/`、`tests/integration/`、`tests/regression/` | 领域和存储测试、跨进程 CLI 验证、迁移约束 |

旧策略支持显式传入指标核心和内存行情。省略时仍从旧 SQLite 获取行情。新 CLI 的实验路径复用同一批内存数据，不切换全局数据目录。历史基准仍会临时切换旧数据库路径，只作为独立命令运行。CLI 先配置 quantlab 日志，再延迟加载旧模块，旧桌面端保留原日志行为。

## 实验记录

`Experiment` 表达研究任务、来源、假设、父 ID 和候选参数。每个 `Scenario` 记录实际使用的数据、预热长度、策略、费用和成交规则。`scenario_id` 兼容 Phase 0 摘要，相同配置可重复执行。它只标识配置，不能代替源代码版本或独立交易凭证。

`Trial` 对应一次尝试，版本为 `quantlab.trial.v1`。数据库按 trial_id 存储完整 JSON，并按 study_id 建索引。父实验必须已完成且属于同一研究。执行前提交 running，执行后更新为 completed 或 failed，终态禁止二次写入。计算期间不持有数据库写事务。单个候选失败就停止当前批次，先前完成的记录仍可查询。手动中断在模拟阶段记为 failed / KeyboardInterrupt，强制杀进程可能留下 running。当前没有任务守护或自动恢复。

可视化端后续应复用相同的应用服务和 Schema，通过 study_id 取回一组记录，按 parent_trial_id 重建分支，按 origin 区分用户与 Agent。父节点仅表示参考关系。比较时应核对数据区间、预热和成交约定。机器学习搜索需要另行记录数据切分、目标函数、搜索空间和种子。

## 迁移边界

- 日期和可用时间遵守 [Phase 0](docs/phase0.md) 的 UTC 规则。合成样本标记 synthetic。
- PyQt5 是桌面和界面测试依赖，命令行 wheel 的基础安装无需图形环境。
- `workspace/`、`.venv/`、`.uv-cache/`、旧日志、IDE 文件和行情库不进入 Git。构建 wheel 只包含显式 Python 包、旧版必要模块与基准 JSON。
- `examples/legacy/` 保存早期学习代码，部分依赖已淘汰的接口，不能作为运行入口。历史文档和复现脚本保留在 `docs/history/` 与 `audit/`。


## Phase 2.1 数据路径

`domain/market.py` 定义时间、周期和 MarketInput，`data/sources.py` 提供文件、离线样本和公开网络输入。查询与回测通过 data.service.resolve 计算窗口，固定版本直接读快照。在线数据集按名称加补取锁，检查各来源缓存，再按 Binance、OKX、Bitget 顺序请求缺失分钟。交易所切换使用独立数据集。`data/bars.py` 负责 Polars 校验、聚合及可用时间对齐，`data/catalog.py` 管理版本清单、分区、原子发布和 DuckDB 查询。`data/service.py` 向 CLI 提供对齐查询，向 `infrastructure/legacy.py` 提供带预热段的连续窗口。兼容旧版实验的指纹，新行情实验记录 quantlab.market.v1 场景和清单版本。详细约定见 [数据操作指南](docs/phase2.md)。


## Phase 3 回测路径

`application.experiments.run` 选择实验引擎。新市场策略由 `application/backtest.py` 在固定清单上读取主周期与确认周期的独立预热，预先计算时间对齐索引，同批复用有容量上限的 EMA 缓存。数组计算穿越事件，逐个成交事件调用 PositionControl，每个候选独立建账。收盘盯市按持仓区间计算。规则与窗口进入 quantlab.market.v2 指纹。旧策略和基准显式启用历史模式。详见 [Phase 3](docs/phase3.md)。

## Phase 4 搜索路径

`domain/search.py` 定义声明式规则、计划和滚动窗口。CLI 调用 `application/plans.py` 生成计划，`application/search.py` 固定市场、分配进程并管理评估，`application/sampling.py` 按已提交的候选顺序提案。`application/rules.py` 使用 P3 共享的可用时间对齐和指标，所有成交仍通过 `backtest.execute`。`infrastructure/search_store.py` 按研究保存配置、逐候选检查点和最终测试。搜索记录使用独立存储，保留旧版 experiment/trial 的结构和可读性。详见 [Phase 4](docs/phase4.md)。

## P6.5 记录和报告

`application/records.py` 为 CLI 和 Web 组合时间线，研究、实验、验证、执行任务与归档报告具有独立的类型和标识。`infrastructure/records.py` 读取已有账本和任务索引，按来源与结果正文的 SHA-256 保存只追加的报告。查询与导出不调用策略评估器。工作区和 Web 任务目录统一由 `infrastructure/settings.py` 解析。参阅 [工作台说明](docs/phase6.5.md)。

## P6F01 评估映射

`domain/mapping.py` 规范化指标、规则和固定执行条件，`infrastructure/mapping.py` 保存在工作区的 SQLite 映射库中。`application/search.py` 只在开发段搜索中复用原始分折汇总，仍按当前计划评分和提交检查点。`application/exploration.py` 提供只读的离线覆盖分析和下一提案。详见 [P6F01](docs/p6f01.md)。

## P6F02.1–.3 策略与因子库

`domain/search.py` 定义因子语法、预热与跨周期约束。`domain/mapping.py` 规范化规则并生成表达式、策略、家族和评估摘要。`application/library.py` 在 CLI 与 Web 提交时展开固定版本的因子，提供策略比较和开发段信号相似度。`application/rules.py` 在原生周期上计算并按 K 线可用时间对齐。

`infrastructure/mapping_schema.py` 管理 SQLite v2 的因子依赖、策略、窗口、执行配置与分折报告，`mapping.py` 协调跨进程计算与复用，`registry.py` 负责版本注册和反查，`maintenance.py` 负责迁移和完整性校验。只有精确评估身份可以命中缓存。详见 [P6F02](docs/p6f02.md)。
