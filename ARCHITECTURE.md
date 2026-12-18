# QuantLab 工程结构

**[P8.5F · 统一研究标准](docs/p85f.md)**　项目遵循“非必要不兼容”原则。

## 运行边界

从 [P6F03](docs/p6f03.md) 起，产品由 `quantlab` 和 `web_quant` 两个 Python 包组成。领域模型、行情、回测和持久化由 QuantLab 负责。FastAPI 管理 Web 任务，React 提供交互。CLI 和 Web 都使用同一套应用服务。

```mermaid
flowchart TD
    CLI[quant] --> A[application]
    UI[React] --> API[FastAPI]
    API --> Worker[独立工作进程]
    Worker --> A
    API --> A
    A --> D[domain]
    A --> M[data]
    A --> S[infrastructure]
    M --> P[Parquet 与 DuckDB]
    S --> Q[SQLite 与任务日志]
```

| 模块 | 职责 |
| --- | --- |
| `src/quantlab/domain` | 实验、行情、搜索与因子的输入契约，规范化与身份计算 |
| `src/quantlab/data` | 行情校验、补缺、时间对齐、不可变快照和合成数据 |
| `src/quantlab/application` | 账户结算、实验、规则评估、搜索、跨市场验证、回放及报告 |
| `src/quantlab/infrastructure` | 工作区、压缩审计日志、实验与研究账本、映射库、迁移 |
| `src/quantlab/cli` | 参数解析、命令发现、JSON 和 JSONL 输出 |
| `web_quant/backend` | API、任务调度、取消、故障恢复和只读历史结果 |
| `web_quant/frontend` | 交易所式总览、规则编辑、行情、研究、回放与归档 |
| `benchmarks` | 参考快照与离线性能脚本，生产包不依赖该目录 |

## 回测与数据

`experiments.run` 执行 MACD 四种方向。省略 market 时，`data.sources.experiment_sample` 为本批次固定一份合成 1m 行情。提供 market 时按 [行情契约](docs/phase2.md) 读取指定来源和版本。任何在线请求失败都不会触发合成行情替换。只读导入 SQLite 时要求标准表名和周期。

实验、搜索和回放在 `application.directional.execute` 汇合。仅多、仅空、双向和反手使用同一套逐仓规则。决策基于已收盘的主周期，撮合需要连续分钟线。优化路径与逐分钟参考路径核对成交、权益、回撤和汇总。更改成交、指标或对齐语义时同步升级评估身份。

`TrialStore` 每次执行分配独立的 trial ID。实验只使用 `quantlab.trial.v2` 与 `quantlab.market.v3`。`infrastructure/research_schema.py` 原子初始化实验库、搜索库、补全库和报告库，四者的 SQLite user_version 均为 2，拒绝其他版本。研究按 study ID 独立保存候选、预算和最终封存结果。全局映射只共享开发段计算。独立研究仍保留分折汇总副本，归档报告保留生成时的正文。

## P6.5 记录和报告

`application/records.py` 为 CLI 和 Web 组合时间线，研究、实验、验证、执行任务与归档报告具有独立的类型和标识。`infrastructure/records.py` 读取已有账本和任务索引，按来源与结果正文的 SHA-256 保存只追加的报告。查询与导出不调用策略评估器。工作区和 Web 任务目录统一由 `infrastructure/settings.py` 解析。参阅 [工作台说明](docs/phase6.5.md)。

## P6F01 评估映射

`domain/mapping.py` 规范化指标、规则和固定执行条件，`infrastructure/mapping.py` 保存在工作区的 SQLite 映射库中。`application/search.py` 只在开发段搜索中复用原始分折汇总，仍按当前计划评分和提交检查点。`application/exploration.py` 提供只读的离线覆盖分析和下一提案。详见 [P6F01](docs/p6f01.md)。

## P6F02.1–.3 策略与因子库

`domain/search.py` 定义因子语法、预热与跨周期约束。`domain/mapping.py` 规范化规则并生成表达式、策略、家族和评估摘要。`application/library.py` 在 CLI 与 Web 提交时展开固定版本的因子，提供策略比较和开发段信号相似度。`application/rules.py` 在原生周期上计算并按 K 线可用时间对齐。

`infrastructure/mapping_schema.py` 管理 SQLite v3 的因子依赖、策略、窗口、执行配置与分折报告，`mapping.py` 协调跨进程计算与复用，`registry.py` 负责版本注册和反查，`maintenance.py` 负责版本和完整性校验。只有精确评估身份可以命中缓存。详见 [P6F02](docs/p6f02.md)。

## P6F04.1–.2 运行追踪

`infrastructure/activity.py` 管理工作区 `activity.sqlite3` 和每次调用的独立运行锁。搜索、实验服务写入开始、快照和结束事件。搜索检查点与实验状态在各自原库的事务中追加 `run_outbox`，定期投递，结束前同步排空。活动库的事件、评估引用和运行计数在同一事务中更新，再确认删除来源队列项。恢复时通过事件键去重。运行锁只判定调用是否仍然存活，研究写权限仍由 `SearchStore.writer` 管理。

CLI 的 `runs` 命令与 `web_quant/backend/runs.py` 共用查询。React 研究台通过增量轮询获取事件，评估抽屉使用已有映射查询。详见 [F04](docs/p6f04.md)。

## P6F04.3–.4 映射浏览和范围预览

`infrastructure/atlas.py` 从同一 SQLite 读事务增量导出窗口、策略、执行配置和评估。原子发布的 Parquet 清单供 `application/atlas.py` 用 DuckDB 查询。明细和别名仍查 SQLite。浏览缓存可重建，搜索和补全预览均不据此跳过候选。

`domain/scope.py` 定义有限范围。`application/coverage.py` 固定本地行情、因子和计划，复用策略身份与评估上下文，检查预热和留出区间，按精确评估 ID 分批查询主库。CLI 可流式输出，Web 由 JobManager 启动可取消的进程，将逐条结果保存在任务目录。行为和限制见 [映射库指南](docs/p6f04-mapping.md)。

## P6F04.5.1–.2 有限范围补全

`application/fill.py` 与预览共用规范化范围，在一次运行中按窗口、家族、策略位置分片。普通搜索与补全通过 `application/search.py` 的 `development_report` 共用开发段信号和分折计算。补全协调进程按顺序取得 `MappingStore` 的锁，在区间登记锁内复核留出、预占预算和登记占用。计算在事务外进行，子进程无写入权。

`infrastructure/fills.py` 管理工作区的 `fills.sqlite3`。主库在第一次补全写入时增加可选的 `evaluation_receipts` 表，使用当前评估身份和普通搜索读写契约。每次首次写入与凭据原子提交，账本按领取令牌结算。恢复时先在评估锁内对账，再重新检查全局缺口。备份和恢复要求见[补全指南](docs/p6f04-fill.md)。

## P6F04.5.3–.4 控制与恢复

`cli/fills.py` 通过 `application/fill.py` 控制任务，`application/fill_planning.py` 与执行器复用相同的规范化、缺口清单和调度顺序。控制请求与领取共用账本短事务，暂停、取消不向 PID 发信号。任务使用本机进程锁验证唯一协调者。恢复命令仅接管持久状态仍在运行或等待控制、且无法发现持锁者的任务。主动中断须显式恢复。

`infrastructure/fill_resources.py` 按批检查空间、锁等待和读取延迟，调整在途计算数。映射主库的 `fill_storage` 在写入评估的同一事务中记录累计计费字节，超限时整体回滚。独立任务库的 `fill_runtime` 保存运行指标、预算与接管次数。两个表均按需增加。指标口径见[补全指南](docs/p6f04-fill.md)。

## 多空研究与逐仓模拟

[方向策略](docs/p8-directional.md)在领域层选择生效的多空规则和参数。`application/directional.py` 将四路收盘信号转换为下一开盘指令，与 P7 共用 `application/paper.py` 的逐仓撮合、资金费及风险处置。批量路径可跳过经检查无事件的分钟，逐分钟参考路径用于回放和一致性校验。

P6F 的搜索、覆盖预览、补全与维护使用同一评估上下文。逐仓引擎版本和规范化风险参数计入上下文，方向与生效规则计入策略。SQLite 保存权威映射和信号，DuckDB 从可重建的 Parquet 投影按方向查询。所有方向使用每根四位的信号。

## P6F04.5.5 网页补全

`web_quant/backend/fills.py` 通过预览 ID 校验范围配置、计算引擎与留出保护版本。Web 只协调显式提交和续跑的任务，执行与 CLI 共用 `fill.enqueue`、`run_fill` 和 `control`。作业管理器继续负责只读预览，补全运行 ID、状态和序号以 `fills.sqlite3` 为准。发起端写入首条事件。

`application/fill_view.py` 为当前精确范围建立一个临时 SQLite 明细索引。首次枚举前读取映射高水位，随后按主库自增 ID 增量合并已提交且有报告的评估。变更保护区、切换范围、替换主库或手动复核会重建索引。逐项状态按运行 ID 关联领取和结算，页面只展示开发段结果。索引随服务关闭释放，调度、去重与恢复始终直接核对主库。

## P8.5 统一契约

- `domain/contract.py` 定义资金费序列和合约过滤器。配置经 IsolatedRisk 或 Simulation 进入 paper 账户。历史资金费使用分钟路径，跳过静默分钟的加速仅供固定费率使用。
- `infrastructure/settings.py` 解析工作区。服务启动时固定绝对路径，子进程继承同一路径。离线迁移由 `infrastructure/transfer.py` 生成计划与文件清单，Web 仅提供路径状态，不接受任意磁盘迁移指令。
- `infrastructure/exposure.py` 汇总工作区记录、披露和隔离来源的保护区间。研究审计与模型接力读取同一时间范围。当前审计使用最新披露，历史回放按原决策时的阻断标记复算。
- `application/relay.py` 负责证据审核与接力链核验。`simulation audit` 和网页经验审计共用同一结果。查看[迁移与验证流程](docs/p85.md)。

## P9.3 版本管理与 P9.1F 目录查询

`application/versions.py` 从 SearchStore 按研究和 trial ID 固定已完成的候选，复用映射身份、行情快照、逐仓执行器和报告库。CLI 与 Web 共享保存、复算与微调逻辑。子研究在排队与执行时核对父版本条件。`infrastructure/versions.py` 在工作区独立的 strategies.sqlite3 中维护只追加的版本、执行事件、模拟回执以及去重的配置草稿。浏览器存储只用于本机配置与偏好。

研究时间线通过 `infrastructure/search_store.py` 的可重建摘要查询。文件代次变化或出现 WAL、回滚日志时读取原账本。暴露审计、归档依据和搬运检查始终读取权威数据。详见[使用说明](docs/p9.3.md)。
