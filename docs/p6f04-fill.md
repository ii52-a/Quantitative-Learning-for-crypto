# P6F04.5.1–.5 · 保存探索范围与自动补全

当 Agent 需要扫完有限参数空间时，可以把[缺口预览](p6f04-mapping.md)保存到工作区，再为剩余目标分配新增预算。补全只写入开发段的全局评估和独立任务账本，不推进原研究的排名、采样、预算或封存状态。网页与 CLI 共享任务账本，使用同一个工作区即可交接。

## 网页补全

1. 打开「映射库 → 补全预览」，选择研究或固定计划，点击「计算缺口」。检查标的、数据版本、参数轴、留出和待算清单。预览只读。选择历史结果时，提交使用右侧结果所绑定的快照。左侧编辑内容需要重新预览才会生效。
2. 点击「设置补全任务」，选择累计新增上限、调度顺序、1 至 4 个计算并发，可选累计字节上限。点击「提交补全」才会写入任务。新保护区、引擎或配置变化会要求重新预览。网页服务同时最多协调两个任务，达到上限后返回 HTTP 429。CLI 运行独立计数。
3. 在「映射库 → 补全任务」选择运行，或直接访问本地页面 `#fills?id=RUN_ID`。来源表示最初发起端。左侧进度条显示该任务消耗的预算。全库覆盖率还包括其他研究或任务的写入。点击格子查看参数、全局命中、本任务的在途、失败及新增记录。受保护的目标不计入覆盖率分母。
4. 暂停后允许在途事务结算。续跑时填写累计上限，例如已新增 6 条，希望再新增 10 条，填写 16。取消后保留已写入的评估，原任务不能再续跑。「复制范围并预览」沿用固定版本、日期、计划、轴与配额，重新核对当前缺口。关闭浏览器不停止任务，正常关闭服务会请求暂停本服务协调的补全。异常退出后可显式恢复，自动接管仍需启动 CLI 监控。

[桌面任务页](screenshots/fills.png) · [手机任务页](screenshots/fills-mobile.png) · [验收与性能](p6f04-acceptance.md)

### 本地 API

先向 `POST /api/mapping/plans` 提交范围，等待 `GET /api/jobs/{job_id}` 完成，再从 `GET /api/jobs/{job_id}/result` 读取 `scope_id` 和 `preview_id`。旧预览缺少版本标识时需重新计算。向 `POST /api/mapping/fills` 提交以下字段，替换占位值。

```json
{
  "job_id": "JOB_ID",
  "scope_id": "SCOPE_ID",
  "preview_id": "PREVIEW_ID",
  "request_key": "unique-client-request-key",
  "max_new": 100,
  "workers": 2,
  "mode": "least-covered"
}
```

可选 `max_bytes` 以字节计，调度方式还支持 `grid`、`round-robin`。同一请求重试返回原任务，幂等键与已有任务参数冲突时返回 409。网页在当前标签页保留同一预览和设置的请求键。

| 相对路径，前缀为 `/api/mapping/fills` | 用途 |
| --- | --- |
| `GET /`（省略末尾斜杠） | 用 `state`、`scope`、`limit`、`offset` 发现任务 |
| `GET /{run_id}` | 状态、预算、分片、预占、最近资源采样 |
| `GET /{run_id}/events` | 默认最近 50 条。传 `after=0` 从头读取，后续用 `next_after`，按序号去重 |
| `GET /{run_id}/coverage` | 全库覆盖及逐项结果，按 `x` 和 `y` 钻取，用 `after` 和 `limit` 翻页。`refresh=true` 强制复核 |
| `POST /{run_id}/pause`、`POST /{run_id}/cancel` | 请求停止新领取，分别允许或禁止后续续跑 |
| `POST /{run_id}/resume` | JSON 对象可选 `max_new`、`max_bytes`，不允许下调 |
| `POST /{run_id}/preview` | 复制精确范围并返回新预览作业 |

任务页每 1.2 秒追踪增量事件，保留最近 100 条，默认首次读取 50 条。每 2.5 秒更新覆盖。任务结算和覆盖读取有独立时点，短时可能相差一个批次或刷新周期。图表最多显示前 2,500 格，总数和未筛选的明细覆盖整个范围。行情文件被移走、补回或替换后点击「复核」。

## 用 256 个合成目标复验

以下命令在仓库根目录运行。示例使用临时工作区，所有命令共用同一个目录。已有目标研究时，直接在对应工作区使用 `mapping plan --study NAME --save`。

```bash
export QUANTLAB_WORKSPACE="$(mktemp -d)"
uv run --locked quant data sample --json
uv run --locked quant search run --config configs/benchmark-p6.yaml --actor agent --budget 64 --jsonl
uv run --locked quant mapping plan --config configs/mapping-scope.yaml --save --json
```

复制末行的 `saved_id` 替换下方的 `SAVED_ID`。记录首条事件中的 `run_id` 替换 `RUN_ID`。示例使用两个计算进程。

```bash
uv run --locked quant mapping fill --scope SAVED_ID --max-new 100 --workers 2 --request-key demo-first --jsonl
uv run --locked quant mapping status RUN_ID --json
uv run --locked quant mapping resume RUN_ID --max-new 192 --json
uv run --locked quant mapping fill --scope SAVED_ID --max-new 100 --mode least-covered --json
uv run --locked quant mapping check --json
```

| Linux 临时工作区实测步骤 | 本次新写 | 全局已覆盖 | 待算 | 任务状态 |
| --- | ---: | ---: | ---: | --- |
| 普通搜索后预览 | 64 | 64 | 192 | 保存范围 |
| 首次补全 | 100 | 164 | 92 | budget_exhausted |
| 同一任务累计预算增加至 192 | 92 | 256 | 0 | completed |
| 新任务重跑同一范围 | 0 | 256 | 0 | completed |

最终的 SQLite 完整性检查与映射目录均核对到 256 条评估和对应信号。合成数据仅用于验证程序行为。

## 身份与预算

- `scope_id` 代表规范化后要检查的评估集合。改变预算、坐标轴或研究标签不会改变评估身份。`saved_id` 还包含冻结的输入和选项。相同范围若只保存了一份计划，`--scope` 也接受 `scope_id`。有多份时必须传精确的 `saved_id`，避免套用其他配额。
- 默认预览不会保存执行计划。显式添加 `--save` 后，保存固定行情版本、计划、展开后的因子、窗口规则和过滤条件。重新运行时会核验范围和引擎，按当前真实映射重新查缺。缺失数据保留阻塞状态，不会自动联网或更换版本。
- `--max-new` 是本任务允许首次写入的累计评估数，启动时必须明确给出，覆盖预览估算用的次数。续跑可以保持原值或提高上限。已存在、被别的进程抢先计算、计算失败、受保护和阻塞的项均不扣新增预算。`family_limits` 继续限制各家族累计新增。
- `--request-key` 在整个工作区唯一。相同请求重发会返回原任务，改变参数后使用同一键会报错。需要继续原任务时显式调用 `resume`。省略请求键会新建任务。
- `--jsonl` 输出启动、逐条结算及末尾汇总。进程中断时可能缺失末行，应按运行 ID 或原请求键查账。判断是否完成要看 `state` 与 `summary`，不能只看退出码。运行中可通过 `status` 查看累计新增数 `added`、在途预占数 `reserved` 和已登记的分片数。

## Agent 操作流程

所有命令共用一个 `QUANTLAB_WORKSPACE`。以下命令省略 `uv run --locked`。用 `scopes` 找到精确的 `saved_id`，用 `list` 获取 `run_id`。列表支持 `--offset` 和 `--limit`，单页最多 200 条。

```bash
quant mapping scopes --json
quant mapping list --scope SAVED_ID --json
quant mapping list --state interrupted --json
quant mapping gaps --scope SAVED_ID --limit 20 --offset 0 --json
quant mapping suggest --scope SAVED_ID --mode least-covered --max-new 50 --json
quant mapping estimate --scope SAVED_ID --max-new 50 --json
```

- `gaps` 从当前主库重新核对可执行缺口。每项带参数值、轴下标、策略家族、UTC 起点、分片、精确评估 ID 和 `claimed` 标记。用 `next_offset` 翻页。并发写入时集合会变化，跨页处理应按评估 ID 去重。
- `suggest` 默认按低覆盖优先排序，排除已领取项，考虑当前计划的新增预算和家族配额。它不预占预算，不执行回测。执行前仍会重新核验。要按同一种顺序补全，请把相同的 `--mode` 传给 `fill`。
- `estimate` 报告当前可用磁盘、预览预算、原始信号大小，以及同一 `saved_id` 的历史平均计费字节和每次新增耗时推算的总量。无可用实测时相应字段为 null。不同进程数、缓存和并发命中会影响估算。预览只按信号量估算字节上限，实际可写入数可能更少。

### 跟踪与控制

```bash
quant mapping watch RUN_ID --after 0 --limit 50 --json
quant mapping watch RUN_ID --after 42 --jsonl
quant mapping pause RUN_ID --json
quant mapping status RUN_ID --json
quant mapping resume RUN_ID --jsonl
quant mapping cancel RUN_ID --json
```

`watch` 按全工作区序号读取该任务事件，`--after` 排除已经处理的序号，允许跳号。分页结果包含 `items`、`next_after`、`more` 和任务快照 `run`。`--jsonl` 先补发后跟踪，遇到停止状态后退出。续跑时用最后处理的 `seq` 重新订阅。启动命令的即时 JSONL 与账本事件格式不同，需要断线补发时以 `watch` 为准。

暂停和取消可从另一终端发起。请求生效后停止领取，已领取批次可以完成。先返回 `pausing` 或 `cancelling` 时，继续查看状态直至 `paused` 或 `cancelled`。暂停可原任务续跑。取消是终态，保留已经提交的映射，需要继续时新建任务。暂停、取消及资源停止可能没有末次覆盖摘要，使用 `gaps` 查看实时缺口。

### 资源预算与故障接管

```bash
quant mapping fill --scope SAVED_ID --workers 2 --max-new 500 --max-bytes 33554432 --jsonl
quant mapping resume RUN_ID --max-bytes 67108864 --jsonl
quant mapping recover --json
quant mapping recover --follow
```

- `--max-bytes` 覆盖该次新建任务的计划字节上限。原任务续跑只能保持或提高累计上限。每次首次写入按主库事务新增页字节与序列化分折报告加压缩信号字节两者中的较大值计费。超额事务回滚，状态为 `byte_exhausted`。计费包含主库增长中的索引页。临时 WAL、独立任务库、行情、分析缓存和其他进程的写入不计入该任务的硬上限。旧版已完成的写入不追溯计费。
- `status.metrics` 提供最近采样的 `charged_bytes`、`database_bytes`、`wal_bytes`、`free_bytes`、`elapsed_ms`、`wait_ms`、`read_ms`、`retries` 和 `workers_active`。文件大小覆盖两个 SQLite 库。并发值表示允许同时派发的数量，进程池上限保持不变。剩余空间不足 64 MiB 时停止写入并返回 `disk_low`。低于 256 MiB、锁等待或读取达到 100 ms、发生可重试故障时降低并发。连续八个正常批次后逐步恢复。
- 任务内遇到临时文件锁超时、SQLite 写锁冲突或计算池失效，先按凭据对账，再以 0.1、0.2、0.4、0.8 秒退避，最多重试四次。重试耗尽返回 `retry_exhausted`。不会对确定性计算错误立即循环重试。
- `recover` 在当前工作区扫描一次。显式启动 `recover --follow` 后，前台进程每轮扫描结束等待两秒，逐个接管异常退出的任务并输出 JSONL。它不会随 CLI 或网页自动启动。建议在独立终端运行。接管前必须取得原任务锁、核验凭据和范围，保持累计预算。每个任务最多自动接管三次。待处理的暂停和取消只完成结算，存活的协调进程、主动中断、暂停、取消、已完成和已耗尽预算的任务均不会被监控进程启动。

## 调度与结果

| 模式 | 选择顺序 |
| --- | --- |
| `grid` | 默认，按窗口起点、家族和策略 ID 稳定排序 |
| `round-robin` | 在有缺口的窗口与家族之间轮流派发 |
| `least-covered` | 优先派发覆盖比例较低的窗口与家族，派发时估计进度，结束时查主库复核 |

同一窗口按家族和每 500 个策略位置划分分片。只为实际领取的分片与候选建账。初始核对每批最多读取 500 个精确 ID。内存中用每个唯一目标一个字节记录初始状态，另需窗口、策略、调度队列和计算缓存。运行时优先复用同一进程内相同窗口和周期的指标。默认两个进程，可选 1 至 4。单进程在当前进程内计算。

- `completed` 表示所有有效目标已覆盖。受保护目标单独列出，全部受保护时状态为 `protected`。
- `budget_exhausted` 和 `quota_exhausted` 分别表示累计新增预算和家族配额限制。要调整家族配额，另存范围并启动新任务。
- `blocked` 表示缺行情、预热或计算失败，查看 `summary.reasons`、`summary.failed` 和任务账本。计算异常仍是全局缺口，每轮至多尝试一次。修复原因后手动续跑。
- `interrupted` 表示中断，可用原任务 ID 重新核对。进程被强制终止时，未结算记录可能仍显示为预占，恢复后按首次写入凭据结算。`incomplete` 表示复核时仍有未处理缺口。

## 保护、恢复与限制

1. 预览及执行检查本范围各窗口的留出段、已封存和预留的研究、独立验证以及各周期预热。每批在共享区间锁下复核外部保护范围并登记开发段占用。新研究不能把在途补全正在读取的区间登记为留出。历史占用保留在审计中，跨范围选窗仍需检查重叠。补全不计算最终测试收益。
2. 协调进程按固定顺序获取普通搜索共用的评估锁。任务锁与评估锁由本机操作系统管理，进程退出后释放。子进程只计算，协调进程独占提交权。领取令牌单调递增，过期令牌无法推进分片。重启按主库重新枚举尚未覆盖的目标，避免按游标跳过曾因锁或数据问题漏算的记录。
3. `mapping.sqlite3` 中的 `evaluation_receipts` 与评估、报告、信号同事务写入。独立的 `fills.sqlite3` 保存范围、任务、分片、领取记录、结果引用、事件与开发区间。任务进程在主库写入后退出时，续跑会先补记这笔新增。只有领取记录时释放预占。若主库凭据数与已记账数量不一致，停止续跑。
4. 备份前停止所有写入，保存整个工作区。`mapping backup` 只备份映射主库。恢复补全任务还要保留同一时点的任务账本及固定行情。当前只支持共享本地文件系统的进程。
5. `max_seconds` 按每次执行或续跑在批次间检查，达到上限时停止派发，返回 `time_exhausted`，在途计算和最终核对可能延长墙钟时间。实际可用磁盘仍需留出 WAL 和任务账本空间。

## 专项验收

用 `uv run --locked pytest tests/unit/test_fill.py -ra` 复验。测试通过子进程在领取后、主库写入后和任务结算后立即退出，核对恢复预算和旧令牌失效。另覆盖重复请求、同一范围的不同配额、普通搜索复用、主库回滚、预热保护、缺失快照文件和多窗口家族调度。

在另一份独立合成工作区，两个补全任务与一次普通搜索并发争用相同的 256 个目标。两个补全任务分别使用两个和一个计算进程，均允许新增 256 条。普通搜索预算 256。一次实测三方首次写入分别为 28、28、200，映射主库共 256 条，首次补全凭据共 56 条，剩余预占为零。各方分配数量取决于执行时序。此例验证总数和归属，未测跨机器争用。

F04.5.3–.4 在 Linux 临时工作区另用 2,500 个合成目标验证跨进程控制。一次运行中，另一终端发出暂停请求，结算到 98 条。续跑后取消，累计写入 192 条。按每页 48 条读回 199 条不同序号的事件，新增事件与账本一致。随后启动另一项预算为 25 条的任务，在看到首次新增后强制终止协调进程。独立监控进程自动接管一次，任务累计新增 25 条，预占清零，主库共 217 条。暂停与取消时的具体条数取决于进程调度。
