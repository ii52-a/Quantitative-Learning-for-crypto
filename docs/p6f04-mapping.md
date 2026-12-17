# P6F04.3–.4 · 映射库与缺口预览

网页和 CLI 读同一个 `QUANTLAB_WORKSPACE`。评估目录回答“已经算过哪些开发段评估”，补全预览回答“给定一个有限范围，还缺多少”。预览只做离线核对。需要执行时可显式保存范围并通过 [F04.5 CLI](p6f04-fill.md) 补全。

[评估目录截图](screenshots/mapping.png) · [参数热力图截图](screenshots/coverage.png) · [Web 启动](../web_quant/README.md)

## 在网页上检查一个研究

1. 在「映射库 → 评估目录」筛选市场、快照、决策与确认周期、指标、费用或切分。时间条件限制窗口的 UTC 起点，左闭右开。点热力图中的格子，缩小到一个起点和家族。热力图只展示最近 14 个起点及其中评估数最多的 12 个家族，总数以筛选统计为准。
2. 在评估明细中点击评估 ID，查看规范规则、因子依赖、成本、开发段分折和引用运行。可设为对照，再打开另一条评估比较。旧 ID 也可查询。信号相似度只作检索参考。复制的单条计划使用当前引擎，回放仍需原始行情。
3. 从选格带入家族和起点，再指定研究或计划来确定快照、参数范围与成本。也可从 Agent 运行、已保存的策略版本或评估详情进入。单条评估只有固定规则，探索多个参数应选择带搜索空间的计划。
4. 在「补全预览」点击「计算缺口」。默认按起点和家族展示，填写两个用逗号分隔的参数名可切换到参数热力图。点击单元格查看逐项结果。可取消活动任务，也可从最近预览读取上次结果。切换历史记录后，左侧表单仍是当前编辑内容。
5. 评估数量与收益分层显示。收益是验证折收益率的算术平均。若同一格混有不同窗口或执行配置，聚合收益显示为横线。最终留出成绩不参与统计。

## Agent 离线复验

在空工作区用合成数据建立示例研究。前两条命令会生成本地行情并执行 64 个搜索候选。已有研究可直接从第三条命令开始，替换研究名和参数轴。

```bash
uv run --locked quant data sample --json
uv run --locked quant search run --config configs/benchmark-p6.yaml --actor agent --budget 64 --jsonl
uv run --locked quant mapping browse --view stats --json
uv run --locked quant mapping browse --view evaluations --limit 20 --json
uv run --locked quant mapping plan --study p6-bench --max-new 100 --json
uv run --locked quant mapping plan --config configs/mapping-scope.yaml --jsonl
uv run --locked quant schema scope --json
```

[示例范围](../configs/mapping-scope.yaml) 有 8 种入场周期、8 种退出周期和 4 种高周期过滤参数。独立工作区实测共 256 个唯一目标，已覆盖 64 个，覆盖率 25%，可算缺口 192 个。若预算内新增 100 个均成功，仍有 92 个待算。预览本身不改变这 256 个目标的状态。在其他研究已算过相同评估的工作区，全局命中数可能更高。

- `browse --view` 支持 `stats`、`evaluations`、`windows`、`families` 和 `heatmap`。通过 `--filters FILE` 传 YAML 或 JSON，如 `{"symbol":"ETHUSDT","period":"1m","higher":"5m","indicator":"ema"}`。列表用 `--cursor TOKEN` 传回 `next_cursor`，保留原视图与条件，每页最多 200 条。开始翻页后新增的评估在重新查询首页时可见。
- `plan` 选择 `--study NAME` 或 `--config FILE`。文件可用搜索计划，或包含 `study` 和 `plan` 其中一项的范围对象。已有研究固定原快照，未指定版本的新计划使用提交时的本地版本。行情 HEAD 后续变化不会改变已提交任务。
- `--from` 指定首个对齐的 UTC 起点，`--to` 为排他上界，`--step-bars` 是决策周期根数。省略上界只检查一个窗口。YAML 中的日期请加引号。月线按日历推进。每个窗口依据原切分推导结束时间。
- `ranges` 用十进制步长覆盖已有参数，包含可达的终点。`family_id` 可限定一个家族。参数轴按计划中的下标保存，未激活分支为 -1。等价组合只保留一个代表。一次限定一个标的和快照，最多 50,000 个活动组合、1,000 个窗口和 1,000,000 个候选与窗口的组合。超限请缩小范围，分批时需另外审计跨批次留出重叠。
- `--jsonl` 每个唯一目标一行 `target`，最后一行 `summary`。检查退出码和末行后再使用覆盖率。摘要最多返回 20 个缺口样例、200 个家族和 2,500 个网格。汇总计数和逐项清单包含完整范围。

## 计数、保护和预算

按规范策略、固定行情窗口、预热、切分、引擎和成本生成评估 ID。范围 ID 由这些确定的目标生成，修改显示轴或预算不会产生新身份。预览直接读取 SQLite 中有报告的映射，按 500 个 ID 分批核对。

| 状态 | 判定 |
| --- | --- |
| 受保护 `protected` | 同一品种的开发段或任一周期预热与已封存、预留、独立测试或本批次留出区相交。优先剔除 |
| 已覆盖 `mapped` | 有全局映射及报告，包含亏损和零交易结果。缺失回放行情另计 `unreplayable` |
| 待算 `gap` | 未命中且本地行情和预热检查通过 |
| 阻塞 `blocked` | 未命中且原快照、K 线或预热缺失或损坏 |

有效目标等于已覆盖、待算和阻塞之和。覆盖率为已覆盖除以有效目标。分母为零时返回 null。指定研究内有检查点但全局映射缺失时，另计 `unverified`，仍按待算或阻塞计数。没有可解析的本地快照时，新计划无法固定身份，会直接返回错误。预览不下载行情、不计算信号、不回测、不封存。实际执行前仍需重新检查数据和保护范围。

`budget_cap` 结合 `max_new`、`family_limits` 和 `max_bytes` 推算。字节估算只按每四根开发段 K 线一个信号字节计算，不含报告、索引或任务文件。预览只保存时间和并发参数 `max_seconds`、`workers`。补全执行器的批次时间检查、并发上限与磁盘限制见[补全指南](p6f04-fill.md)。预览的 `remaining` 只表示预算内全部成功后仍待算的数量。

## API 与数据维护

- `GET /api/mapping/{view}` 对应 browse 的五个视图，查询字符串使用相同的筛选字段。`GET /api/mapping/evaluations/{id}/detail?other={id2}` 返回对照详情，同路径的 `/similar` 用于查近似信号。
- `POST /api/mapping/plans` 接受范围对象并返回 202 和任务 ID。使用 `GET /api/jobs/{id}` 查进度，`POST /api/jobs/{id}/cancel` 取消，完成后从 `GET /api/jobs/{id}/result` 获取摘要。逐项清单在 `GET /api/mapping/plans/{id}/items`，支持 `state`、`x`、`y`、`after`、`limit`。下一页使用 `next_after`。
- 任务目录中的 `preview.sqlite3` 保存逐项结果，大范围预览会占用额外磁盘。主库仍为 `mapping.sqlite3`。浏览时按自增 ID 增量生成 `mapping-analysis/` 内的 Parquet 分区并原子发布清单。校验失败会重建。为避免影响正在读取的请求，重建后旧分区可能仍在磁盘上。停服并结束所有浏览命令后，可清理整个分析目录，下次浏览会自动构建。原地替换主库时也应清理该目录。

## 百万条评估验收

沿用 [F02.4](p6f02-4.md) 合成样本，含 10,000 个 RSI 策略、一个家族、100,090 个窗口和 1,000,000 条评估。首次构建含统计查询约 11.44 秒。以下为本机 FastAPI TestClient 预热一次后各 20 次请求的毫秒数，文件缓存保留。每次清空页面结果缓存与重复读取同一页分别测量。

| 接口 | 清空结果缓存 P50 | 清空结果缓存 P95 | 重复读取 P95 |
| --- | ---: | ---: | ---: |
| 评估列表 | 83.94 | 107.11 | 16.21 |
| 窗口列表 | 135.93 | 142.97 | 5.56 |
| 热力图 | 220.17 | 257.98 | 7.01 |
| 统计 | 113.05 | 188.99 | 4.78 |
| 家族 | 121.14 | 153.26 | 6.06 |

用 `uv run --locked python -m benchmarks.mapping_browser --width 10000 --repeat 20` 在临时目录复验，需预留数 GB 磁盘。小规模可改用 `--width 100`。这些数字不含公网延迟、并发写入、前端绘制或真实回测。浏览器另在 64 个合成目标上核对了 48 个命中、16 个缺口、热力图逐格下钻和手机布局。
