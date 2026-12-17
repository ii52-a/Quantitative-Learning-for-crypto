# P5 统一研究工作台

> 本文记录当时的实现。旧运行入口、依赖与迁移范围以 [P6F03](p6f03.md) 为准。

P5 在 `work-ii52a2` 的 P4.1 基线 `3fb201c` 上接续。新版操作入口见 [P6.5 对照表](phase6.5.md)。CLI 和 Web 共用同一绝对路径的 `QUANTLAB_WORKSPACE`。旧版回测与参数探索保持独立的行情入口和指标口径。

## 第一次跨端实验

在仓库根目录使用 Python 3.12、uv 和 Node.js 20.19+ 或 22.12+。下面的 Bash 示例创建独立工作区，关闭服务后可保留目录用于复验。样本均为合成行情。

```bash
uv sync --locked
npm --prefix web_quant/frontend ci
npm --prefix web_quant/frontend run build
export QUANTLAB_WORKSPACE="$(mktemp -d)"
export QUANTLAB_WEB_RUNTIME="$QUANTLAB_WORKSPACE/web"
export QUANTLAB_AUDIT_DIR="$QUANTLAB_WORKSPACE/audit"
echo "$QUANTLAB_WORKSPACE"
uv run --locked quant data sample --json
uv run --locked quant search plan --study agent-demo --indicator ema \
  --confirm 5m --periods 6:12:3 --budget 2 --json > "$QUANTLAB_WORKSPACE/plan.json"
uv run --locked quant search validate "$QUANTLAB_WORKSPACE/plan.json" --json
uv run --locked quant search run --config "$QUANTLAB_WORKSPACE/plan.json" --jsonl
uv run --locked python -m web_quant.start --port 8765
```

访问 <http://127.0.0.1:8765>。在另一个终端把 `QUANTLAB_WORKSPACE` 设置为刚才打印的目录。

1. 在「研究实验室 → 自动探索」的策略搜索中按 ID、假设、CLI、Web 或封存状态筛选，点开 `agent-demo`。先核对实际来源、版本、区间、分折、交易成本和有效预算。研究和实验每页 8 条，排名和全部候选每页 10 条。旧记录没有创建渠道时显示 UNKNOWN。origin 代表提出假设的人或 Agent，与执行入口分开记录。
2. 把累计预算提高到 3，点击「续跑」。网页按检查点刷新，关闭页面不影响后台任务。重复预算直接复用结果。有效上限取请求预算与去重后组合数的较小值。修改规则、费用或种子时请复制为新研究。
3. 在「全部候选」核对各折交易笔数不足的排除原因。选择一到两个候选，切换训练段、验证段及折号。滑动时间轴查看收盘价、条件、信号、权益、回撤和涉及本页的成交。时间为 UTC，按开盘时间标记 K 线。每页最多展示 1,000 根，跨页持仓的成交可出现在两页。
4. 「复制为新研究」固定原数据集、版本和起点。把副本 ID 改为 `web-copy`，修改条件树，保留预算 3 后提交。可组合 all、any、not、vote 及不同周期的左右指标。参数引用用 `$名称`，取值填 JSON 数组，支持整段条件分支。切换「CLI JSON」可直接读写同一份计划。浏览器本地按类型、数据集和副本保留草稿。提交前核对实际版本，尤其是市场目录更新后。
5. 计划支持网格、随机和 Optuna TPE。热力图按两个当前生效的参数轴聚合，每格显示已入榜候选的最高验证分，其他轴取值可能不同。单轴可在横纵轴选同一参数。超过 40 个取值时分页查看有结果的格子。
6. 等网页任务结束，用 CLI 接力并核对排名。

```bash
uv run --locked quant search run --study web-copy --budget 4 --jsonl
uv run --locked quant search rank --study web-copy --json
uv run --locked quant search inspect --study web-copy --json
```

7. P3 批量实验在「研究记录 → 批量实验」查看父实验、参数变动和失败记录。「接续实验」保留父 ID、行情与费用，修改参数后可提交。已完成的 `quantlab.market.v2` 支持回放。旧撮合基准保留原始汇总。
8. **封存不可撤销。** 在「稳健性验证」需输入完整研究 ID 并确认。与 `quant search finalize` 一样，只对当前验证排名第一的候选执行最终测试。两端均拒绝追加，重复封存返回已保存结果。不要用同一测试区间继续调参。

## 可靠性和边界

- 搜索按研究 ID 加写锁。新建、续跑均检查计划一致性、封存、有效预算和排队冲突，执行时再次核对。每个已完成候选单独提交，未完成的候选不进入排名。取消或中断后用原 ID 续跑，仅补足缺少的检查点。
- Web 实验任务与尝试在同一 SQLite 事务中关联。进程被强制终止或服务异常退出后，恢复时只关闭该任务仍在运行的尝试，阻止遗留进程再次写入。排队任务在同一工作区重启后恢复。旧库无需重建，无归属记录不会被自动判为失败。
- 固定版本读取校验清单和实际使用的分区 SHA-256。文件丢失、校验失败、时间缺口、延迟数据均停止计算。未固定版本的联网请求沿用 [P2.1 数据规则](phase2.md)，交易所不可用时报告错误。没有合成行情兜底。
- 回放共用后端执行函数，各周期独立预热 300 根，收盘决策、下一根开盘成交，段末按引擎规则结算。返回曲线前比对存档汇总。搜索回放只读取开发段，禁止请求最终测试段。排名与评分由后端提供。
- 兼容优化器保留离散取值和固定参数，过滤无效组合，再用有限分数计算参数重要性。新选参记录带有来源。快照按数据集、版本、来源、标的和周期读取。SQLite 只核对绝对路径、表、标的和周期，无法证明旧表中每行的上游交易所。留出窗口不完整时需先补全对应来源并重新选参。没有来源标记的历史文件仍按旧流程读取，不适合作为同源验证证据。

## 验收复现

```bash
uv run --locked pytest -ra
uv run --locked ruff check
uv run --locked ruff format --check
npm --prefix web_quant/frontend run build
CHROMIUM_PATH=/usr/bin/chromium npm --prefix web_quant/frontend run check:research
uv build --wheel
```

若已安装 Playwright 自带的 Chromium，可省去 `CHROMIUM_PATH`。自动化脚本自行启动临时回环服务、准备合成行情并清理临时目录。覆盖 CLI 建研究、网页续跑、刷新、双候选回放、复制修改、表单报错、切换草稿、CLI 接力、相同排名、封存以及 390 像素宽度下的操作与页面溢出检查。

- [跨端与故障测试](../web_quant/tests/test_research.py) 覆盖真实子进程的排队取消、运行取消、首个检查点后取消、强制终止、服务丢失后重启、版本异常及双端封存。
- [兼容层回归](../tests/unit/test_legacy_research.py) 覆盖离散值、无效组合、重要性、报告、SQLite 同源和快照版本固定。安装与迁移见 [兼容工作区迁移](migration-p5.md)。
- 本轮使用三个独立的 Python 3.12 环境，从本地缓存离线安装锁定依赖和构建好的 wheel。CLI 运行样例实验，Web 从同一工作区读取结果并返回首页，PyQt5 以 offscreen 方式初始化两个窗口。wheel 中的 59 个前端文件与生产构建逐项一致，无运行目录、数据库、行情或日志。构建 Web wheel 前须先执行前端构建。

本轮全量测试 221 项通过。Ruff 检查和格式校验覆盖 73 个文件。原有 7,036 条警告降至 4 条，剩余为 python-binance 引用 websockets 旧接口、FastAPI 测试客户端引用 httpx 的依赖警告。未屏蔽警告。

### 交易所历史数据复验

使用本地保存的 OKX ETH-USDT-SWAP 已确认历史页，取基础币成交量，去重排序后导入独立临时工作区。未联网复核原始页，未连接交易账户。以下记录用于校验执行一致性。临时实验库与原始行情不随源码发布。

| 核对项 | 结果 |
| --- | --- |
| 行情 | `real`，ETHUSDT，5m，20,900 根，source=okx，synthetic=false |
| 版本 | `7d7cee57fc04d405d29b6568968b0ead28cd92ecf50c0d0cfd8e63c734b3c652` |
| P3 实验 | `bb52ee1b1d024b0da0582748eec2da37`，MACD 12/26/9，无确认周期，1×，费率 0.0004，滑点 2 bps |
| 正式窗口 | 2026-12-04 14:00 至 2026-12-11 12:40 UTC，右端不含，2,000 根 |
| 场景 ID | `399e6b41793fb1c0fcd5e80beef31bafd7b78e2d4413d11387dc543a7d9b9699` |
| CLI、Web 及 Web 回放 | 完整汇总一致，81 笔，费用 58.260967 USDT，收益率 -13.5429%，最大回撤 14.965331% |
| P4 接力 | EMA 周期 6、9、12，随机种子 42，最低交易数 0，Web 先跑 2 组，CLI 续至 4 组。完整排名对象一致，验证分依次为 -8.777762、-9.538843、-9.784170、-11.218287 |

多周期与取消测试使用确定性合成数据。吞吐、GPU 条件计算与跨市场鲁棒性见 [P6 验收记录](phase6.md)。
