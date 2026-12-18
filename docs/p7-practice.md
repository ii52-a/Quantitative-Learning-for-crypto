# P7 · 历史模拟操作与实测

> P9.1F　历史操作示例保留供回放。请按[现行逐仓与资金费规则](p8-directional.md)核对成本，模拟和搜索的风险上限见[入口对照](p9.1f-acceptance.md)。

> 反手可提交 `{"op":"reverse","qty":0.02}`，先平后开，数量指定新仓大小。详见 [逐仓执行与对照](p8-directional.md)。

本分支从 `eb23712` 开始，采用 P6F03 之后的 QuantLab 行情目录、研究记录和报告归档。原 TEST 模块已随旧引擎下线。P7 使用独立模拟会话，可选择真实历史数据或标明来源的合成样本。无交易所账户连接，也不会启动策略搜索或自动补全。

![交易模拟](screenshots/simulation.png)

[手机布局](screenshots/simulation-mobile.png) · [需求与验收条件](phase7.md)

## 离线试用

在仓库根目录完成 [第三代环境安装](p6f03.md)。CLI 和 Web 指向同一绝对路径的 QUANTLAB_WORKSPACE。以下示例在新目录生成合成数据，订单仅用于验证程序。

```bash
export QUANTLAB_WORKSPACE="$(mktemp -d)"
uv run --locked quant data sample --json > "$QUANTLAB_WORKSPACE/sample.json"
uv run --locked python - <<'PY'
import json, os
from pathlib import Path
from quantlab.data.catalog import Snapshot
p = Path(os.environ["QUANTLAB_WORKSPACE"])
snap = Snapshot(p, "demo")
start = snap.describe()["intervals"]["1m"]["first"] + 300 * 60000
(p / "session.json").write_text(json.dumps(dict(
    dataset="demo", version=snap.version, start=start, end=start + 720 * 60000
)))
PY
uv run --locked quant simulation create "$QUANTLAB_WORKSPACE/session.json" --json
uv run --locked quant records list --scope simulation --json
```

将返回的 id 填入 SID。轮次从 0 开始，状态读取不会推进时钟。以下动作尝试用 3 倍逐仓杠杆买入 0.01 单位，至多推进 60 分钟。若开盘成交，第一根线可用时即返回。可把命令末尾输入文件参数写为 `-` 从标准输入读取。

```bash
SID=替换为会话ID
uv run --locked quant simulation inspect "$SID" --json
uv run --locked quant simulation step "$SID" - --json <<'JSON'
{"round":0,"key":"first","actor":"human","reason":"检查下一分钟的成交","risk":"小额仓位","minutes":60,"interval":1,"window":3,"actions":[{"op":"leverage","value":3},{"op":"order","side":"buy","qty":0.01}]}
JSON
uv run --locked quant simulation history "$SID" --limit 10 --json
uv run --locked quant simulation replay "$SID" --json
uv run --locked quant simulation report "$SID" --json
```

网页从「交易模拟」创建会话，或通过「研究记录 → 全部记录 → 历史模拟」打开已有会话。切换买卖时注意勾选只减仓。可手动接管、暂停、恢复、结算、查看各轮当时的账户和图表。归档版本在「研究报告」下载。回放按历史动作重新撮合，不再次调用模型。

## Agent 交接

- 网页「交给 Agent」仅切换当前操作者。也可在创建时指定 `owner: model`。CLI 的 `pause`、`resume`、`cancel`、`handover` 均接受会话 ID 和 YAML/JSON 文件，内容包含 round、key、actor、reason 和 risk，交接还要指定 owner。每次有效控制操作也会增加轮次。
- 由可信宿主执行 `uv run --locked quant simulation interact "$SID" --model MODEL_ID --timeout 300`。只将该进程的输入输出管道交给模型。首行输出当前状态，此后每行输入一个 step JSON，actor 必须为 model，model 必须与 MODEL_ID 一致。每次回执后再决定下一步。模型服务由宿主提供，仓库无需保存模型密钥。超时、断流或无效输出暂停，预算耗尽只能结算。直接调用 step 的调用方自行处理超时。
- 仅使用会话管道是决策端的隔离方式。CLI、研究台和工作区由同一可信用户管理，操作者标签用于追溯，不承担身份认证。给 Agent 完整 Shell、浏览器或行情文件权限将无法保证盲测。不得把完整报告、相同区间的研究或行情 API 接入决策输入。
- `quant schema simulation`、`quant schema step`、`quant schema control` 导出输入契约。操作包含 order、cancel、replace、protect、leverage、alert。replace 的 order 是完整的新订单，protect 覆盖止损和止盈两项，空值撤销。反向开仓前须先平掉净仓。每笔委托数量按基础币计，比例均用小数。
- HTTP 使用 `POST /api/simulations` 创建，`GET /api/simulations/{id}` 查看。该资源下支持 `POST /step`、`POST /control`、`GET /history?limit=10&before=20` 和 `POST /replay`。控制请求另传 action。向 `POST /api/records/reports` 提交 kind 为 simulation 和 identifier 为会话 ID 的对象归档。
- 旧轮次、错误操作者和同键异参被拒绝，CLI 返回 2，HTTP 返回 422。未知 ID 返回 3 或 404。风控拒单属于有效回执，检查 events 和 status。幂等键按会话唯一，断线后用原请求原键重试。SQLite 在一个事务内追加指令、回执、状态和连续校验摘要，进程崩溃后重试不会重复成交。

## isolated.minute.v1 的约定

1. 仅接受连续、准时可用的固定版本分钟线。创建时校验分区和时间，永不在线补缺。所有区间按 UTC 左闭右开。每轮只交付已可用的完整 K 线。观察周期可选 1、3、5、15、30、60、240 分钟，展示根数与推进时间独立。预热不足时仅显示可构成的完整桶。秒级数据尚未接入。
2. 每分钟开盘先为已有仓位按 UTC 00、08、16 时结算固定资金费。随后检查强平、止损、止盈、账户风险和委托。按开低高收、开高低收两种路径分别撮合，选期末权益低者，平局取最大回撤较大者。两路事件或终态不同时记录歧义。按整根结算后一次性唤醒。跳过的中间价格不可补下单。
3. 新限价单在首次开盘可立即成交时按 taker 收费，只挂单则拒绝。休眠限价单触达后按 maker 模拟，市价和止损按不利滑点，止盈按挂单。普通委托在该分钟共享基础币成交量乘参与率的上限，按提交顺序分配。未成交限价数量保留，市价余量撤销。保护、强平和期末结算假设全部成交。平仓自动清理未完成的交易订单。该模型无法推断真实挂单队列和盘口冲击。
4. 保证金按持仓均价和杠杆计算。增仓按数量加权。逐仓强平使用成交价近似标记价格，固定维持保证金率，强平损失截断在隔离保证金。总名义金额、亏损和回撤超过边界时中止。回撤包含分钟内模拟路径。持仓占比按曾有仓位的分钟计。费用按实际成交名义金额逐笔收取，滑点已含在价格中。
5. 在工作区 simulations 下每个会话一个 journal.sqlite3。创建时审计与当前工作区既有窗口的重叠，后续 P6 暴露检查计入预热起点至已处理时刻的整个区间，包含跳时和取消。该规则偏保守。外部工作区与人工接触的样本需另行披露。回放依赖原快照和相同撮合版本。

## ETHUSDT 历史实测

OKX 公开历史接口 ETH-USDT-SWAP，按分钟确认收盘和基础币成交量。正式区间从 2026-10-01 00:00 至 2026-12-11 00:00 UTC，共 102,240 根，另有 300 根预热，连续性和哈希检查通过。使用 [实验配置](../configs/p7-eth.yaml)，需持有匹配的快照。原始行情、逐轮日志和账户库仅保存在本地工作区。

本次通过 interact 逐次交付状态，Codex 独立选择每轮动作、杠杆、保护价、观察周期和跳时长度。固定指令只用于事后复算。该时段此前使用过 5m 行情，操作者具备文件访问能力，无法排除历史知识影响。结果仅验证执行流程。资金费取零，未使用真实标记价格、费率档位或队列数据。

| 指标 | 结果 |
| --- | ---: |
| 决策次数 / 成交笔数 | 45 / 27 |
| 完整开平仓 / 盈利 | 13 / 6 |
| 初始 / 期末权益 USDT | 1,000 / 965.774599 |
| 净收益率 / 最大回撤 | −3.4225% / 27.0517% |
| 多头 / 空头已实现毛利 USDT | −34.598180 / +27.774580 |
| Maker / Taker 费用 USDT | 13.854930 / 13.546871 |
| 已含滑点成本 USDT | 6.773600 |
| 最大实际杠杆 / 持仓占比 | 6.8997× / 11.3243% |
| 歧义分钟 / 强平 / 期末强制平仓 | 0 / 0 / 0 |

- 第 2 至 5 轮，多空各一次止损，权益降至 904.42。第 10 轮在空仓位上收紧保护并调整买回价，第 11 轮触发止盈。第 17 轮部分减仓，第 18 轮止损退出剩余多仓。
- 第 30 轮止盈后权益为 1,254.94。随后四次完整交易连续亏损，合计约 289.16 USDT。最后一张挂单未成交，按期结束。全期扣费前已亏损约 6.82 USDT，费用进一步减少约 27.40 USDT。仅降低费率无法消除这段样本的亏损。
- 各轮按带符号成交量独立重算现金和盯市权益，与模拟账户差额均小于 0.0000001 USDT。离线重放 45 轮状态和连续摘要一致。

| 追溯项 | 值 |
| --- | --- |
| 会话 | `f6aad18cf2d0401f92c69b5bc27bdd07` |
| 快照 | `03bd598dbc373343b2dcd2d28ab7db3cb46ae77fef88490c1461d26fbf75a6f4` |
| 末轮校验摘要 | `f80079ce2bef8726459a5a585fd611f6b46849e269537f92a994f654286837b1` |
| 归档 | `bc8e2f1c68985231263db51d27e40834b75a0a0419730a0c296693439f116a18` |

## 工程复验

```bash
uv run --locked pytest -ra
uv run --locked ruff check
uv run --locked ruff format --check
npm --prefix web_quant/frontend run build
CHROMIUM_PATH=/usr/bin/chromium node web_quant/frontend/simulation-check.mjs
CHROMIUM_PATH=/usr/bin/chromium npm --prefix web_quant/frontend run check:research
```
