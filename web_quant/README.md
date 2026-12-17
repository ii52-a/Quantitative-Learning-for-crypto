# 量化研究台 Web

React、FastAPI 和独立 Python 进程组成的本地量化工作台。[新版研究工作台](../docs/phase6.5.md) 通过 `/api/research` 调用 QuantLab。旧版回测和参数探索使用兼容模块，结果分开记录。

[P6F01 研究总览](../docs/p6f01.md) 支持行情切换、K 线明细、探索参数预设和候选复用标记。查看[桌面版](../docs/screenshots/terminal.png)与[手机版](../docs/screenshots/terminal-mobile.png)。

## 启动

在仓库根目录执行以下命令。空目录可直接预览合成行情，在行情中心按需创建示例。

```bash
uv sync --locked
npm --prefix web_quant/frontend ci
npm --prefix web_quant/frontend run build
uv run --locked python web_quant/start.py
```

访问 <http://127.0.0.1:8765>，从「策略中心」选择模板，或在「研究实验室 → 自动探索」接续研究。CLI 和 Web 使用同一个 `QUANTLAB_WORKSPACE`，默认是仓库根目录下的 `workspace/`。复制已有搜索并修改规则时使用新的研究 ID。续跑填写累计预算，已封存研究只读。参阅 [P5 跨端实验与自动验收](../docs/phase5.md) 和 [旧库迁移与回滚](../docs/migration-p5.md)。

### Windows 快捷启动

已完成环境安装后，双击 `open_web.cmd` 可检查并启动后台服务，然后打开浏览器。已有服务会直接复用；启动日志保存在 `runtime/server.stdout.log` 和 `runtime/server.stderr.log`。

修改策略代码后可双击 `restart_web.cmd` 更新服务。有未完成任务或交易会话时会拒绝重启，保持原任务继续运行。

在原项目根目录执行：

~~~powershell
./web_quant/start.ps1
~~~

浏览器打开 <http://127.0.0.1:8765>。脚本会安装 Web 增量依赖，首次构建前端，然后启动后端。需要原项目现有的 .venv、Node.js 20.19+ 或 22.12+。

已安装依赖、已构建时，可以直接运行：

~~~powershell
./.venv/Scripts/python.exe ./web_quant/start.py
~~~

自定义端口使用 --port 8766。本地服务绑定 127.0.0.1。

## 功能

| 网页入口 | 实现 |
| --- | --- |
| 行情中心 | 切换快照与周期，导入 CSV，查看图表、校验缺口及载入回测 |
| 策略中心与研究实验室 | 编辑多周期条件树与 CLI JSON，追溯实验、对比候选、逐根回放、查看热力图、续跑及确认封存 |
| 策略回测 | MACD、MACD 30＋5、订单流薅羊毛，以及首次突破回踩、顺势微回踩、区间假突破收回；完整参数、费用及实时结果 |
| 参数优化 | 原有八种算法，搜索范围和固定参数，实时有效候选，应用到回测，选择多组保存 |
| 样本外测试 | 冻结选参参数，从选参结束时间运行到最近已收盘K线，本地复用、缺口下载、实时进度与取消 |
| 内置策略参数 | 自动扫描 saved_params，兼容旧配置和优化结果，导入、下载、加载到回测、送往独立测试 |
| 强化回测 | 市场情景、蒙特卡洛、滚动窗口，后台运行，任务记录查看结果 |
| 导出报告 | 后台生成原模块的完整 HTML 交互报告，任务记录下载 |
| 模拟回放 | 本地合成行情，支持启动、停止、刷新和断开，不连接交易账户 |
| 资产曲线 | 本地历史权益和 Web 交易会话的权益记录 |
| 全部记录与研究报告 | 统一检索 CLI 和 Web 研究，按来源与状态筛选，保存结果快照并下载 HTML 或 JSON |
| 运行任务 | 排队、独立进程、取消、状态持久化、刷新后重新订阅、异常中断标记 |
| 审核日志 | 原 Logs/backtests 的压缩日志与状态文件下载，Web 任务与底层回测通过运行标识关联 |
| 版本记录 | 展示原项目版本历史 |

普通回测保持原数据服务的预热数据行为，实际加载根数可以大于表单请求数量。模型评估和成交记账都由原模块执行。

MACD 30＋5使用5分钟执行周期；三种新增短线策略使用1分钟执行周期。新策略均为仅支持回测的研究候选，参数说明见 `../saved_params/short_term/README.md`。移出的策略参数保留在 `../archived_strategies/20261113`，不再进入参数库。

## 目录与数据

- backend/ 包含接口、任务调度和原模块适配器。
- frontend/ 包含 React 界面与 Lightweight Charts。
- 新任务默认保存在工作区 web/jobs/ 下。原默认安装继续使用已有的 web_quant/runtime/jobs/。可用 QUANTLAB_WEB_RUNTIME 指定 jobs 的父目录。详见 [记录与兼容说明](../docs/phase6.5.md)。
- 兼容数据服务默认使用仓库根目录的 `LocalData/`。已有库位于 `Data/LocalData/` 时，可在启动前设置 `QUANTLAB_LEGACY_DATA` 为该目录的绝对路径。本次未自动迁移数据库文件。
- ../saved_params/ 是原参数目录，Web 保存的 JSON 可由桌面端读取。
- ../Logs/backtests/ 是原压缩审核日志目录。

每个研究任务独占一个子进程，默认最多同时执行两个研究任务，其余排队。交易会话在单独进程运行。网页通过 WebSocket 获取所选任务的最新快照，历史任务列表使用精简摘要，成交记录分页读取。

刷新网页不会中断服务端任务。关闭后端会请求任务与交易会话停止。异常退出后的未完成任务在重启后标记为中断，交易会话需要重新连接和启动。

当前分支的模拟回放只支持 `TEST` 模式，无需提供交易凭据。回放结果仅用于功能验证。

## 开发与验证

后端开发：

~~~powershell
./.venv/Scripts/python.exe ./web_quant/start.py --reload
~~~

前端开发，在另一个终端：

~~~powershell
Set-Location ./web_quant/frontend
npm run dev
~~~

前端地址为 <http://127.0.0.1:5173>，API 与 WebSocket 代理到 8765。发布本地构建使用 npm run build，后端直接提供 frontend/dist。

迁移接口测试：

~~~powershell
./.venv/Scripts/python.exe -m pytest web_quant/tests
~~~

frontend/browser-check.mjs 使用本机 Edge 验证页面、实际本地回测、结果标签与响应式布局。启动服务后，在 frontend 内执行 node browser-check.mjs，截图写入 runtime/qa。

界面图表使用 Lightweight Charts，并保留 TradingView 归属链接。

## P6 稳健性与独立市场

研究详情中可设置验证总交易笔数、最差折收益和费率倍数，查看 Pareto 前沿、邻域分数和压力情景。评分只使用开发段。封存前先查看样本重叠提醒。封存后选择不同标的的快照、UTC 起点并输入研究 ID，可验证已固定的胜出者。验证记录在工作区内持久化，重复请求返回同一记录。详见 [P6 规则及实测](../docs/phase6.md)。
