# 量化研究台 Web

React、FastAPI 和独立 Python 进程组成的本地量化工作台。迁移代码集中在本目录，计算模块通过父目录导入，直接使用原项目的策略、数据服务、SQLite 数据库和审核日志模块。

## 启动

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
| 策略回测 | MACD、MACD 30＋5、订单流薅羊毛，以及首次突破回踩、顺势微回踩、区间假突破收回；完整参数、费用及实时结果 |
| 参数探索 | 原有八种算法，搜索范围和固定参数，实时有效候选，应用到回测，选择多组保存 |
| 独立测试 | 冻结选参参数，从选参结束时间运行到最近已收盘K线，本地复用、缺口下载、实时进度与取消 |
| 加载参数 | 自动扫描 saved_params，兼容旧配置和优化结果，导入、下载、加载到回测、送往独立测试 |
| 强化回测 | 市场情景、蒙特卡洛、滚动窗口，后台运行，任务记录查看结果 |
| 导出报告 | 后台生成原模块的完整 HTML 交互报告，任务记录下载 |
| 交易运行 | 模拟与实盘连接，策略参数与风控，启动、停止、刷新和断开，持仓、挂单计划、成交历史、指标及信号依据 |
| 资产曲线 | 本地历史权益和 Web 交易会话的权益记录 |
| 任务记录 | 排队、独立进程、取消、状态持久化、刷新后重新订阅、异常中断标记 |
| 审核日志 | 原 Logs/backtests 的压缩日志与状态文件下载，Web 任务与底层回测通过运行标识关联 |
| 版本记录 | 展示原项目版本历史 |

普通回测保持原数据服务的预热数据行为，实际加载根数可以大于表单请求数量。模型评估和成交记账都由原模块执行。

MACD 30＋5使用5分钟执行周期；三种新增短线策略使用1分钟执行周期。新策略均为仅支持回测的研究候选，参数说明见 `../saved_params/short_term/README.md`。移出的策略参数保留在 `../archived_strategies/20261113`，不再进入参数库。

## 目录与数据

- backend/ 包含接口、任务调度和原模块适配器。
- frontend/ 包含 React 界面与 Lightweight Charts。
- runtime/jobs/任务ID/ 保存任务状态、结果、分页交易源数据和服务端生成的内部计算制品。
- ../LocalData/ 是原行情数据库，独立测试继续在这里落库。
- ../saved_params/ 是原参数目录，Web 保存的 JSON 可由桌面端读取。
- ../Logs/backtests/ 是原压缩审核日志目录。

每个研究任务独占一个子进程，默认最多同时执行两个研究任务，其余排队。交易会话在单独进程运行。网页通过 WebSocket 获取所选任务的最新快照，历史任务列表使用精简摘要，成交记录分页读取。

刷新网页不会中断服务端任务。关闭后端会请求任务与交易会话停止。异常退出后的未完成任务在重启后标记为中断，交易会话需要重新连接和启动。

交易页的模拟盘沿用原 TradingMode.TEST 的模拟行情及成交机制。实盘复用 Trading/live_trader.py，可以在连接时输入 API 凭据，也可以留空使用原项目 .env。凭据只传给交易进程，任务状态文件与浏览器存储不保存凭据。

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
