# QuantLab Web 研究台

[多空与逐仓执行](../docs/p8-directional.md)支持在研究台设置交易方向、空头入场和退出、资金费与风险阈值。映射库可按方向筛选，交易模拟支持市价反手。调整风险设置后重新检查评估范围和成本。

在仓库根目录使用 Python 3.12、uv 和 Node.js 22.12 以上版本。升级到 [P6F03](../docs/p6f03.md) 后请重新构建前端，以免浏览器继续调用已下线的接口。

```bash
uv sync --locked --extra web
npm --prefix web_quant/frontend ci
npm --prefix web_quant/frontend run build
uv run --locked --extra web python -m web_quant.start
```

访问 <http://127.0.0.1:8765>。可传入 `--port 8766` 更改端口。Windows 可运行 `./web_quant/start.ps1`，安装完成后可使用 `open_web.cmd` 或 `restart_web.cmd`。服务只绑定回环地址。

## 使用

- [回测与调参](../docs/p8f01.md)是默认首页。单组回测直接填写参数，机器学习调参用逗号列出候选值。运行后可查看验证段盈亏、回放或保存报告。
- 在「行情中心 → 行情看板」看 K 线和近期研究。在「行情数据」导入 CSV、检查缺口和选择快照。
- 在策略中心打开 EMA、RSI 或布林带模板。选择单组回测，或用网格、随机、TPE 探索。CLI JSON 模式支持 [F02 因子](../docs/p6f02.md)。已保存的策略草稿属于当前浏览器。
- 「研究记录 → 调参结果」支持续跑、候选对比和逐根回放。稳健性验证支持费用冲击、邻域分析、留出区间审计、封存与独立市场验证。封存后不能再接续该研究。
- 从「更多工具 → Agent 运行」或行情看板「运行轨迹」查看 [CLI 与网页的运行时间线](../docs/p6f04.md)。支持按研究 ID、执行者、入口和状态筛选，点击候选可核对参数变化和开发段评估。
- 在「更多工具 → 映射库」按时间、市场、指标和成本筛选并比较评估。进入「补全预览」选择研究或粘贴计划，在固定的本地快照上[检查覆盖和缺口](../docs/p6f04-mapping.md)。
- 在预览结果中设置新增预算，提交后进入「更多工具 → 补全任务」。可查看 CLI 与网页的任务、热力图、在途明细和事件，支持暂停、续跑、取消及复制精确范围。详见[网页补全](../docs/p6f04-fill.md#网页补全)。
- 在研究记录中切换批量实验、运行任务和研究报告。可跟踪或取消执行中的任务，已提交的检查点会保留。报告支持下载 HTML 或 JSON。
- 在「更多工具 → 审核日志」下载压缩审计日志。通过 `QUANTLAB_WORKSPACE` 与 CLI 共享行情和研究。任务目录和审计目录分别可用 `QUANTLAB_WEB_RUNTIME`、`QUANTLAB_AUDIT_DIR` 指定。

## 验收

先构建前端，再运行 `npm --prefix web_quant/frontend run check:research`。可设置 `CHROMIUM_PATH` 指向本地 Chromium。脚本启动隔离工作区并检查桌面和移动视口、回测、报告、CLI 接续和跨市场验证。
