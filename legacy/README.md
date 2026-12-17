# 旧版桌面端与交易模块

[add-demo](add-demo/) 保留了 `feature/add-demo` 在 `0e0a617` 的旧版实现。它与仓库根目录的同名模块有不同的导入路径和行为约定。QuantLab 的 CLI、Web 和打包入口继续使用主线代码。旧版交易入口没有接入研究服务。

合并保留了该分支新增或修改的全部应用 Python 源码、测试、配套文档、示例配置和策略预设。导入的 82 个文件与原分支逐字节一致。历史备份、IDE 状态、数据库文件、报告、覆盖率文件、账户曲线和最近会话不随源码导入。原分支历史可通过合并提交的第二个父提交查看。

## 隔离复验

从仓库根目录运行以下命令。使用独立进程和临时目录，避免旧版的绝对导入命中主线同名模块。只运行旧版 `tests/` 下的测试，无需设置交易凭据。

```bash
uv sync --locked
(
  set -eu
  python="$PWD/.venv/bin/python"
  scratch="$(mktemp -d)"
  git archive HEAD:legacy/add-demo | tar -xf - -C "$scratch"
  cd "$scratch"
  env -i HOME="$scratch" PATH="/usr/bin:/bin" BINANCE_DRY_RUN=true BINANCE_TESTNET=true \
    "$python" -m pytest -q --continue-on-collection-errors tests
)
```

旧版 `tests/test_parameter_optimizer.py` 引用的 `MultiObjectiveOptimizer` 在原分支已移除，导致该文件无法收集。`tests/test_orderflow_pullback_strategy.py` 的多头加仓、硬止损和空头加仓三个断言未通过。根目录的默认 pytest 范围仍为 `tests/` 和 `web_quant/tests/`，不包含这个独立项目。旧版桌面界面和实盘连接未验收。
