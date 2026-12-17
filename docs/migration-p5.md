# P5 安装、旧库切换与回滚

> 本文记录当时的实现。旧运行入口、依赖与迁移范围以 [P6F03](p6f03.md) 为准。

## 安装检查

在仓库根目录使用 Python 3.12 和 uv。CLI、Web、桌面可分别安装，开发环境使用 `uv sync --locked`。以下 Bash 命令为每种安装创建独立环境。

```bash
base="$(mktemp -d)"
UV_PROJECT_ENVIRONMENT="$base/cli" uv sync --locked --no-dev
UV_PROJECT_ENVIRONMENT="$base/web" uv sync --locked --no-dev --extra web
UV_PROJECT_ENVIRONMENT="$base/desktop" uv sync --locked --no-dev --extra desktop
export QUANTLAB_WORKSPACE="$base/workspace"
"$base/cli/bin/quant" capabilities --json
"$base/cli/bin/quant" data sample --json
npm --prefix web_quant/frontend ci
npm --prefix web_quant/frontend run build
uv build --wheel --out-dir "$base/wheels"
"$base/cli/bin/python" -m zipfile -l "$base"/wheels/*.whl
QT_QPA_PLATFORM=offscreen "$base/desktop/bin/python" - <<'PY'
from PyQt5.QtWidgets import QApplication
from UI.main_ui import TradingUI
from UI.Ui import GetbackUi
app = QApplication([])
windows = [TradingUI(), GetbackUi()]
app.processEvents()
print([w.windowTitle() for w in windows])
PY
QUANTLAB_WEB_RUNTIME="$base/jobs" "$base/web/bin/python" -m web_quant.start
```

检查 wheel 中的 `quantlab/application/replay.py`、`web_quant/frontend/dist/index.html`、JS、CSS、字体和桌面模块。安装后的服务建议显式设置工作区、运行目录及审计路径。离线安装须在同一操作系统和 Python 版本下预先缓存依赖和构建工具。锁文件不包含依赖包本身。

## 旧库切换和备份

`QUANTLAB_LEGACY_DATA` 控制兼容数据服务的 SQLite 根目录，默认取 `ApiConfig.LOCAL_DATA_SQLITE_DIR`。它与 QuantLab 的 `QUANTLAB_WORKSPACE` 独立。先停止所有使用目标库的 Web、CLI 和桌面进程。使用绝对路径，先构造副本并验证，再切换服务。不要只复制正在写入的 SQLite 主文件。

以下示例假设已有旧分钟表 `ETHUSDT_base.db/kline`，以及包含规范表的 `ETHUSDT_aggregate.db`。旧拼写 `_aggerate.db` 以及旧字段请按 [本地行情迁移](phase2.md#本地行情迁移) 导入，不能仅通过重命名更改表结构。

```bash
export OLD="$PWD/Data/LocalData"
export NEW="$(mktemp -d)"
export QUANTLAB_LEGACY_DATA="$OLD"
uv run --locked python - <<'PY'
import os, sqlite3
from contextlib import closing
from pathlib import Path
old = Path(os.environ["OLD"]) / "ETHUSDT_aggregate.db"
new = Path(os.environ["NEW"]) / old.name
with closing(sqlite3.connect(old.as_uri() + "?mode=ro", uri=True)) as src:
    with closing(sqlite3.connect(new)) as dst:
        src.backup(dst)
        assert dst.execute("PRAGMA integrity_check").fetchone() == ("ok",)
PY
uv run --locked python -m Data.consolidate_database \
  "$OLD/ETHUSDT_base.db" "$NEW/ETHUSDT_aggregate.db"
export QUANTLAB_LEGACY_DATA="$NEW"
```

工具要求源和目标均存在，保留规范库中已有的时间戳。目标目录的 `backups/consolidation-*/` 保存 `legacy_source.db`、`canonical_before.db` 和 `manifest.json`。切换前核对清单中的行数、时间范围、插入数以及 `integrity=ok`。示例仅迁移 ETH，其他交易对需逐一处理。保留旧目录和备份。

**回滚**时先停服务，执行 `export QUANTLAB_LEGACY_DATA="$OLD"` 后再启动。若要回到合并前的目标副本，把对应备份恢复到新目录，避免混用旧 WAL 文件。

```bash
export RESTORED="$(mktemp -d)"
cp "$NEW"/backups/consolidation-*/canonical_before.db "$RESTORED/ETHUSDT_aggregate.db"
export QUANTLAB_LEGACY_DATA="$RESTORED"
```

上例使用本次新目录中唯一的备份。有多次备份时用具体的时间戳目录。保留切换后新写入的数据供人工核对。路径变化后需重新选参，已记录旧库路径的留出任务会拒绝静默切库。

## 旧参数兼容

`UI.saved_parameters.read_parameter_file` 可读取单个预设、预设数组和带 `selection_context` 的优化结果。以下示例将旧文件中排名第一的候选另存到临时目录，保留风险字段和已有上下文并重新读取校验。替换输入路径即可迁移其他文件。

```bash
export PARAM_OUT="$(mktemp -d)"
uv run --locked python - <<'PY'
import json, os
from pathlib import Path
from UI.saved_parameters import read_parameter_file
source = Path("saved_params/optimization_20261112_211203.json")
row = read_parameter_file(source)[0]
item = dict(name="migrated-01", strategy=row["strategy"], config=row["config"],
            strategy_params=row["params"])
if row["context"]:
    old = json.loads(source.read_text(encoding="utf-8"))
    item.update(selection_context=row["context"], params=[old["params"][row["candidate"] - 1]])
out = Path(os.environ["PARAM_OUT"]) / "migrated-01.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(item, stream, ensure_ascii=False, indent=2)
again = read_parameter_file(out)[0]
assert all(again[key] == row[key] for key in ("strategy", "params", "config", "context"))
print(out)
PY
```

确认策略、周期、杠杆、费用和止损设置，再将新文件放入源码工作区的 `saved_params/`。移出新增文件即可撤回。缺失选参时间或来源的历史文件不能补造这些字段。需要可追溯的留出验证时请用当前行情重新选参。
