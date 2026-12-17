import json
import math
import os
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = PROJECT_ROOT / "web_quant"
RUNTIME = Path(os.environ.get("QUANTLAB_WEB_RUNTIME", WEB_ROOT / "runtime"))
PARAMETERS = PROJECT_ROOT / "saved_params"


def clean(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, (Path, Enum)):
        return str(value.value) if isinstance(value, Enum) else str(value)
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if is_dataclass(value):
        return {field.name: clean(getattr(value, field.name)) for field in fields(value)}
    return str(value)


def atomic_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(
            json.dumps(clean(value), ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def curve_points(series, limit=2000):
    if series is None or series.empty:
        return []
    stride = max(1, math.ceil(len(series) / limit))
    selected = series.iloc[::stride]
    if selected.index[-1] != series.index[-1]:
        selected = pd.concat([selected, series.iloc[-1:]])
    return [
        {"time": int(pd.Timestamp(t).timestamp()), "value": float(v)} for t, v in selected.items()
    ]


def file_name(name):
    name = name.strip()
    if (
        not name
        or name in (".", "..")
        or len(name) > 160
        or any(char in name for char in '/\\:*?"<>|')
    ):
        raise ValueError("请输入有效的文件名")
    return name.removesuffix(".json")
