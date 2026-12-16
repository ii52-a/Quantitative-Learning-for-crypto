import json
from typing import Annotated

import typer

Compact = Annotated[bool, typer.Option("--json", help="Emit compact JSON to stdout.")]


def emit(data, compact: bool) -> None:
    print(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=None if compact else 2),
        flush=True,
    )
