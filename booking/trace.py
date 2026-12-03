from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path


def jsonl_sink(path: str | Path) -> Callable[[dict], None]:
    """Return a trace sink that appends each event, plus an ISO `ts`, as one JSON line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def sink(event: dict) -> None:
        line = json.dumps({**event, "ts": datetime.now().isoformat()}, default=str)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    return sink
