"""Structured JSON-line IPC helpers shared by all MeshGen worker scripts."""

from __future__ import annotations

import json
import sys
from typing import Any

EVENT_PREFIX = "MESHGEN_EVENT:"


def emit_event(payload: dict[str, Any]) -> None:
    line = EVENT_PREFIX + json.dumps(payload, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def emit_progress(percent: float, message: str) -> None:
    emit_event(
        {
            "type": "progress",
            "percent": round(max(0.0, min(100.0, float(percent))), 1),
            "message": str(message),
        }
    )


def emit_result(**kwargs: Any) -> None:
    payload = {"type": "result"}
    payload.update(kwargs)
    emit_event(payload)


def emit_error(message: str) -> None:
    emit_event({"type": "error", "message": str(message)})
