"""Structured JSON logging: one JSON object per line on stdout."""
from __future__ import annotations

import json
import logging
import sys
import time
import traceback

LOGGER = logging.getLogger("hts")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        t = record.created
        d = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        d.update(getattr(record, "fields", {}))
        if record.exc_info:
            d["error_type"] = record.exc_info[0].__name__
            d["error"] = str(record.exc_info[1])
            d["traceback"] = "".join(traceback.format_exception(*record.exc_info))[-2000:]
        return json.dumps(d, default=str, ensure_ascii=False)


def configure(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
    # the app logs one structured "request" event per call itself
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def log(event: str, level: int = logging.INFO, exc_info=None, **fields) -> None:
    LOGGER.log(level, event, extra={"fields": fields}, exc_info=exc_info)
