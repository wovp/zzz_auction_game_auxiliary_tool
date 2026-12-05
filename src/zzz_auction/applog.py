"""轻量运行日志：固定落盘到 data/app.log，只记关键事件，避免每帧刷屏。"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import List

LOG_PATH = Path(__file__).resolve().parents[2] / "data" / "app.log"
_LOGGER = logging.getLogger("zzz_auction")

if not _LOGGER.handlers:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        _handler = RotatingFileHandler(
            str(LOG_PATH), maxBytes=2_000_000, backupCount=2, encoding="utf-8"
        )
        _handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            )
        )
        _LOGGER.addHandler(_handler)
        _LOGGER.setLevel(logging.INFO)
        _LOGGER.propagate = False
    except Exception:
        pass


def log(message: str, level: int = logging.INFO) -> None:
    """写一条运行日志；写失败时静默，绝不影响捕获/识别主流程。"""
    try:
        _LOGGER.log(level, message)
    except Exception:
        pass


def read_recent(limit: int = 200) -> List[str]:
    """读取最近 N 行日志，供接口/页面查看。"""
    try:
        if not LOG_PATH.exists():
            return []
        with LOG_PATH.open("r", encoding="utf-8", errors="replace") as f:
            return f.readlines()[-limit:]
    except Exception:
        return []
