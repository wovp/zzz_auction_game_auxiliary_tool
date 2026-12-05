from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

import logging
from typing import Optional, Tuple

import cv2
import mss
import numpy as np

from . import winutil
from .applog import log


def list_monitors() -> List[dict]:
    """Return available monitors (1-based index matching mss.monitors[1:])."""
    with mss.mss() as sct:
        mons = []
        for idx, m in enumerate(sct.monitors[1:], start=1):
            mons.append(
                {
                    "index": idx,
                    "left": m["left"],
                    "top": m["top"],
                    "width": m["width"],
                    "height": m["height"],
                    "label": f"显示器 {idx} ({m['width']}×{m['height']})",
                }
            )
        return mons


class ScreenCaptureWorker:
    """Low-frequency background screen capturer for 16:9 game monitor."""

    def __init__(
        self,
        on_frame: Callable[[np.ndarray], None],
        monitor_index: int = 1,
        interval_sec: float = 0.85,
    ) -> None:
        self.on_frame = on_frame
        self.monitor_index = monitor_index
        self.interval_sec = interval_sec
        # 捕获范围：None = 整屏；也可按窗口客户区或自定义虚拟桌面矩形
        self.window_hwnd: Optional[int] = None
        self.region: Optional[Tuple[int, int, int, int]] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.last_error: Optional[str] = None
        self._last_error_logged: Optional[str] = None
        self.frame_count: int = 0
        self.last_capture_ms: float = 0.0

    @property
    def running(self) -> bool:
        return self._running

    def start(self, monitor_index: Optional[int] = None, interval_sec: Optional[float] = None) -> None:
        with self._lock:
            if monitor_index is not None:
                self.monitor_index = monitor_index
            if interval_sec is not None:
                self.interval_sec = max(0.3, float(interval_sec))
            if self._running:
                return
            self._running = True
            self.last_error = None
            self._last_error_logged = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            log(f"开始捕获：显示器 {self.monitor_index}，间隔 {self.interval_sec:.2f}s")

    def stop(self) -> None:
        with self._lock:
            if self._running:
                self._running = False
                log(f"停止捕获：共 {self.frame_count} 帧")

    def _capture_box(self, sct) -> dict:
        """决定 mss 抓哪块：优先窗口客户区 → 自定义矩形 → 整屏。"""
        if self.window_hwnd:
            rect = winutil.get_client_rect_screen(self.window_hwnd)
            if rect and rect[2] > 80 and rect[3] > 80:
                left, top, width, height = rect
                return {"left": left, "top": top, "width": width, "height": height}
        if self.region:
            left, top, width, height = self.region
            if width > 80 and height > 80:
                return {"left": left, "top": top, "width": width, "height": height}
        idx = self.monitor_index
        if idx < 1 or idx >= len(sct.monitors):
            idx = 1
        return sct.monitors[idx]

    def capture_once(self) -> Optional[np.ndarray]:
        with mss.mss() as sct:
            raw = sct.grab(self._capture_box(sct))
            # BGRA -> BGR
            frame = np.array(raw, dtype=np.uint8)[:, :, :3].copy()
            return frame

    def _loop(self) -> None:
        with mss.mss() as sct:
            while self._running:
                t0 = time.perf_counter()
                try:
                    raw = sct.grab(self._capture_box(sct))
                    frame = np.array(raw, dtype=np.uint8)[:, :, :3]
                    self.frame_count += 1
                    self.on_frame(frame)
                    self.last_error = None
                except Exception as exc:
                    self.last_error = str(exc)
                    if self.last_error != self._last_error_logged:
                        self._last_error_logged = self.last_error
                        log(f"捕获异常：{self.last_error}", logging.WARNING)
                elapsed = time.perf_counter() - t0
                self.last_capture_ms = round(elapsed * 1000.0, 1)
                # Always keep at least 0.35s breathing room so capture never pins CPU at 100%
                sleep_s = max(0.35, self.interval_sec - elapsed)
                # Sleep in short slices so stop() is responsive
                end_t = time.perf_counter() + sleep_s
                while self._running and time.perf_counter() < end_t:
                    time.sleep(0.05)
