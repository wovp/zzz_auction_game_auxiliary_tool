"""悬浮 HUD 模式：把 Web 控制台变成一个始终置顶、半透明、可鼠标穿透的小窗。

技术路线和 akasha-navigator 一致 —— WebView2 内核 + 原生窗口属性：
  1. frameless + 置顶          -> 盖在游戏上面
  2. SetLayeredWindowAttributes -> 整体半透明（能看见下面的游戏）
  3. WS_EX_TRANSPARENT          -> 鼠标穿透（点击落到游戏里）
  4. SetWindowDisplayAffinity   -> 对截屏不可见（不污染自己的盘面识别）
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Optional

from . import winutil
from .applog import log

HUD_TITLE = "ZZZ-AUCTION-HUD"
OPACITY_STEPS = (100, 88, 76, 64, 52, 40)


class HudController:
    """管理 HUD 窗口的原生属性，并把它暴露给页面 JS 调用。"""

    def __init__(
        self,
        opacity: int = 92,
        pos: Optional[tuple] = None,
        base_url: str = "http://127.0.0.1:8765",
        monitor_index: int = 1,
    ) -> None:
        self.hwnd: Optional[int] = None
        self.opacity_index = self._nearest_step(opacity)
        # 默认不穿透：鼠标可直接拖动/点按钮。需要穿透时按 Ctrl+Alt+O 切换。
        self.click_through = False
        self._visible = True
        self._hotkeys: Optional[winutil.HotkeyListener] = None
        self._window = None
        self._pos = pos
        self._width = 380
        self._fitted_height = 0
        self.base_url = base_url.rstrip("/")
        self.monitor_index = monitor_index
        self.last_settle: str = ""
        self.last_settle_ts: float = 0.0
        self.last_action: str = ""
        self.last_action_ts: float = 0.0
        self._move_mode: bool = False

    # ---------- 内部 ----------
    @staticmethod
    def _nearest_step(pct: int) -> int:
        best = 0
        for i, v in enumerate(OPACITY_STEPS):
            if abs(v - pct) < abs(OPACITY_STEPS[best] - pct):
                best = i
        return best

    @property
    def opacity(self) -> int:
        return OPACITY_STEPS[self.opacity_index]

    def _apply_all(self) -> None:
        if not self.hwnd:
            return
        winutil.set_topmost(self.hwnd, True)
        winutil.set_tool_window(self.hwnd, True)
        winutil.set_opacity(self.hwnd, self.opacity)
        winutil.set_click_through(self.hwnd, self.click_through)
        winutil.set_capture_excluded(self.hwnd)

    # ---------- 生命周期 ----------
    def attach(self, window) -> None:
        self._window = window
        hwnd = winutil.hwnd_from_window(window)
        if hwnd is None:
            hwnd = winutil.find_window_by_title(HUD_TITLE)
        self.hwnd = hwnd
        self._place()
        self._apply_all()
        self._start_hotkeys()

    def _place(self) -> None:
        """把窗口挪到右上角。

        注意：pywebview 创建窗口时按 DIP 缩放坐标，而 GetWindowRect/SetWindowPos
        用的是真实像素。所以位置统一在拿到 HWND 之后自己算，避免两套坐标系打架。
        """
        if not self.hwnd:
            return
        if self._pos is not None:
            winutil.move_window(self.hwnd, self._pos[0], self._pos[1])
            return
        rect = winutil.get_window_rect(self.hwnd)
        if rect is None:
            return
        left, top, right, bottom = rect
        w, h = right - left, bottom - top
        ax, ay, aw, ah = winutil.primary_work_area()
        margin = 24
        winutil.move_window(self.hwnd, ax + aw - w - margin, ay + margin)

    def _start_hotkeys(self) -> None:
        hk = winutil.HotkeyListener()
        # Ctrl+Alt+C 捕获开关 / Ctrl+Alt+E 一键记账
        # Ctrl+Alt+O 鼠标穿透 / Ctrl+Alt+H 显示隐藏 / 方向键调透明度
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, ord("C"), self.toggle_capture)
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, ord("O"), self.toggle_click_through)
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, ord("H"), self.toggle_visible)
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, ord("E"), self.quick_settle)
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, 0x26, self.opacity_up)     # VK_UP
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, 0x28, self.opacity_down)   # VK_DOWN
        hk.start()
        self._hotkeys = hk

    def shutdown(self) -> None:
        if self._hotkeys:
            self._hotkeys.stop()

    # ---------- 热键操作 ----------
    def _notify(self, msg: str) -> None:
        self.last_action = msg
        self.last_action_ts = time.time()

    def toggle_move_mode(self) -> bool:
        """Ctrl+Alt+D：临时关闭穿透以拖动窗口/点按钮，再按一次锁定。"""
        self._move_mode = self.click_through
        self.click_through = not self._move_mode
        if self.hwnd:
            winutil.set_click_through(self.hwnd, self.click_through)
        self._notify(
            "✥ 移动模式：拖动顶栏定位，再按 Ctrl+Alt+D 锁定" if self._move_mode
            else "🔒 已锁定（鼠标穿透）"
        )
        log(f"热键 D：移动模式 {'开' if self._move_mode else '关'}")
        return self._move_mode

    def toggle_capture(self) -> bool:
        """Ctrl+Alt+C：暂停/继续捕获。"""
        try:
            with urllib.request.urlopen(self.base_url + "/api/state", timeout=2) as resp:
                running = bool(json.load(resp).get("capture", {}).get("running"))
            if running:
                req = urllib.request.Request(
                    self.base_url + "/api/capture/stop", data=b"", method="POST"
                )
            else:
                req = urllib.request.Request(
                    self.base_url + "/api/capture/start",
                    data=json.dumps(
                        {"monitor_index": self.monitor_index, "interval_sec": 0.9}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
            with urllib.request.urlopen(req, timeout=3) as resp:
                result = json.load(resp)
            self._notify(
                "⏸ 已暂停捕获" if running else f"▶ 已开始捕获（显示器 {self.monitor_index}）"
            )
            log(f"热键 C：{'暂停' if running else '开始'}捕获（显示器 {self.monitor_index}）")
            return bool(result.get("running"))
        except Exception as exc:
            self._notify("⚠ 捕获切换失败：" + str(exc)[:30])
            return False

    def get_last_action(self) -> dict:
        return {"msg": self.last_action, "ts": self.last_action_ts}

    def get_move_mode(self) -> bool:
        return self._move_mode

    def get_click_through(self) -> bool:
        return self.click_through

    # ---------- 闭环记账 ----------
    def quick_settle(self) -> str:
        """Ctrl+Alt+E：用结算页自动解析结果一键记账，穿透模式下也能触发。"""
        try:
            # 已自动记账时不再重复提交（否则会新建一个空局）
            with urllib.request.urlopen(self.base_url + "/api/state", timeout=2) as resp:
                snapshot = json.load(resp)
            rec = snapshot.get("record") or {}
            if not rec.get("active"):
                ls = rec.get("last_settlement")
                self.last_settle = (
                    "✅ 已自动记账：净收益 {:+,}，无需重复操作".format(ls["net_profit"])
                    if ls
                    else "⚠ 当前没有进行中的对局"
                )
                self.last_settle_ts = time.time()
                return self.last_settle
            with urllib.request.urlopen(self.base_url + "/api/debrief", timeout=2) as resp:
                db = json.load(resp)
            if not db or not db.get("actual_value"):
                self.last_settle = "⚠ 结算数据未识别，请用网页版手动记账"
                return self.last_settle
            profit = db.get("my_profit")
            payload = {
                "actual_value": int(db.get("actual_value") or 0),
                "winning_bid": int(db.get("winning_bid") or 0),
                "won": bool(db.get("won")),
                "final_clue_cost": None,  # 让后端沿用已录入的线索费
                "snap_fee": 0,
                "bid_at_settlement": 0,
                "net_profit": (
                    int(profit) if profit is not None and abs(float(profit)) > 1 else None
                ),
                "notes": "HUD 热键记账",
            }
            req = urllib.request.Request(
                self.base_url + "/api/settlement",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                result = json.load(resp)
            s = result.get("settlement")
            if not s:
                self.last_settle = "⚠ 记账失败，请用网页版手动记账"
            else:
                all_p = db.get("all_profits") or []
                slot_hint = "（假设你在第1位）" if not db.get("won") and all_p else ""
                self.last_settle = "✅ 已记账：净收益 {:+,}{} · 预测 {:,.0f} vs 实际 {:,.0f}".format(
                    s["net_profit"], slot_hint, s["predicted_expected"], s["actual_value"]
                )
        except Exception as exc:
            self.last_settle = "⚠ 记账失败：{}".format(str(exc)[:40])
        self.last_settle_ts = time.time()
        log(f"热键 E 记账：{self.last_settle}")
        return self.last_settle

    def get_last_settle(self) -> dict:
        """页面轮询展示热键记账结果（带时间戳，避免上一局消息残留）。"""
        return {"msg": self.last_settle, "ts": self.last_settle_ts}

    # ---------- 给 JS 调的 API ----------
    def begin_drag(self) -> bool:
        if self.hwnd:
            winutil.begin_drag(self.hwnd)
            return True
        return False

    def fit_height(self, css_height: int, dpr: float = 1.0) -> int:
        """由页面按自身内容高度回调。

        页面报的是 CSS 像素，而 SetWindowPos 吃真实像素，所以要乘 devicePixelRatio。
        只有这样在 125% / 150% / 175% 各种缩放下窗口才不会被裁掉底部。
        """
        h = max(180, min(900, int(css_height)))
        if self.hwnd is None:
            return h
        if abs(h - self._fitted_height) <= 2 and self._fitted_height:
            return self._fitted_height
        self._fitted_height = h
        try:
            scale = float(dpr) if dpr and float(dpr) > 0.5 else 1.0
            phys_w = int(round(self._width * scale))
            phys_h = int(round(h * scale))
            # 只改大小、不重新定位：否则每次内容变高都会把窗口弹回右上角，
            # 用户手动拖到别处后会被"拽回去"，看起来就是拖不动。
            winutil.resize_window(self.hwnd, phys_w, phys_h)
            self._apply_all()
        except Exception:
            pass
        return h

    def move_by(self, dx: int, dy: int) -> None:
        """按像素增量移动窗口（HUD 顶栏拖拽用，比 WM_NCLBUTTONDOWN 可靠）。"""
        if not self.hwnd:
            return
        rect = winutil.get_window_rect(self.hwnd)
        if not rect:
            return
        left, top, _, _ = rect
        winutil.move_window(self.hwnd, left + int(dx), top + int(dy))

    def toggle_click_through(self) -> bool:
        self.click_through = not self.click_through
        self._move_mode = not self.click_through
        if self.hwnd:
            winutil.set_click_through(self.hwnd, self.click_through)
        return self.click_through

    def _nudge(self, dx: int, dy: int) -> None:
        """移动模式下用方向键微调窗口位置（真实像素坐标）。"""
        if not self.hwnd:
            return
        rect = winutil.get_window_rect(self.hwnd)
        if not rect:
            return
        left, top, _, _ = rect
        winutil.move_window(self.hwnd, left + dx, top + dy)

    def move_left(self) -> None:
        if self._move_mode:
            self._nudge(-20, 0)

    def move_right(self) -> None:
        if self._move_mode:
            self._nudge(20, 0)

    def move_up(self) -> None:
        if self._move_mode:
            self._nudge(0, -20)
        else:
            self.opacity_up()

    def move_down(self) -> None:
        if self._move_mode:
            self._nudge(0, 20)
        else:
            self.opacity_down()

    def cycle_opacity(self) -> int:
        self.opacity_index = (self.opacity_index + 1) % len(OPACITY_STEPS)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def opacity_up(self) -> int:
        self.opacity_index = max(0, self.opacity_index - 1)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def opacity_down(self) -> int:
        self.opacity_index = min(len(OPACITY_STEPS) - 1, self.opacity_index + 1)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def hide_hud(self) -> None:
        self._set_visible(False)

    def toggle_visible(self) -> bool:
        self._set_visible(not self._visible)
        return self._visible

    def _set_visible(self, visible: bool) -> None:
        self._visible = visible
        if self._window is None:
            return
        try:
            if visible:
                self._window.show()
                if self.hwnd:
                    winutil.set_topmost(self.hwnd, True)
                    winutil.set_capture_excluded(self.hwnd)
            else:
                self._window.hide()
        except Exception:
            pass


def run_overlay(
    url: str,
    width: int = 380,
    height: int = 330,
    opacity: int = 92,
    pos: Optional[tuple] = None,
    monitor_index: int = 1,
) -> None:
    """阻塞运行悬浮窗（必须在主线程调用）。"""
    import webview  # 延迟导入，非 overlay 模式不需要

    hud_url = url.rstrip("/") + "/hud"
    controller = HudController(opacity=opacity, pos=pos, base_url=url, monitor_index=monitor_index)
    controller._width = width

    window = webview.create_window(
        HUD_TITLE,
        url=hud_url,
        width=width,
        height=height,
        frameless=True,
        easy_drag=False,      # 用自绘拖拽条，避免抢占按钮点击
        on_top=True,
        resizable=True,
        js_api=controller,
        background_color="#0b0e14",
    )

    def _on_shown(win=window):
        # 等 WebView 真正出画面再改窗口样式，否则 Handle 可能还没建好
        for _ in range(50):
            time.sleep(0.05)
            hwnd = winutil.hwnd_from_window(win) or winutil.find_window_by_title(HUD_TITLE)
            if hwnd:
                controller.attach(win)
                break

    def _bootstrap(*_ignored):
        threading.Thread(target=_on_shown, daemon=True).start()

    try:
        webview.start(_bootstrap, window, debug=False)
    finally:
        controller.shutdown()
