"""Windows 原生窗口工具：置顶 / 透明度 / 鼠标穿透 / 截图排除 / 全局热键。

全部用 ctypes 调用 user32，不依赖 pywin32，避免额外安装负担。
仅在 Windows 上可用；其它平台所有函数都是安全的空操作。
"""

from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes
from typing import Callable, List, Optional, Tuple

IS_WINDOWS = sys.platform == "win32"

# ---------------- 常量 ----------------
GWL_EXSTYLE = -20
GWL_STYLE = -16

WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_APPWINDOW = 0x00040000

LWA_ALPHA = 0x00000002

HWND_TOPMOST = -1
HWND_NOTOPMOST = -2
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040

WDA_NONE = 0x00000000
WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011

WM_HOTKEY = 0x0312
WM_NCLBUTTONDOWN = 0x00A1
HTCAPTION = 2

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

if IS_WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    # 64 位下必须用 Ptr 版本，否则会截断句柄
    if hasattr(_user32, "SetWindowLongPtrW"):
        _SetWindowLongPtr = _user32.SetWindowLongPtrW
        _GetWindowLongPtr = _user32.GetWindowLongPtrW
    else:  # 32 位 Python
        _SetWindowLongPtr = _user32.SetWindowLongW
        _GetWindowLongPtr = _user32.GetWindowLongW

    _SetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    _SetWindowLongPtr.restype = ctypes.c_ssize_t
    _GetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int]
    _GetWindowLongPtr.restype = ctypes.c_ssize_t
else:
    _user32 = None
    _kernel32 = None
    _SetWindowLongPtr = None
    _GetWindowLongPtr = None


def hwnd_from_window(window) -> Optional[int]:
    """从 pywebview 的 Window 对象里挖出真正的 HWND。

    pywebview 各版本/后端暴露方式不同（native / gui / Handle），
    这里逐个尝试，最后退化为按标题查找。
    """
    if window is None:
        return None
    for attr in ("native", "gui"):
        obj = getattr(window, attr, None)
        if obj is None:
            continue
        handle = getattr(obj, "Handle", None)
        if handle is None:
            continue
        for conv in ("ToInt64", "ToInt32"):
            fn = getattr(handle, conv, None)
            if fn is not None:
                try:
                    return int(fn())
                except Exception:
                    pass
        try:
            return int(handle)
        except Exception:
            pass
    title = getattr(window, "title", None)
    if title:
        return find_window_by_title(title)
    return None


def find_window_by_title(title: str) -> Optional[int]:
    if not IS_WINDOWS or not title:
        return None
    hwnd = _user32.FindWindowW(None, title)
    return int(hwnd) if hwnd else None


def get_ex_style(hwnd: int) -> int:
    if not IS_WINDOWS or not hwnd:
        return 0
    return int(_GetWindowLongPtr(hwnd, GWL_EXSTYLE))


def set_topmost(hwnd: int, on: bool = True) -> None:
    if not IS_WINDOWS or not hwnd:
        return
    _user32.SetWindowPos(
        hwnd,
        HWND_TOPMOST if on else HWND_NOTOPMOST,
        0, 0, 0, 0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
    )


def set_opacity(hwnd: int, percent: float) -> None:
    """整体窗口透明度（20~100），等效 akasha-navigator 的透明度调节。"""
    if not IS_WINDOWS or not hwnd:
        return
    pct = max(15.0, min(100.0, float(percent)))
    ex = get_ex_style(hwnd)
    if not ex & WS_EX_LAYERED:
        _SetWindowLongPtr(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED)
    alpha = int(round(pct / 100.0 * 255))
    _user32.SetLayeredWindowAttributes(hwnd, 0, alpha, LWA_ALPHA)


def set_click_through(hwnd: int, on: bool) -> bool:
    """鼠标穿透：开启后点击直接落到下面的游戏窗口。"""
    if not IS_WINDOWS or not hwnd:
        return False
    ex = get_ex_style(hwnd)
    new_ex = (ex | WS_EX_LAYERED | WS_EX_TRANSPARENT) if on else (ex & ~WS_EX_TRANSPARENT)
    _SetWindowLongPtr(hwnd, GWL_EXSTYLE, new_ex)
    _user32.SetWindowPos(
        hwnd, 0, 0, 0, 0, 0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    )
    return on


def is_click_through(hwnd: int) -> bool:
    return bool(get_ex_style(hwnd) & WS_EX_TRANSPARENT)


def set_tool_window(hwnd: int, on: bool = True) -> None:
    """从 Alt+Tab 列表里隐藏，像个真正的 HUD。"""
    if not IS_WINDOWS or not hwnd:
        return
    ex = get_ex_style(hwnd)
    new_ex = (ex | WS_EX_TOOLWINDOW) & ~WS_EX_APPWINDOW if on else (ex & ~WS_EX_TOOLWINDOW) | WS_EX_APPWINDOW
    _SetWindowLongPtr(hwnd, GWL_EXSTYLE, new_ex)


def strip_caption(hwnd: int) -> None:
    """去掉标题栏和可调边框（无边框窗口兜底）。"""
    if not IS_WINDOWS or not hwnd:
        return
    style = int(_GetWindowLongPtr(hwnd, GWL_STYLE))
    style &= ~(WS_CAPTION | WS_THICKFRAME)
    _SetWindowLongPtr(hwnd, GWL_STYLE, style)
    _user32.SetWindowPos(
        hwnd, 0, 0, 0, 0, 0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    )


def set_capture_excluded(hwnd: int) -> bool:
    """让本窗口对屏幕截图 API 不可见 —— 关键一步！

    否则 mss 截屏会把悬浮窗自己也截进去，盘面识别直接被自己的 HUD 污染。
    Win10 2004+ 支持 WDA_EXCLUDEFROMCAPTURE；老系统退化为 WDA_MONITOR。
    """
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        if _user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            return True
    except Exception:
        pass
    try:
        return bool(_user32.SetWindowDisplayAffinity(hwnd, WDA_MONITOR))
    except Exception:
        return False


def begin_drag(hwnd: int) -> None:
    """模拟按住标题栏拖动（HUD 无边框窗口拖拽用）。"""
    if not IS_WINDOWS or not hwnd:
        return
    _user32.ReleaseCapture()
    _user32.SendMessageW(hwnd, WM_NCLBUTTONDOWN, HTCAPTION, 0)


def move_window(hwnd: int, x: int, y: int) -> None:
    if not IS_WINDOWS or not hwnd:
        return
    _user32.SetWindowPos(hwnd, 0, int(x), int(y), 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)


def resize_window(hwnd: int, width: int, height: int) -> None:
    """按真实像素改窗口大小。

    pywebview 的 window.resize() 会按它自己那套 DPI 系数缩放，
    在 175% 缩放的屏幕上会算错（窗口只有应有的一半），所以这里直接用 Win32。
    """
    if not IS_WINDOWS or not hwnd:
        return
    _user32.SetWindowPos(
        hwnd, 0, 0, 0, max(120, int(width)), max(120, int(height)),
        SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
    )


def get_window_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    if not IS_WINDOWS or not hwnd:
        return None
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return rect.left, rect.top, rect.right, rect.bottom


def primary_work_area() -> Tuple[int, int, int, int]:
    """主显示器工作区（已扣掉任务栏），返回 (left, top, width, height)。"""
    if not IS_WINDOWS:
        return 0, 0, 1920, 1080
    rect = wintypes.RECT()
    if _user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
        return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
    return 0, 0, _user32.GetSystemMetrics(0), _user32.GetSystemMetrics(1)


def get_client_rect_screen(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """窗口客户区在虚拟桌面的 (left, top, width, height)，不含标题栏/边框。"""
    if not IS_WINDOWS or not hwnd:
        return None
    rect = wintypes.RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    pt = wintypes.POINT(0, 0)
    if not _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return pt.x, pt.y, rect.right - rect.left, rect.bottom - rect.top


def list_visible_windows(min_width: int = 400, min_height: int = 240) -> List[dict]:
    """列出可见顶层窗口（标题 + 客户区矩形，虚拟桌面坐标），供区域捕获选择。"""
    if not IS_WINDOWS:
        return []
    results: List[dict] = []
    WndEnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        try:
            if not _user32.IsWindowVisible(hwnd):
                return True
            buf = ctypes.create_unicode_buffer(512)
            _user32.GetWindowTextW(hwnd, buf, 512)
            title = buf.value.strip()
            if not title:
                return True
            r = get_client_rect_screen(int(hwnd))
            if not r or r[2] < min_width or r[3] < min_height:
                return True
            results.append({
                "hwnd": int(hwnd),
                "title": title,
                "left": r[0], "top": r[1], "width": r[2], "height": r[3],
            })
        except Exception:
            pass
        return True

    _user32.EnumWindows(WndEnumProc(_cb), 0)
    return results


class HotkeyListener:
    """独立线程里跑 RegisterHotKey + GetMessage 循环。

    不需要管理员权限，也不需要键盘钩子，比 keyboard 库干净得多。
    """

    def __init__(self) -> None:
        self._bindings: List[Tuple[int, int, int, Callable[[], None]]] = []
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._thread_id: Optional[int] = None
        self._next_id = 1

    def register(self, modifiers: int, vk: int, callback: Callable[[], None]) -> None:
        hid = self._next_id
        self._next_id += 1
        self._bindings.append((hid, modifiers, vk, callback))

    def start(self) -> None:
        if not IS_WINDOWS or not self._bindings or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        self._thread_id = _kernel32.GetCurrentThreadId()
        ok_ids = set()
        for hid, mods, vk, _cb in self._bindings:
            if _user32.RegisterHotKey(None, hid, mods | MOD_NOREPEAT, vk):
                ok_ids.add(hid)
        handlers = {hid: cb for hid, _m, _v, cb in self._bindings}
        msg = wintypes.MSG()
        while not self._stop.is_set():
            got = _user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if got == 0 or got == -1:
                break
            if msg.message == WM_HOTKEY:
                cb = handlers.get(int(msg.wParam))
                if cb is not None:
                    try:
                        cb()
                    except Exception:
                        pass
        for hid in ok_ids:
            _user32.UnregisterHotKey(None, hid)

    def stop(self) -> None:
        self._stop.set()
        if self._thread_id:
            _user32.PostThreadMessageW(self._thread_id, 0x0012, 0, 0)  # WM_QUIT
