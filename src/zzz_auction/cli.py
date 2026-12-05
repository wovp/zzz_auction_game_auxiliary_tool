from __future__ import annotations

import argparse
import json
import socket
import threading
import time
import urllib.request
import webbrowser

from . import winutil
from .applog import log


def _wait_port(host: str, port: int, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def _run_server(host: str, port: int) -> None:
    import uvicorn

    uvicorn.run("zzz_auction.server:app", host=host, port=port, log_level="warning")


def main() -> None:
    parser = argparse.ArgumentParser(description="ZZZ 拍卖大亨实时预测器")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="端口 (默认 8765)")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    parser.add_argument("--overlay", action="store_true", help="悬浮 HUD 模式（置顶/半透明/鼠标穿透）")
    parser.add_argument("--console", action="store_true", help="悬浮模式下同时打开完整网页控制台")
    parser.add_argument("--overlay-size", default="380x330", help="悬浮窗尺寸，如 380x302")
    parser.add_argument("--overlay-opacity", type=int, default=92, help="悬浮窗初始不透明度 15~100")
    parser.add_argument("--overlay-pos", default="", help="悬浮窗左上角坐标，如 2100,120")
    parser.add_argument("--monitor", type=int, default=1, help="截屏显示器序号，默认 1")
    parser.add_argument("--no-auto-capture", action="store_true", help="悬浮模式启动时不自动开始捕获")
    parser.add_argument(
        "--window-title", default="",
        help="按窗口标题关键词只捕获该游戏窗口客户区，如 --window-title 绝区零",
    )
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    log(f"程序启动 mode={'overlay' if args.overlay else 'browser'} url={url}")

    # ---------- 悬浮 HUD 模式：服务跑在后台线程，主线程留给 WebView ----------
    if args.overlay:
        from .overlay import run_overlay

        threading.Thread(target=_run_server, args=(args.host, args.port), daemon=True).start()
        if not _wait_port(args.host, args.port):
            print("后端启动超时，请检查端口是否被占用。")
            return

        # 按标题关键词选中游戏窗口（只抓客户区，比整屏轻）
        if args.window_title:
            wins = winutil.list_visible_windows()
            keyword = args.window_title.lower()
            matches = [w for w in wins if keyword in w["title"].lower()]
            if matches:
                target = matches[0]
                try:
                    req = urllib.request.Request(
                        url + "/api/capture/target",
                        data=json.dumps({"mode": "window", "hwnd": target["hwnd"]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=3):
                        pass
                    print(f"已选中窗口：{target['title']}（{target['width']}×{target['height']}）")
                except Exception as exc:
                    print(f"选中窗口失败：{exc}")
            else:
                print(f"未找到标题含「{args.window_title}」的窗口，仍按整屏捕获。")

        # 悬浮模式没有网页控制台可点，启动即自动开始捕获
        if not args.no_auto_capture:
            try:
                req = urllib.request.Request(
                    url + "/api/capture/start",
                    data=json.dumps(
                        {"monitor_index": args.monitor, "interval_sec": 0.9}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    ok = json.load(resp).get("running")
                print(f"已自动开始捕获：显示器 {args.monitor}（{ok}）")
            except Exception as exc:
                print(f"自动开始捕获失败：{exc}；可按 Ctrl+Alt+C 重试。")

        try:
            w, h = (int(v) for v in args.overlay_size.lower().split("x"))
        except Exception:
            w, h = 380, 330
        pos = None
        if args.overlay_pos:
            try:
                px, py = (int(v) for v in args.overlay_pos.split(","))
                pos = (px, py)
            except Exception:
                pos = None

        if args.console:
            threading.Thread(
                target=lambda: (time.sleep(0.8), webbrowser.open(url)), daemon=True
            ).start()

        print(f"悬浮 HUD 已启动，后端: {url}")
        print("鼠标：直接拖顶栏移动（默认不穿透）")
        print("热键: Ctrl+Alt+C 暂停/继续捕获 | Ctrl+Alt+E 一键记账 | Ctrl+Alt+O 鼠标穿透")
        print("      Ctrl+Alt+H 显示/隐藏 | Ctrl+Alt+↑↓ 透明度")
        print("关闭悬浮窗即退出。")
        try:
            run_overlay(
                url, width=w, height=h, opacity=args.overlay_opacity, pos=pos,
                monitor_index=args.monitor,
            )
        except ImportError:
            print("未安装 pywebview，退回浏览器版 HUD（请手动置顶浏览器窗口）。")
            print(f"请访问: {url}/hud")
            webbrowser.open(url + "/hud")
            try:
                while True:
                    time.sleep(3600)
            except KeyboardInterrupt:
                pass
        return

    # ---------- 普通模式：浏览器控制台 ----------
    if not args.no_browser:

        def _open() -> None:
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    print(f"ZZZ 拍卖大亨预测器已启动: {url}")
    _run_server(args.host, args.port)


if __name__ == "__main__":
    main()
