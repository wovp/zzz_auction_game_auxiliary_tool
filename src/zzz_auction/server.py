from __future__ import annotations

import atexit
import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import winutil
from .applog import log, read_recent
from .capture import ScreenCaptureWorker, list_monitors
from .catalog import CollectibleCatalog, VENUE_PROFILES
from .clue_advisor import ClueAdvisor
from .models import (
    CATEGORY_NAMES,
    LABEL_TO_QUALITY,
    MatchState,
    PredictionResult,
    QUALITY_LABELS,
    StatRow,
)
from .predictor import AuctionPredictor
from .record import MatchRecorder
from .vision import BoardVisionParser, MatchStateTracker

STATIC_DIR = Path(__file__).resolve().parent / "static"

# 截图文件名里用英文阶段标识，避免中文路径在 URL/工具链里出问题
PHASE_SLUG = {
    "线索购买": "buy",
    "公共线索": "public",
    "线索拍卖": "auction",
    "抢拍阶段": "snap",
    "出价阶段": "bid",
}

app = FastAPI(title="ZZZ 拍卖大亨预测器")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AppEngine:
    def __init__(self) -> None:
        self.catalog = CollectibleCatalog()
        self.parser = BoardVisionParser()
        self.tracker = MatchStateTracker(self.parser)
        self.predictor = AuctionPredictor(self.catalog)
        self.clue_advisor = ClueAdvisor(self.catalog)
        self._compute_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self.last_prediction: Optional[PredictionResult] = None
        self.last_predict_ms: float = 0.0
        self._last_predict_error: Optional[str] = None
        self._state_snapshot: dict = self.tracker.state.model_dump()
        self._pred_snapshot: Optional[dict] = None
        self.recorder = MatchRecorder()
        # 结算页只做标记，不立即收尾；等用户点「记账」时才把 rounds 一起落盘。
        # 若看到结算页后直接开了新局，旧局以 abandoned 落盘，至少保住过程。
        self._seen_debrief = False
        # 预测解耦：捕获线程只做识别，预测放到独立线程，队列深度 1（新状态覆盖旧状态）
        self._pred_queue: queue.Queue = queue.Queue(maxsize=1)
        self._pred_thread = threading.Thread(target=self._prediction_loop, daemon=True)
        self._pred_thread.start()
        self.worker = ScreenCaptureWorker(on_frame=self._on_frame, monitor_index=1, interval_sec=1.0)
        # 只在阶段/回合变化时写日志，避免每秒刷屏
        self._last_state_sig: Optional[tuple] = None
        # 轮次留档：每轮/每阶段存一张截图；线索事件去重签名
        self._shot_key: Optional[tuple] = None
        self._clue_cards_sig: Optional[tuple] = None
        self._clue_field_seen: int = 0
        self._last_clue_cost: int = 0
        # 出价轨迹：记录每次 current_bid 变化，用于反推竞拍加价间隔
        self._last_bid_seen: int = 0
        # 自动结算：连续多帧解析一致才落盘，避免 OCR 抖动写错账
        self._debrief_sig: Optional[tuple] = None
        self._debrief_hits: int = 0
        self._auto_settled_id: Optional[str] = None
        self.last_settlement: Optional[dict] = None
        # 退出时把未结算的当前局落盘，避免「玩完直接关程序」导致整局过程丢失
        atexit.register(self._save_on_exit)
        log("服务初始化完成（摄像机/预测线程已就绪）")

    def _save_on_exit(self) -> None:
        try:
            if self.recorder.has_current():
                rounds = len(self.recorder.current.rounds)
                self.recorder.abandon_current()
                log(f"程序退出：未结算对局已落盘（{rounds} 轮快照，status=abandoned）")
        except Exception:
            pass

    def _publish_snapshot(self, state: MatchState, pred: Optional[PredictionResult]) -> None:
        st_dict = state.model_dump()
        pr_dict = pred.model_dump() if pred else None
        with self._snapshot_lock:
            self._state_snapshot = st_dict
            self._pred_snapshot = pr_dict
            self.last_prediction = pred

    def _prediction_loop(self) -> None:
        """后台预测线程：只处理最新状态，识别线程再也不会被 predict 阻塞。"""
        while True:
            state = self._pred_queue.get()
            try:
                t0 = time.perf_counter()
                pred = self.predictor.predict(state, n_sim=1500)
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                with self._snapshot_lock:
                    self.last_predict_ms = ms
                    self.last_prediction = pred
                    self._pred_snapshot = pred.model_dump()
                    # 记录用最新预测补齐快照
                    if self.recorder.has_current():
                        self.recorder.snapshot(
                            round_num=state.round_num,
                            phase=state.phase,
                            screen_type=state.screen_type,
                            board_items=[bi.model_dump() for bi in state.board_items],
                            clues=state.clues.model_dump(),
                            clue_cost_spent=state.clue_cost_spent,
                            total_cost=pred.total_cost,
                            prediction=pred.model_dump(),
                            force=True,
                        )
            except Exception as exc:
                with self._snapshot_lock:
                    self.last_predict_ms = -1.0
                    self._last_predict_error = str(exc)
                log(f"预测异常: {exc}", logging.ERROR)
            finally:
                self._pred_queue.task_done()

    def _maybe_save_shot(self, frame_bgr, state: MatchState) -> Optional[str]:
        """每轮/每阶段（含结算页）保存首张截图，返回相对路径。"""
        if not self.recorder.has_current():
            return None
        if state.screen_type == "debrief":
            # 结算页专门存一张：用来核对「实际物品/实际价值」与盘面展示数量的差异。
            # 等一帧再存，避免存到开箱动画还没展开的瞬间。
            if self._debrief_hits < 1:
                return None
            key = ("debrief", 0, "debrief")
            slug = "debrief"
            prefix = ""
        else:
            if not state.in_auction:
                return None
            key = (state.round_num, state.screen_type, state.phase)
            # 盘面还没识别出东西时先不存，避免留一堆空白帧
            if state.screen_type == "board" and len(state.board_items) < 5:
                return None
            slug = PHASE_SLUG.get(state.phase, "x")
            prefix = f"r{state.round_num}"
        if key == self._shot_key:
            return None
        folder = self.recorder.current_shot_dir
        if folder is None:
            return None
        name = (
            f"{slug}_{time.strftime('%H%M%S')}.jpg"
            if not prefix
            else f"{prefix}_{slug}_{time.strftime('%H%M%S')}.jpg"
        )
        try:
            folder.mkdir(parents=True, exist_ok=True)
            small = frame_bgr
            h, w = frame_bgr.shape[:2]
            if w > 1280:
                small = cv2.resize(
                    frame_bgr, (1280, int(round(h * 1280.0 / w))), interpolation=cv2.INTER_AREA
                )
            cv2.imwrite(str(folder / name), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            self._shot_key = key
            return f"shots/{name}"
        except Exception as exc:
            log(f"截图保存失败：{exc}", logging.WARNING)
            return None

    def _save_diagnostics(
        self, state: MatchState, pred: Optional[PredictionResult], shot: Optional[str]
    ) -> Optional[str]:
        """把这一阶段「OCR 读到什么 → 解析成什么 → 怎么决策」完整落一份 JSON。"""
        if not shot or not self.recorder.has_current():
            return None
        match_id = self.recorder.current.match_id
        folder = self.recorder.matches_dir / match_id / "diagnostics"
        name = f"{Path(shot).stem}.json"
        parser = getattr(self.tracker, "parser", None)
        quality_counts: dict = {}
        for it in state.board_items:
            if it.quality:
                quality_counts[str(it.quality)] = quality_counts.get(str(it.quality), 0) + 1
        pd = pred.model_dump() if pred else {}
        payload = {
            "ts": time.time(),
            "match_id": match_id,
            "round_num": state.round_num,
            "phase": state.phase,
            "screen_type": state.screen_type,
            "shot": shot,
            # 1) OCR 原始层：每个 ROI 的文本、坐标、置信度（含被过滤的低分项）
            "ocr": list(getattr(parser, "last_ocr", []) or []),
            # 2) 解析层：盘面物品、线索、参考区间、候选卡
            "parsed": {
                "ref_min": state.clues.ref_min,
                "ref_max": state.clues.ref_max,
                "board_count": len(state.board_items),
                "quality_counts": quality_counts,
                "board_items": [
                    {
                        "r": [it.r0, it.c0, it.r1, it.c1],
                        "q": it.quality,
                        "cat": it.category_id,
                        "cells": it.cells,
                        "full": it.is_full_info,
                        "outline": it.has_outline,
                    }
                    for it in state.board_items
                ],
                "clues": state.clues.model_dump(),
                "candidate_clues": [c.model_dump() for c in state.candidate_clues],
                # 结算页解析（实际价值/成交价/是否拍得），用于核对盘面展示是否完整
                "debrief": state.debrief or {},
                "venue": self.catalog.venue,
                "detected_venue": getattr(self.tracker, "detected_venue", None),
                "clue_cost_spent": state.clue_cost_spent,
            },
            # 3) 决策层：预测明细与处理说明
            "prediction": (
                {
                    k: pd.get(k)
                    for k in (
                        "expected_total", "median_total", "p10", "p50", "p90",
                        "breakeven_price", "safe_bid", "total_cost", "verdict",
                        "should_bid", "profit_prob_now", "unknown_cells", "unknown_expected",
                    )
                }
                if pd
                else {}
            ),
            "decision": (
                {
                    "verdict": pd.get("verdict"),
                    "should_bid": pd.get("should_bid"),
                    "safe_bid": pd.get("safe_bid"),
                    "breakeven": pd.get("breakeven_price"),
                    "expected_total": pd.get("expected_total"),
                }
                if pd
                else {}
            ),
            "notes": list(pd.get("notes") or []),
            "item_estimates": pd.get("item_estimates") or [],
        }
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(
                json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            return f"diagnostics/{name}"
        except Exception as exc:
            log(f"诊断保存失败：{exc}", logging.WARNING)
            return None

    @staticmethod
    def _clue_field_count(clues) -> int:
        n = 1 if clues.total_items else 0
        rows = list(clues.by_quality.values()) + list(clues.by_category.values()) + list(
            clues.by_cell_size.values()
        )
        for st in rows:
            n += sum(
                1
                for f in ("count", "total_cells", "total_value", "avg_value")
                if getattr(st, f, None) is not None
            )
        return n

    def _maybe_record_bid(self, state: MatchState) -> None:
        """记录每次出价变化：用来分析竞拍的固定加价间隔与出价节奏。"""
        if not self.recorder.has_current() or not state.in_auction:
            return
        bid = int(getattr(state, "current_bid", 0) or 0)
        if bid == self._last_bid_seen:
            return
        prev = self._last_bid_seen
        self._last_bid_seen = bid
        if bid <= 0:
            return
        folder = self.recorder.matches_dir / self.recorder.current.match_id
        try:
            with (folder / "bids.jsonl").open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "round": state.round_num,
                            "phase": state.phase,
                            "prev": prev,
                            "bid": bid,
                            "delta": (bid - prev) if prev > 0 else None,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        except Exception:
            pass

    def _record_calibration(self, state: MatchState) -> None:
        """把「揭示所有信息」线索匹配到的具体藏品沉淀成真值样本。

        这条样本能同时校准两件事：
        1. 该品质的实际价值（图鉴均值普遍偏高：S 级均值 40.5 万，实测样本 9.5 万）
        2. 「颜色 → 品质」映射（格子判成 A，但真值是 S 时，说明该颜色其实是 S）
        """
        if not self.recorder.has_current():
            return
        match_id = self.recorder.current.match_id
        for it in state.board_items:
            if not (it.is_full_info and it.exact_item_id):
                continue
            c = self.catalog.by_id.get(it.exact_item_id)
            if c is None:
                continue
            self.recorder.record_calibration(
                match_id,
                {
                    "item_id": c.item_id,
                    "name": c.name,
                    "actual_quality": c.quality,
                    "value": c.value,
                    "rows": c.rows,
                    "cols": c.cols,
                    "category_id": c.category_id,
                    "color_quality": it.color_quality,
                },
            )

    def _detect_clue_events(self, state: MatchState) -> None:
        """记录线索全生命周期：候选出现 → 购买（线索费增加）→ 解析进模型（字段增长）。"""
        if not state.in_auction or not self.recorder.has_current():
            return
        cards = [c.model_dump() for c in state.candidate_clues]
        card_sig = tuple(
            (c.get("desc"), tuple(c.get("kinds") or []), c.get("verdict")) for c in cards
        )
        if cards and card_sig != self._clue_cards_sig:
            self._clue_cards_sig = card_sig
            best = max(cards, key=lambda c: c.get("score") or 0)
            self.recorder.clue_event(
                state.round_num,
                state.phase,
                "candidate_seen",
                cards=cards,
                detail={"best_slot": (best.get("slot") or 0) + 1, "best_verdict": best.get("verdict")},
            )
        if state.clue_cost_spent > self._last_clue_cost:
            delta = state.clue_cost_spent - self._last_clue_cost
            self._last_clue_cost = state.clue_cost_spent
            # 刚买到线索 → 提示玩家打开线索栏，让程序读到新内容
            state.clue_hint = "买到线索了 · 请打开「表格 / 记录」"
            state.clue_hint_kind = "need"
            state.clue_hint_at = time.time()
            self.recorder.clue_event(
                state.round_num,
                state.phase,
                "purchased",
                cards=cards,
                detail={"cost_delta": delta, "clue_cost_total": state.clue_cost_spent},
            )

        # 玩家已经打开了线索栏，但还没读到新字段 → 显示「正在读取」
        if state.screen_type in ("clue_table", "clue_log") and state.clue_hint_kind == "need":
            state.clue_hint = "正在读取线索…"
            state.clue_hint_kind = "reading"
            state.clue_hint_at = time.time()

        n_fields = self._clue_field_count(state.clues)
        if n_fields > self._clue_field_seen:
            self._clue_field_seen = n_fields
            state.clue_hint = f"✅ 线索已更新（{n_fields} 项）"
            state.clue_hint_kind = "done"
            state.clue_hint_at = time.time()
            self.recorder.clue_event(
                state.round_num,
                state.phase,
                "parsed",
                detail={
                    "field_count": n_fields,
                    "clues": state.clues.model_dump(),
                    "raw": list(state.clues.raw_texts)[-8:],
                },
            )

    def _on_frame(self, frame_bgr) -> None:
        with self._compute_lock:
            state = self.tracker.update(frame_bgr)
            sig = (state.screen_type, state.phase, state.round_num)
            if sig != self._last_state_sig:
                self._last_state_sig = sig
                qc: dict = {}
                for it in state.board_items:
                    if it.quality:
                        qc[str(it.quality)] = qc.get(str(it.quality), 0) + 1
                log(
                    f"阶段变化 screen={sig[0]} phase={sig[1]} round={sig[2]} "
                    f"盘面={len(state.board_items)} 品质={qc or '-'} "
                    f"候选线索={len(state.candidate_clues)} "
                    f"ref={state.clues.ref_min}~{state.clues.ref_max} "
                    f"场馆={getattr(self.tracker, 'detected_venue', None) or self.catalog.venue} "
                    f"(诊断: diagnostics/{sig[2]}_{PHASE_SLUG.get(sig[1], 'x')}*.json)"
                )
            pred = self.last_prediction
            # 场馆自动识别：OCR 到新场馆且与当前不同则切换先验（用户手动切换仍优先）
            detected = getattr(self.tracker, "detected_venue", None)
            if detected and detected != self.catalog.venue:
                self.catalog.set_venue(detected)
            # 候选线索推荐（轻量，识别线程同步算，快照直接带分数）
            if state.candidate_clues:
                self.clue_advisor.advise(state, pred, state.candidate_clues)
            if state.in_auction and (self.tracker.last_changed or pred is None):
                # 只把状态丢进队列，不在这里 predict（队列满则覆盖，保证实时性）
                try:
                    self._pred_queue.put_nowait(state.model_copy(deep=True))
                except queue.Full:
                    try:
                        self._pred_queue.get_nowait()
                    except queue.Empty:
                        pass
                    self._pred_queue.put_nowait(state.model_copy(deep=True))
            # 留档：每轮/每阶段首张截图 + 诊断 JSON + 线索事件
            shot = self._maybe_save_shot(frame_bgr, state)
            diag = self._save_diagnostics(state, pred, shot) if shot else None
            self._detect_clue_events(state)
            self._maybe_record_bid(state)
            self._record_calibration(state)
            self._publish_snapshot(state, pred)
            self._auto_record(state, pred, shot, diag)

    def _auto_record(
        self,
        state: MatchState,
        pred: Optional[PredictionResult],
        shot: Optional[str] = None,
        diag: Optional[str] = None,
    ) -> None:
        """自动记录：进入拍卖开新局，玩法变化写一轮快照，结算页等待记账后收尾。"""
        if state.screen_type == "debrief":
            # 绝不能在这里 abandon_current()：那会让结算新建一个 rounds=[] 的空局，
            # 整局过程全部丢失。结算页属于当前局，保留 rounds 并尝试自动记账。
            self._seen_debrief = True
            if shot:
                # 结算页也落一条快照（含截图与解析结果），用于核对
                # 「盘面展示了几件」vs「盲盒实际有多少价值」
                total_cost = (
                    pred.total_cost if pred else self.catalog.entry_fee + state.clue_cost_spent
                )
                decision = (
                    {
                        "verdict": pred.verdict,
                        "should_bid": pred.should_bid,
                        "safe_bid": pred.safe_bid,
                        "breakeven": pred.breakeven_price,
                        "expected_total": pred.expected_total,
                    }
                    if pred
                    else {}
                )
                self.recorder.snapshot(
                    round_num=state.round_num,
                    phase="结算",
                    screen_type="debrief",
                    board_items=[bi.model_dump() for bi in state.board_items],
                    clues=state.clues.model_dump(),
                    clue_cost_spent=state.clue_cost_spent,
                    total_cost=total_cost,
                    prediction=(pred.model_dump() if pred else {}),
                    shot=shot,
                    diag=diag,
                    ref_min=state.clues.ref_min,
                    ref_max=state.clues.ref_max,
                    decision=decision,
                    force=True,
                )
            self._maybe_auto_settle(state)
            return
        if not state.in_auction:
            return
        if self._seen_debrief:
            # 看过结算页却没记账就进了新局：旧局原样落盘，至少保住过程中的 rounds。
            if self.recorder.has_current():
                self.recorder.abandon_current()
            self._seen_debrief = False
        if self.recorder.has_current() and self.recorder.current.rounds:
            # 回合数倒退 = 已经开了新一局（结算页没识别到时也能正确分界）
            last_round = self.recorder.current.rounds[-1].round_num
            if state.round_num and state.round_num < last_round and state.round_num <= 2:
                self.recorder.abandon_current()
                log(
                    f"检测到新一局（回合 {last_round}→{state.round_num}），"
                    f"上一局过程已落盘"
                )
        if not self.recorder.has_current():
            self.recorder.start_match(self.catalog.venue, self.catalog.entry_fee)
            # 新局：重置留档去重状态，保证第一轮一定存图
            self._shot_key = None
            self._clue_cards_sig = None
            self._clue_field_seen = 0
            self._last_clue_cost = state.clue_cost_spent
            self._last_bid_seen = 0
            log(f"新对局开始 venue={self.catalog.venue} 入场费={self.catalog.entry_fee} id={self.recorder.current.match_id}")
        total_cost = pred.total_cost if pred else self.catalog.entry_fee + state.clue_cost_spent
        decision = (
            {
                "verdict": pred.verdict,
                "should_bid": pred.should_bid,
                "safe_bid": pred.safe_bid,
                "breakeven": pred.breakeven_price,
                "expected_total": pred.expected_total,
                "profit_prob_now": pred.profit_prob_now,
            }
            if pred
            else {}
        )
        written = self.recorder.snapshot(
            round_num=state.round_num,
            phase=state.phase,
            screen_type=state.screen_type,
            board_items=[bi.model_dump() for bi in state.board_items],
            clues=state.clues.model_dump(),
            clue_cost_spent=state.clue_cost_spent,
            total_cost=total_cost,
            prediction=(pred.model_dump() if pred else {}),
            shot=shot,
            diag=diag,
            candidate_clues=[c.model_dump() for c in state.candidate_clues],
            ref_min=state.clues.ref_min,
            ref_max=state.clues.ref_max,
            decision=decision,
            force=bool(shot),  # 有截图的那一帧必须落一条，便于按图复盘
        )
        if written:
            c = state.clues
            n_clue = len(c.by_quality) + len(c.by_category) + len(c.by_cell_size) + (1 if c.total_items else 0)
            if pred:
                log(
                    f"快照 r{state.round_num} {state.phase} 盘面={len(state.board_items)} 线索={n_clue} "
                    f"ref={c.ref_min}~{c.ref_max} 成本={total_cost} "
                    f"期望={pred.expected_total:.0f} 保本={pred.breakeven_price:.0f}"
                )
            else:
                log(f"快照 r{state.round_num} {state.phase} 盘面={len(state.board_items)} 线索={n_clue} 成本={total_cost}")

    def _maybe_auto_settle(self, state: MatchState) -> None:
        """结算页自动记账：连续 2 帧解析结果一致才落盘，避免 OCR 抖动记错。"""
        if not self.recorder.has_current():
            return
        db = state.debrief or {}
        try:
            actual = int(db.get("actual_value") or 0)
        except (TypeError, ValueError):
            return
        if actual <= 0:
            return
        # 只比「实际价值」这一个字段：成交价/是否拍得/收益都容易因 OCR 抖动变化，
        # 任何一个跳变都会把确认计数重置，导致结算迟迟不触发（用户反馈"等好久"）。
        sig = actual
        if sig != self._debrief_sig:
            self._debrief_sig = sig
            self._debrief_hits = 1
            return
        self._debrief_hits += 1
        if self._debrief_hits < 2:
            return
        match = self.recorder.current
        if match is None or self._auto_settled_id == match.match_id:
            return

        # 结算页标题 OCR 不可靠时，「我的出价 vs 成交价」是硬约束：
        # 出价明显低于成交价，就不可能拍得（实测出现过 25 万判成拍得的情况）。
        won = bool(db.get("won"))
        winning_bid = int(db.get("winning_bid") or 0)
        cur_bid = int(getattr(state, "current_bid", 0) or 0)
        if won and cur_bid > 0 and winning_bid > 0 and cur_bid < winning_bid * 0.9:
            log(
                f"结算页判为拍得，但我的出价 {cur_bid:,} 远低于成交 {winning_bid:,}，"
                f"按未拍得处理"
            )
            won = False

        if won:
            profit = db.get("winner_profit")
            if profit is None:
                profit = db.get("my_profit")
        else:
            allp = db.get("all_profits") or []
            profit = allp[0] if allp else db.get("my_profit")
        try:
            result = self.recorder.settle(
                actual_value=actual,
                winning_bid=winning_bid,
                won=won,
                final_clue_cost=int(state.clue_cost_spent or 0),
                snap_fee=0,
                bid_at_settlement=0,
                notes="自动结算",
                net_profit_override=(
                    int(profit) if profit is not None and abs(int(profit)) > 1 else None
                ),
            )
        except Exception as exc:
            log(f"自动结算失败：{exc}", logging.ERROR)
            return
        self._auto_settled_id = match.match_id
        if result:
            self.last_settlement = {
                "match_id": match.match_id,
                "net_profit": result.net_profit,
                "won": result.won,
                "actual_value": result.actual_value,
                "winning_bid": result.winning_bid,
                "ts": result.ts,
            }
            log(
                f"自动结算 id={match.match_id} {'拍得' if result.won else '未得'} "
                f"净收益={result.net_profit} 实际={result.actual_value}"
            )

    def recompute(self) -> Optional[PredictionResult]:
        with self._compute_lock:
            t0 = time.perf_counter()
            pred = self.predictor.predict(self.tracker.state, n_sim=1500)
            with self._snapshot_lock:
                self.last_predict_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                self.last_prediction = pred
                self._pred_snapshot = pred.model_dump()
                self._state_snapshot = self.tracker.state.model_dump()
            return pred

    def reset(self) -> None:
        with self._compute_lock:
            self.recorder.abandon_current()
            self._seen_debrief = False
            self._debrief_sig = None
            self._debrief_hits = 0
            self._shot_key = None
            self._clue_cards_sig = None
            self._clue_field_seen = 0
            self._last_clue_cost = 0
            self._last_bid_seen = 0
            self.tracker.reset()
            self._publish_snapshot(self.tracker.state, None)


engine = AppEngine()


class StartCaptureReq(BaseModel):
    monitor_index: int = 1
    interval_sec: float = 0.9


class VenueReq(BaseModel):
    venue: str


class EconomicsReq(BaseModel):
    clue_cost: Optional[int] = None  # 本局已花线索费
    current_bid: Optional[int] = None  # 当前拍卖最高价；传 -1 表示清空


class CaptureTargetReq(BaseModel):
    mode: str  # fullscreen / window / region
    hwnd: Optional[int] = None
    left: Optional[int] = None
    top: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    monitor_index: Optional[int] = None


class SettlementReq(BaseModel):
    actual_value: int  # 实际盲盒价值（结算页）
    winning_bid: int = 0  # 成交价；流拍填 0
    won: bool = False  # 是否拍得
    final_clue_cost: Optional[int] = None  # 不填则用当前录入值
    snap_fee: int = 0  # 抢拍费，默认 0
    bid_at_settlement: int = 0  # 我方最后出价
    net_profit: Optional[int] = None  # 游戏结算页给出的官方净收益，优先使用
    notes: str = ""


@app.post("/api/venue")
def set_venue(req: VenueReq):
    if req.venue not in VENUE_PROFILES:
        raise HTTPException(status_code=400, detail="无效场次")
    with engine._compute_lock:
        engine.catalog.set_venue(req.venue)
    if engine.tracker.state.in_auction:
        engine.recompute()
    return get_state()


class ManualClueReq(BaseModel):
    kind: str  # "quality" | "category" | "cell_size" | "total_items"
    key: Optional[str] = None  # "C"/"B"/"A"/"S"/"Z" or category_id "1".."6" or cell_size "1".."12"
    count: Optional[int] = None
    total_cells: Optional[int] = None
    total_value: Optional[int] = None
    avg_value: Optional[float] = None


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/hud")
def hud():
    """悬浮 HUD 专用的精简页面（也可直接在浏览器里打开）。"""
    return FileResponse(str(STATIC_DIR / "hud.html"))


@app.get("/api/monitors")
def get_monitors():
    return {"monitors": list_monitors()}


@app.post("/api/capture/start")
def start_capture(req: StartCaptureReq):
    engine.worker.start(monitor_index=req.monitor_index, interval_sec=req.interval_sec)
    return {"ok": True, "running": engine.worker.running}


@app.get("/api/windows")
def get_windows():
    """列出可捕获的窗口（标题 + 客户区位置/尺寸）。"""
    return {"windows": winutil.list_visible_windows()}


@app.post("/api/capture/target")
def set_capture_target(req: CaptureTargetReq):
    """切换捕获范围：整屏 / 某个窗口客户区 / 自定义虚拟桌面矩形。"""
    with engine._compute_lock:
        w = engine.worker
        if req.mode == "fullscreen":
            w.window_hwnd = None
            w.region = None
            if req.monitor_index is not None:
                w.monitor_index = max(1, int(req.monitor_index))
            desc = f"整屏（显示器 {w.monitor_index}）"
        elif req.mode == "window":
            if not req.hwnd:
                raise HTTPException(status_code=400, detail="缺少 hwnd")
            w.window_hwnd = int(req.hwnd)
            w.region = None
            desc = f"窗口 hwnd={req.hwnd}"
        elif req.mode == "region":
            values = (req.left, req.top, req.width, req.height)
            if any(v is None for v in values):
                raise HTTPException(status_code=400, detail="区域需要 left/top/width/height")
            w.window_hwnd = None
            w.region = (int(req.left), int(req.top), int(req.width), int(req.height))
            desc = f"区域 {w.region}"
        else:
            raise HTTPException(status_code=400, detail="无效捕获模式")
        log(f"捕获范围切换：{desc}")
    return {"ok": True, "target": desc}


@app.post("/api/capture/stop")
def stop_capture():
    engine.worker.stop()
    return {"ok": True, "running": engine.worker.running}


@app.post("/api/capture/once")
def capture_once(req: StartCaptureReq):
    engine.worker.monitor_index = req.monitor_index
    frame = engine.worker.capture_once()
    if frame is None:
        raise HTTPException(status_code=500, detail="截屏失败")
    engine._on_frame(frame)
    return get_state()


@app.post("/api/economics")
def set_economics(req: EconomicsReq):
    """录入本局线索花费与当前拍卖价，立即重算净收益决策。"""
    with engine._compute_lock:
        st = engine.tracker.state
        if req.clue_cost is not None:
            st.clue_cost_spent = max(0, int(req.clue_cost))
        if req.current_bid is not None:
            st.current_bid = max(0, int(req.current_bid))
        # 成本变化也写一条快照，保证记录里有成本演进
        if engine.recorder.has_current() and engine.last_prediction is not None:
            engine.recorder.snapshot(
                round_num=st.round_num,
                phase=st.phase,
                screen_type=st.screen_type,
                board_items=[bi.model_dump() for bi in st.board_items],
                clues=st.clues.model_dump(),
                clue_cost_spent=st.clue_cost_spent,
                total_cost=(engine.last_prediction.total_cost),
                prediction=engine.last_prediction.model_dump(),
                force=True,
            )
    engine.recompute()
    return get_state()


@app.post("/api/settlement")
def submit_settlement(req: SettlementReq):
    """结算录入：计算本局净收益并落盘。"""
    with engine._compute_lock:
        st = engine.tracker.state
        if not engine.recorder.has_current():
            # 刚自动记账过的不允许重复提交，否则会新建空局污染统计
            ls = engine.last_settlement
            if ls and (time.time() - float(ls.get("ts") or 0)) < 120:
                raise HTTPException(
                    status_code=409,
                    detail="本局已自动记账，如需修改请调用 /api/settlement/amend",
                )
            # 若还没开记录（例如跳过了识别），先补一个当前局
            engine.recorder.start_match(engine.catalog.venue, engine.catalog.entry_fee)
        clue_cost = (
            st.clue_cost_spent if req.final_clue_cost is None else max(0, int(req.final_clue_cost))
        )
        settled_id = engine.recorder.current.match_id if engine.recorder.current else "?"
        result = engine.recorder.settle(
            actual_value=req.actual_value,
            winning_bid=req.winning_bid,
            won=req.won,
            final_clue_cost=clue_cost,
            snap_fee=req.snap_fee,
            bid_at_settlement=req.bid_at_settlement,
            notes=req.notes,
            net_profit_override=req.net_profit,
        )
        engine._seen_debrief = False
        engine._debrief_sig = None
        engine._debrief_hits = 0
    if result:
        engine.last_settlement = {
            "match_id": settled_id,
            "net_profit": result.net_profit,
            "won": result.won,
            "actual_value": result.actual_value,
            "winning_bid": result.winning_bid,
            "ts": result.ts,
        }
        log(
            f"对局结算 id={settled_id} "
            f"{'拍得' if result.won else '未得'} 净收益={result.net_profit} "
            f"预测={result.predicted_expected:.0f} 实际={result.actual_value}"
        )
    return {"ok": result is not None, "settlement": result.model_dump() if result else None}


class AmendReq(BaseModel):
    net_profit: Optional[int] = None
    actual_value: Optional[int] = None
    notes: str = "手动修正"


@app.post("/api/settlement/amend")
def amend_last_settlement(req: AmendReq):
    """修正最近一局（自动结算被 OCR 误读时的兜底）。"""
    with engine._compute_lock:
        rec = engine.recorder.amend_last(
            net_profit=req.net_profit,
            actual_value=req.actual_value,
            notes=req.notes,
        )
        if rec and rec.settlement:
            engine.last_settlement = {
                "match_id": rec.match_id,
                "net_profit": rec.settlement.net_profit,
                "won": rec.settlement.won,
                "actual_value": rec.settlement.actual_value,
                "winning_bid": rec.settlement.winning_bid,
                "ts": rec.settlement.ts,
            }
    log(f"修正最近一局：{req.net_profit} / {req.actual_value}")
    return {"ok": rec is not None, "match_id": rec.match_id if rec else None}


@app.get("/api/records")
def get_records(limit: int = 100):
    # 只返回摘要：完整 rounds（含盘面物品）走 /api/rounds/{id}，
    # 否则 50 局一起返回会有几十 MB，前端会卡死。
    recs = engine.recorder.read_all(limit=limit)
    brief = []
    for r in recs:
        item = r.model_dump(exclude={"rounds"})
        item["round_count"] = len(r.rounds)
        brief.append(item)
    return {
        "records": brief,
        "stats": engine.recorder.stats(),
    }


@app.get("/api/debrief")
def get_debrief():
    """返回结算页自动解析结果，供前端一键填入结算表单。"""
    return engine.tracker.state.debrief or {}


@app.get("/api/records/stats")
def get_record_stats():
    return engine.recorder.stats()


@app.get("/api/records/calibration")
def get_calibration():
    return engine.recorder.calibration()


@app.get("/api/calibration/samples")
def get_calibration_samples():
    """单件真值样本报告：各品质实际价值 vs 图鉴均值、颜色映射准确率。"""
    return engine.recorder.calibration_report()


@app.get("/diagnostics/{match_id}/{filename}")
def get_diagnostics(match_id: str, filename: str):
    """阶段诊断 JSON：OCR 原文 + 解析结果 + 决策依据。"""
    data = engine.recorder.read_diag(Path(match_id).name, Path(filename).name)
    if not data:
        raise HTTPException(status_code=404, detail="诊断不存在")
    return Response(content=data, media_type="application/json")


@app.get("/shots/{match_id}/{filename}")
def get_shot(match_id: str, filename: str):
    """轮次截图：支持本局目录与归档 zip。"""
    data = engine.recorder.read_shot(Path(match_id).name, Path(filename).name)
    if not data:
        raise HTTPException(status_code=404, detail="截图不存在")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/rounds/{match_id}")
def get_match_rounds(match_id: str):
    """一局的完整回放：每轮截图 + 当时的识别内容 + 决策 + 线索事件。"""
    rec = engine.recorder.find_match(match_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="对局不存在")

    def quality_counts(items: list) -> dict:
        out: dict = {}
        for it in items:
            q = it.get("quality")
            if q:
                out[str(q)] = out.get(str(q), 0) + 1
        return out

    rounds = []
    for r in rec.rounds:
        rounds.append(
            {
                "ts": r.ts,
                "round_num": r.round_num,
                "phase": r.phase,
                "screen_type": r.screen_type,
                "board_count": len(r.board_items),
                "quality_counts": quality_counts(r.board_items),
                "clue_cost_spent": r.clue_cost_spent,
                "total_cost": r.total_cost,
                "ref_min": r.ref_min,
                "ref_max": r.ref_max,
                "shot_url": f"/shots/{rec.match_id}/{Path(r.shot).name}" if r.shot else None,
                "diag_url": (
                    f"/diagnostics/{rec.match_id}/{Path(r.diag).name}" if r.diag else None
                ),
                "candidate_clues": r.candidate_clues,
                "decision": r.decision,
                "prediction": {
                    k: r.prediction.get(k)
                    for k in ("expected_total", "p10", "p50", "breakeven_price", "safe_bid", "verdict")
                    if k in r.prediction
                },
            }
        )
    # 出价轨迹（若有）：用于分析竞拍的固定加价间隔
    bids = []
    bids_path = engine.recorder.matches_dir / match_id / "bids.jsonl"
    if bids_path.exists():
        try:
            for line in bids_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    bids.append(json.loads(line))
        except Exception:
            bids = []

    return {
        "match_id": rec.match_id,
        "venue": rec.venue,
        "entry_fee": rec.entry_fee,
        "status": rec.status,
        "settlement": rec.settlement.model_dump() if rec.settlement else None,
        "rounds": rounds,
        "clue_events": [e.model_dump() for e in engine.recorder.read_clue_events(match_id=match_id)],
        "bids": bids,
    }


@app.get("/api/logs")
def get_logs(limit: int = 200):
    """返回运行日志尾部（data/app.log），便于网页端直接排查。"""
    lines = read_recent(limit=min(1000, max(1, int(limit))))
    return {"path": "data/app.log", "lines": lines}


@app.post("/api/reset")
def reset_match():
    engine.reset()
    return {"ok": True}


@app.post("/api/clue")
def add_manual_clue(req: ManualClueReq):
    with engine._compute_lock:
        clues = engine.tracker.state.clues

        def mark(kind: str, key, field: str) -> None:
            k = clues.field_key(kind, key, field)
            if k not in clues.manual_keys:
                clues.manual_keys.append(k)

        if req.kind == "total_items" and req.count is not None:
            clues.total_items = req.count
            mark("total_items", "", "value")
        elif req.kind == "highest_quality":
            if req.key is None or req.key == "":
                clues.highest_quality = None
            else:
                q = LABEL_TO_QUALITY.get(req.key.upper())
                if q is None:
                    raise HTTPException(status_code=400, detail="无效品质")
                clues.highest_quality = q
        elif req.kind == "quality" and req.key:
            q = LABEL_TO_QUALITY.get(req.key.upper())
            if q is None:
                raise HTTPException(status_code=400, detail="无效品质")
            st = clues.by_quality.setdefault(q, StatRow())
            if req.count is not None:
                st.count = req.count; mark("quality", q, "count")
            if req.total_cells is not None:
                st.total_cells = req.total_cells; mark("quality", q, "total_cells")
            if req.total_value is not None:
                st.total_value = req.total_value; mark("quality", q, "total_value")
            if req.avg_value is not None:
                st.avg_value = req.avg_value; mark("quality", q, "avg_value")
        elif req.kind == "category" and req.key:
            cid = int(req.key)
            st = clues.by_category.setdefault(cid, StatRow())
            if req.count is not None:
                st.count = req.count; mark("category", cid, "count")
            if req.total_cells is not None:
                st.total_cells = req.total_cells; mark("category", cid, "total_cells")
            if req.total_value is not None:
                st.total_value = req.total_value; mark("category", cid, "total_value")
            if req.avg_value is not None:
                st.avg_value = req.avg_value; mark("category", cid, "avg_value")
        elif req.kind == "cell_size" and req.key:
            sz = int(req.key)
            st = clues.by_cell_size.setdefault(sz, StatRow())
            if req.avg_value is not None:
                st.avg_value = req.avg_value; mark("size", sz, "avg_value")
            if req.count is not None:
                st.count = req.count; mark("size", sz, "count")
            if req.total_cells is not None:
                st.total_cells = req.total_cells; mark("size", sz, "total_cells")
            if req.total_value is not None:
                st.total_value = req.total_value; mark("size", sz, "total_value")
        engine.tracker.state.in_auction = True
    engine.recompute()
    return get_state()


@app.get("/api/state")
def get_state():
    with engine._snapshot_lock:
        st_dict = engine._state_snapshot
        pr_dict = engine._pred_snapshot
    return {
        "capture": {
            "running": engine.worker.running,
            "monitor_index": engine.worker.monitor_index,
            "interval_sec": engine.worker.interval_sec,
            "frame_count": engine.worker.frame_count,
            "last_capture_ms": engine.worker.last_capture_ms,
            "last_predict_ms": engine.last_predict_ms,
            "last_error": engine.worker.last_error,
            "target_mode": (
                "window" if engine.worker.window_hwnd else "region" if engine.worker.region else "fullscreen"
            ),
            "target_hwnd": engine.worker.window_hwnd,
            "target_region": engine.worker.region,
        },
        "state": st_dict,
        "prediction": pr_dict,
        "record": {
            "active": engine.recorder.has_current(),
            "rounds": len(engine.recorder.current.rounds) if engine.recorder.current else 0,
            "venue": engine.recorder.current.venue if engine.recorder.current else None,
            "seen_debrief": engine._seen_debrief,
            "last_settlement": engine.last_settlement,
        },
        "meta": {
            "quality_labels": QUALITY_LABELS,
            "category_names": CATEGORY_NAMES,
            "sprites_loaded": len(engine.parser.sprites),
            "venue": engine.catalog.venue,
            "detected_venue": getattr(engine.tracker, "detected_venue", None),
            "entry_fee": engine.catalog.entry_fee,
            "venues": [
                {"id": k, "name": v["name"], "entry_fee": v.get("entry_fee", 0)}
                for k, v in VENUE_PROFILES.items()
            ],
        },
    }
