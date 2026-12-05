from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

DEFAULT_RECORDS_PATH = Path(__file__).resolve().parents[2] / "data" / "match_records.jsonl"
DEFAULT_CLUE_EVENTS_PATH = Path(__file__).resolve().parents[2] / "data" / "clue_events.jsonl"
DEFAULT_SHOTS_DIR = Path(__file__).resolve().parents[2] / "data" / "shots"


class RoundSnapshot(BaseModel):
    """一局中某个时刻的完整快照（回合/阶段/线索/盘面/预测/成本/决策/截图）。"""

    ts: float
    round_num: int
    phase: str
    screen_type: str
    board_items: List[dict] = Field(default_factory=list)
    clues: Dict[str, Any] = Field(default_factory=dict)
    clue_cost_spent: int = 0
    total_cost: int = 0
    prediction: Dict[str, Any] = Field(default_factory=dict)
    # 复盘用：该帧截图（相对 data/shots 的路径）、当时的候选线索与参考区间
    shot: Optional[str] = None
    candidate_clues: List[dict] = Field(default_factory=list)
    ref_min: Optional[int] = None
    ref_max: Optional[int] = None
    # 当时的出价决策（verdict/safe_bid/breakeven/should_bid…）
    decision: Dict[str, Any] = Field(default_factory=dict)


class ClueEvent(BaseModel):
    """线索生命周期事件：候选出现 → 购买 → 解析进模型。"""

    ts: float
    match_id: str
    round_num: int
    phase: str
    event: str  # candidate_seen / purchased / parsed
    cards: List[dict] = Field(default_factory=list)
    detail: Dict[str, Any] = Field(default_factory=dict)


class Settlement(BaseModel):
    """结算录入 + 派生盈亏。"""

    ts: float
    actual_value: int  # 实际盲盒价值（游戏结算页）
    winning_bid: int  # 成交价；流拍填 0
    won: bool  # 是否拍得
    final_clue_cost: int
    entry_fee: int
    snap_fee: int = 0  # 抢拍费，默认 0
    net_profit: int = 0  # 净收益
    predicted_expected: float = 0.0  # 结算前一刻的预测期望
    predicted_p10: float = 0.0
    predicted_p50: float = 0.0
    bid_at_settlement: int = 0  # 我方最后出价
    notes: str = ""


class MatchRecord(BaseModel):
    match_id: str
    venue: str
    entry_fee: int
    started_at: float
    ended_at: Optional[float] = None
    rounds: List[RoundSnapshot] = Field(default_factory=list)
    settlement: Optional[Settlement] = None
    status: str = "in_progress"  # in_progress / settled / abandoned


class MatchRecorder:
    """追加式对局记录器：每局一条 JSONL，写时原子追加，读时按顺序解析。"""

    def __init__(
        self,
        path: Path = DEFAULT_RECORDS_PATH,
        clue_events_path: Path = DEFAULT_CLUE_EVENTS_PATH,
        shots_dir: Path = DEFAULT_SHOTS_DIR,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clue_events_path = Path(clue_events_path)
        self.shots_dir = Path(shots_dir)
        self.shots_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._current: Optional[MatchRecord] = None
        # 最近一次快照的指纹，用于跳过无变化的重复记录
        self._last_fingerprint: str = ""

    # ---------- 生命周期 ----------
    def _cleanup_shots(self, keep: int = 30) -> None:
        """只保留最近 N 局的截图，避免磁盘无限增长。"""
        try:
            if not self.shots_dir.exists():
                return
            dirs = sorted(
                [d for d in self.shots_dir.iterdir() if d.is_dir()],
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )
            for d in dirs[keep:]:
                for f in d.iterdir():
                    try:
                        f.unlink()
                    except Exception:
                        pass
                try:
                    d.rmdir()
                except Exception:
                    pass
        except Exception:
            pass

    def start_match(self, venue: str, entry_fee: int) -> MatchRecord:
        with self._lock:
            self._cleanup_shots()
            self._current = MatchRecord(
                match_id=time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4],
                venue=venue,
                entry_fee=entry_fee,
                started_at=time.time(),
            )
            self._last_fingerprint = ""
            return self._current

    @property
    def current(self) -> Optional[MatchRecord]:
        return self._current

    def has_current(self) -> bool:
        return self._current is not None and self._current.status == "in_progress"

    def abandon_current(self) -> None:
        with self._lock:
            if self._current and self._current.status == "in_progress":
                self._current.status = "abandoned"
                self._current.ended_at = time.time()
                self._append(self._current)
            self._current = None
            self._last_fingerprint = ""

    # ---------- 快照 ----------
    def snapshot(
        self,
        round_num: int,
        phase: str,
        screen_type: str,
        board_items: List[dict],
        clues: Dict[str, Any],
        clue_cost_spent: int,
        total_cost: int,
        prediction: Dict[str, Any],
        force: bool = False,
        shot: Optional[str] = None,
        candidate_clues: Optional[List[dict]] = None,
        ref_min: Optional[int] = None,
        ref_max: Optional[int] = None,
        decision: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """返回 True 表示确实写入了一条快照。"""
        with self._lock:
            if not self.has_current():
                return False
            fp = json.dumps(
                {
                    "r": round_num,
                    "p": phase,
                    "s": screen_type,
                    "b": board_items,
                    "c": clues,
                    "cc": clue_cost_spent,
                    "pr": prediction.get("expected_total"),
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            if not force and fp == self._last_fingerprint:
                return False
            self._last_fingerprint = fp
            self._current.rounds.append(
                RoundSnapshot(
                    ts=time.time(),
                    round_num=round_num,
                    phase=phase,
                    screen_type=screen_type,
                    board_items=board_items,
                    clues=clues,
                    clue_cost_spent=clue_cost_spent,
                    total_cost=total_cost,
                    prediction=prediction,
                    shot=shot,
                    candidate_clues=candidate_clues or [],
                    ref_min=ref_min,
                    ref_max=ref_max,
                    decision=decision or {},
                )
            )
            return True

    # ---------- 线索事件 ----------
    def clue_event(
        self,
        round_num: int,
        phase: str,
        event: str,
        cards: Optional[List[dict]] = None,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        """记录线索生命周期（候选出现/购买/解析），追加到独立的 JSONL。"""
        with self._lock:
            if not self._current:
                return
            ev = ClueEvent(
                ts=time.time(),
                match_id=self._current.match_id,
                round_num=round_num,
                phase=phase,
                event=event,
                cards=cards or [],
                detail=detail or {},
            )
            with self.clue_events_path.open("a", encoding="utf-8") as f:
                f.write(ev.model_dump_json(ensure_ascii=False) + "\n")

    def read_clue_events(self, match_id: Optional[str] = None, limit: int = 500) -> List[ClueEvent]:
        with self._lock:
            if not self.clue_events_path.exists():
                return []
            out: List[ClueEvent] = []
            with self.clue_events_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = ClueEvent.model_validate_json(line)
                    except Exception:
                        continue
                    if match_id and ev.match_id != match_id:
                        continue
                    out.append(ev)
            return out[-limit:]

    # ---------- 结算 ----------
    def settle(
        self,
        actual_value: int,
        winning_bid: int,
        won: bool,
        final_clue_cost: int,
        snap_fee: int = 0,
        bid_at_settlement: int = 0,
        notes: str = "",
        net_profit_override: Optional[int] = None,
    ) -> Optional[Settlement]:
        with self._lock:
            if not self.has_current():
                return None
            rec = self._current
            entry_fee = rec.entry_fee
            # 净收益：赢家 = 盲盒价值 − 成交价 − 入场费 − 线索费 − 抢拍费
            #        未赢 = −入场费 − 线索费 − 抢拍费
            if net_profit_override is not None:
                net = int(net_profit_override)
            else:
                net = (
                    int(actual_value) - int(winning_bid) - entry_fee - int(final_clue_cost) - int(snap_fee)
                    if won
                    else -(entry_fee + int(final_clue_cost) + int(snap_fee))
                )
            last_pred = rec.rounds[-1].prediction if rec.rounds else {}
            settlement = Settlement(
                ts=time.time(),
                actual_value=int(actual_value),
                winning_bid=int(winning_bid),
                won=bool(won),
                final_clue_cost=int(final_clue_cost),
                entry_fee=entry_fee,
                snap_fee=int(snap_fee),
                net_profit=net,
                predicted_expected=float(last_pred.get("expected_total", 0) or 0),
                predicted_p10=float(last_pred.get("p10", 0) or 0),
                predicted_p50=float(last_pred.get("p50", 0) or 0),
                bid_at_settlement=int(bid_at_settlement),
                notes=notes,
            )
            rec.settlement = settlement
            rec.status = "settled"
            rec.ended_at = settlement.ts
            self._append(rec)
            self._current = None
            self._last_fingerprint = ""
            return settlement

    # ---------- 持久化 ----------
    def _append(self, rec: MatchRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(rec.model_dump_json(ensure_ascii=False) + "\n")

    def read_all(self, limit: int = 100) -> List[MatchRecord]:
        with self._lock:
            if not self.path.exists():
                return []
            # 同一 match_id 后写的版本覆盖前一条（用于结算修正，不重复统计）
            by_id: Dict[str, MatchRecord] = {}
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = MatchRecord.model_validate_json(line)
                    except Exception:
                        continue
                    by_id[rec.match_id] = rec
            return list(by_id.values())[-limit:]

    def amend_last(
        self,
        net_profit: Optional[int] = None,
        actual_value: Optional[int] = None,
        notes: str = "",
    ) -> Optional[MatchRecord]:
        """修正最近一条已结算记录（自动记账可能被 OCR 带偏时用）。"""
        with self._lock:
            settled = [r for r in self.read_all(limit=10000) if r.settlement is not None]
            if not settled:
                return None
            rec = settled[-1]
            if net_profit is not None:
                rec.settlement.net_profit = int(net_profit)
            if actual_value is not None:
                rec.settlement.actual_value = int(actual_value)
            if notes:
                rec.settlement.notes = (
                    f"{rec.settlement.notes} | {notes}" if rec.settlement.notes else notes
                )
            rec.settlement.ts = time.time()
            self._append(rec)
            return rec

    def stats(self) -> Dict[str, Any]:
        """汇总统计：总量、胜率、总盈亏、按场馆拆分、预测误差。"""
        recs = [r for r in self.read_all(limit=10000) if r.settlement is not None]
        if not recs:
            return {"matches": 0, "message": "暂无已结算记录"}

        settled = [r for r in recs if r.settlement]
        wins = [r for r in settled if r.settlement.won]
        total_profit = sum(r.settlement.net_profit for r in settled)
        errors = [
            r.settlement.predicted_expected - r.settlement.actual_value
            for r in settled
            if r.settlement.actual_value > 0
        ]
        by_venue: Dict[str, Dict[str, float]] = {}
        for r in settled:
            v = by_venue.setdefault(
                r.venue, {"count": 0, "wins": 0, "profit": 0, "abs_error": 0.0, "error_n": 0}
            )
            v["count"] += 1
            v["wins"] += 1 if r.settlement.won else 0
            v["profit"] += r.settlement.net_profit
            if r.settlement.actual_value > 0:
                v["abs_error"] += abs(r.settlement.predicted_expected - r.settlement.actual_value)
                v["error_n"] += 1
        for v in by_venue.values():
            v["win_rate"] = round(v["wins"] / max(1, v["count"]), 3)
            v["avg_profit"] = round(v["profit"] / max(1, v["count"]), 0)
            v["avg_abs_error"] = round(v["abs_error"] / max(1, v["error_n"]), 0)

        return {
            "matches": len(settled),
            "wins": len(wins),
            "win_rate": round(len(wins) / len(settled), 3),
            "total_profit": total_profit,
            "avg_profit": round(total_profit / len(settled), 0),
            "avg_abs_prediction_error": (
                round(sum(abs(e) for e in errors) / len(errors), 0) if errors else None
            ),
            "by_venue": by_venue,
        }

    def calibration(self, min_samples: int = 8) -> Dict[str, Any]:
        """基于已结算记录给出先验校准建议（偏差方向 + 建议系数）。

        仅当用户明确要求时应用；这里只给建议，不改任何参数。
        """
        # 只用于有预测值的记录：补录/空局（predicted_expected=0）会把比值拉到 0，污染校准
        recs = [
            r for r in self.read_all(limit=10000)
            if r.settlement and r.settlement.actual_value > 0 and r.settlement.predicted_expected > 0
        ]
        if len(recs) < min_samples:
            return {
                "ready": False,
                "samples": len(recs),
                "needed": min_samples,
                "message": f"样本不足（{len(recs)}/{min_samples}），继续积累后再校准。",
            }
        ratios = [r.settlement.predicted_expected / r.settlement.actual_value for r in recs]
        mean_ratio = float(np.mean(ratios))
        suggestions = []
        if mean_ratio > 1.05:
            suggestions.append(
                f"预测系统性偏高 {((mean_ratio-1)*100):.0f}%：可下调场馆 value_decay_alpha 或 tier_probs 中高价档概率。"
            )
        elif mean_ratio < 0.95:
            suggestions.append(
                f"预测系统性偏低 {((1-mean_ratio)*100):.0f}%：可上调场馆 value_decay_alpha 或 tier_probs 中高价档概率。"
            )
        else:
            suggestions.append("预测整体无系统偏差（±5%内），暂不需要调整先验。")
        return {
            "ready": True,
            "samples": len(recs),
            "mean_ratio": round(mean_ratio, 3),
            "suggestions": suggestions,
        }
