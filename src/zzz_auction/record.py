from __future__ import annotations

import json
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_MATCHES_DIR = DATA_DIR / "matches"
DEFAULT_CALIBRATION_DIR = DATA_DIR / "calibration"
DEFAULT_CALIBRATION_PATH = DEFAULT_CALIBRATION_DIR / "samples.jsonl"
ARCHIVE_DIRNAME = "archive"
ARCHIVE_BATCH = 50  # 每满 50 局整批压缩归档

# 旧版单文件存储（用于一次性迁移）
LEGACY_RECORDS_PATH = DATA_DIR / "match_records.jsonl"
LEGACY_CLUE_EVENTS_PATH = DATA_DIR / "clue_events.jsonl"
LEGACY_SHOTS_DIR = DATA_DIR / "shots"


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
    # 复盘用：该帧截图与诊断（相对本局目录的路径）
    shot: Optional[str] = None
    diag: Optional[str] = None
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


def _rm_tree(path: Path) -> None:
    """递归删除目录（先文件后目录，避免 rm -rf 式粗放删除）。"""
    if not path.exists():
        return
    for p in sorted(path.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        try:
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
        except Exception:
            pass
    try:
        path.rmdir()
    except Exception:
        pass


class MatchRecorder:
    """按局分目录存储：

        data/matches/{match_id}/
            match.json           该局完整记录（rounds + settlement）
            clue_events.jsonl   该局线索事件
            shots/*.jpg          该局截图
        data/matches/archive/batch-0001.zip
            每满 50 局整批压缩，原目录删除
    """

    def __init__(
        self,
        matches_dir: Path = DEFAULT_MATCHES_DIR,
        legacy_records_path: Path = LEGACY_RECORDS_PATH,
        legacy_clue_events_path: Path = LEGACY_CLUE_EVENTS_PATH,
        legacy_shots_dir: Path = LEGACY_SHOTS_DIR,
        calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    ) -> None:
        self.matches_dir = Path(matches_dir)
        self.archive_dir = self.matches_dir / ARCHIVE_DIRNAME
        self.matches_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        # 单件真值样本（来自「揭示所有信息」线索的缩略图精确匹配）
        self.calibration_path = Path(calibration_path)
        self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
        self._calib_seen: set = set()
        self._load_calib_seen()

        self._legacy_records = Path(legacy_records_path)
        self._legacy_clues = Path(legacy_clue_events_path)
        self._legacy_shots = Path(legacy_shots_dir)
        self._lock = threading.RLock()
        self._current: Optional[MatchRecord] = None
        self._last_fingerprint: str = ""
        # 草稿落盘节流：进行中的局每 30 秒写一次 match.json，
        # 避免进程中断/未结算时整局数据丢失（实测 e691 就是这样全丢了）。
        self._draft_ts: float = 0.0
        self._archive_cache: Dict[str, List[MatchRecord]] = {}
        # read_all 聚合缓存：局数多时避免每次请求都重新解析几十 MB
        self._cache_ts: float = 0.0
        self._cache_recs: List[MatchRecord] = []
        self.migrate_legacy()

    # ---------- 路径 ----------
    @property
    def shots_dir(self) -> Path:
        """兼容旧调用：截图根目录（实际在 {matches_dir}/{id}/shots）。"""
        return self.matches_dir

    @property
    def current_shot_dir(self) -> Optional[Path]:
        if not self._current:
            return None
        return self.matches_dir / self._current.match_id / "shots"

    def _match_dir(self, match_id: str) -> Path:
        return self.matches_dir / match_id

    def _completed_dirs(self) -> List[Path]:
        """已有 match.json 的局目录（进行中的局不参与归档）。"""
        out = []
        try:
            for d in self.matches_dir.iterdir():
                if d.is_dir() and d.name != ARCHIVE_DIRNAME and (d / "match.json").exists():
                    out.append(d)
        except Exception:
            pass
        return out

    @staticmethod
    def _dir_started_at(d: Path) -> float:
        try:
            data = json.loads((d / "match.json").read_text(encoding="utf-8"))
            return float(data.get("started_at") or 0.0)
        except Exception:
            try:
                return d.stat().st_mtime
            except Exception:
                return 0.0

    # ---------- 单件真值样本（自校准） ----------
    def _load_calib_seen(self) -> None:
        try:
            if self.calibration_path.exists():
                for line in self.calibration_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if rec.get("item_id") is not None:
                        self._calib_seen.add(int(rec["item_id"]))
        except Exception:
            pass

    def record_calibration(self, match_id: str, sample: Dict[str, Any]) -> bool:
        """沉淀一条「精确匹配到的具体藏品」真值。同一 item_id 只记一次（价值固定）。"""
        item_id = sample.get("item_id")
        if item_id is None or int(item_id) in self._calib_seen:
            return False
        payload = {"ts": time.time(), "match_id": match_id, **sample}
        try:
            with self.calibration_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._calib_seen.add(int(item_id))
            return True
        except Exception:
            return False

    def calibration_samples(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        try:
            if self.calibration_path.exists():
                for line in self.calibration_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        out.append(json.loads(line))
        except Exception:
            pass
        return out

    def calibration_report(self) -> Dict[str, Any]:
        """用真值样本对比图鉴均值，并统计「颜色→品质」映射的准确率。"""
        samples = self.calibration_samples()
        if not samples:
            return {"samples": 0, "message": "暂无单件真值样本（买「揭示所有信息」线索后自动积累）"}
        by_q: Dict[str, List[int]] = {}
        color_conf: Dict[str, Dict[str, int]] = {}
        for s in samples:
            q = s.get("actual_quality")
            if q is not None:
                by_q.setdefault(str(q), []).append(int(s.get("value") or 0))
            cq = s.get("color_quality")
            if q is not None and cq is not None:
                color_conf.setdefault(str(cq), {})
                color_conf[str(cq)][str(q)] = color_conf[str(cq)].get(str(q), 0) + 1
        stats = {}
        for q, vals in sorted(by_q.items()):
            stats[q] = {
                "count": len(vals),
                "actual_mean": int(np.mean(vals)),
                "actual_median": int(np.median(vals)),
                "actual_min": int(min(vals)),
                "actual_max": int(max(vals)),
            }
        color_acc = None
        total = sum(v for row in color_conf.values() for v in row.values())
        if total:
            correct = sum(row.get(k, 0) for k, row in color_conf.items())
            color_acc = round(correct / total, 3)
        return {
            "samples": len(samples),
            "by_quality": stats,
            "color_confusion": color_conf,
            "color_accuracy": color_acc,
        }

    # ---------- 迁移旧版单文件 ----------
    def migrate_legacy(self) -> None:
        """把旧版 match_records.jsonl / clue_events.jsonl / data/shots 拆到各局目录。"""
        with self._lock:
            migrated = 0
            if self._legacy_records.exists():
                try:
                    for line in self._legacy_records.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        try:
                            rec = MatchRecord.model_validate_json(line)
                        except Exception:
                            continue
                        folder = self._match_dir(rec.match_id)
                        (folder / "shots").mkdir(parents=True, exist_ok=True)
                        for snap in rec.rounds:
                            if not snap.shot:
                                continue
                            src = self._legacy_shots / snap.shot
                            dst = folder / "shots" / Path(snap.shot).name
                            if src.exists() and not dst.exists():
                                try:
                                    src.replace(dst)
                                except Exception:
                                    pass
                            snap.shot = f"shots/{Path(snap.shot).name}"
                        self._write_match(rec)
                        migrated += 1
                except Exception:
                    pass
                try:
                    self._legacy_records.rename(
                        self._legacy_records.with_suffix(".migrated.bak")
                    )
                except Exception:
                    pass

            if self._legacy_clues.exists():
                try:
                    by_id: Dict[str, List[str]] = {}
                    for line in self._legacy_clues.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        try:
                            ev = ClueEvent.model_validate_json(line)
                        except Exception:
                            continue
                        by_id.setdefault(ev.match_id, []).append(line)
                    for match_id, lines in by_id.items():
                        folder = self._match_dir(match_id)
                        if not folder.exists():
                            continue
                        with (folder / "clue_events.jsonl").open("a", encoding="utf-8") as f:
                            for line in lines:
                                f.write(line + "\n")
                except Exception:
                    pass
                try:
                    self._legacy_clues.rename(
                        self._legacy_clues.with_suffix(".migrated.bak")
                    )
                except Exception:
                    pass

            if migrated:
                self._maybe_archive()

    # ---------- 生命周期 ----------
    def start_match(self, venue: str, entry_fee: int) -> MatchRecord:
        with self._lock:
            self._current = MatchRecord(
                match_id=time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4],
                venue=venue,
                entry_fee=entry_fee,
                started_at=time.time(),
            )
            (self._match_dir(self._current.match_id) / "shots").mkdir(
                parents=True, exist_ok=True
            )
            self._last_fingerprint = ""
            self._write_draft(self._current)  # 开局先落一份草稿（draft.json）
            self._draft_ts = time.time()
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
                self._write_match(self._current)
                self._maybe_archive()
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
        diag: Optional[str] = None,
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
                    diag=diag,
                    candidate_clues=candidate_clues or [],
                    ref_min=ref_min,
                    ref_max=ref_max,
                    decision=decision or {},
                )
            )
            # 每 30 秒把进行中的局落一次盘，防止进程中断导致整局数据丢失
            if time.time() - self._draft_ts >= 30:
                self._draft_ts = time.time()
                self._write_draft(self._current)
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
        """记录线索生命周期（候选出现/购买/解析），追加到本局目录。"""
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
            path = self._match_dir(self._current.match_id) / "clue_events.jsonl"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(ev.model_dump_json(ensure_ascii=False) + "\n")
            except Exception:
                pass

    def read_clue_events(self, match_id: Optional[str] = None, limit: int = 500) -> List[ClueEvent]:
        with self._lock:
            out: List[ClueEvent] = []
            if match_id:
                p = self._match_dir(match_id) / "clue_events.jsonl"
                if p.exists():
                    out = self._parse_clue_lines(p.read_text(encoding="utf-8"))
                else:
                    out = self._read_clue_from_archive(match_id)
            else:
                for d in self._completed_dirs():
                    p = d / "clue_events.jsonl"
                    if p.exists():
                        out.extend(self._parse_clue_lines(p.read_text(encoding="utf-8")))
                for z in sorted(self.archive_dir.glob("batch-*.zip")):
                    for rec in self._read_archive(z):
                        out.extend(self._read_clue_from_archive(rec.match_id, archive=z))
            out.sort(key=lambda e: e.ts)
            return out[-limit:]

    @staticmethod
    def _parse_clue_lines(text: str) -> List[ClueEvent]:
        out = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                out.append(ClueEvent.model_validate_json(line))
            except Exception:
                continue
        return out

    def _read_clue_from_archive(
        self, match_id: str, archive: Optional[Path] = None
    ) -> List[ClueEvent]:
        targets = [archive] if archive else sorted(self.archive_dir.glob("batch-*.zip"))
        for z in targets:
            if z is None:
                continue
            try:
                with zipfile.ZipFile(z) as zf:
                    name = f"{match_id}/clue_events.jsonl"
                    if name in zf.namelist():
                        return self._parse_clue_lines(zf.read(name).decode("utf-8"))
            except Exception:
                continue
        return []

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
            self._write_match(rec)
            self._maybe_archive()
            self._current = None
            self._last_fingerprint = ""
            return settlement

    # ---------- 持久化 ----------
    def _invalidate_cache(self) -> None:
        self._cache_ts = 0.0
        self._cache_recs = []

    def _write_draft(self, rec: MatchRecord) -> None:
        """进行中的局写 draft.json：进程中断也能保留已识别的盘面与快照。"""
        folder = self._match_dir(rec.match_id)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / "draft.json.tmp"
            tmp.write_text(rec.model_dump_json(indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(folder / "draft.json")
        except Exception:
            pass

    def _write_match(self, rec: MatchRecord) -> None:
        folder = self._match_dir(rec.match_id)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / "match.json.tmp"
            tmp.write_text(rec.model_dump_json(indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(folder / "match.json")
            try:
                (folder / "draft.json").unlink(missing_ok=True)
            except Exception:
                pass
            self._invalidate_cache()
        except Exception:
            pass

    # ---------- 读取 ----------
    def _read_archive(self, zpath: Path) -> List[MatchRecord]:
        key = f"{zpath.name}:{int(zpath.stat().st_mtime)}"
        cached = self._archive_cache.get(key)
        if cached is not None:
            return cached
        recs: List[MatchRecord] = []
        try:
            with zipfile.ZipFile(zpath) as zf:
                for name in zf.namelist():
                    if name.endswith("/match.json"):
                        try:
                            recs.append(MatchRecord.model_validate_json(zf.read(name)))
                        except Exception:
                            continue
        except Exception:
            return []
        self._archive_cache[key] = recs
        return recs

    def read_all(self, limit: int = 100, include_archive: bool = True) -> List[MatchRecord]:
        with self._lock:
            # 5 秒内的重复查询直接走缓存（stats + records 会连续各读一次）
            if include_archive and self._cache_recs and (time.time() - self._cache_ts) < 5.0:
                return self._cache_recs[-limit:]
            by_id: Dict[str, MatchRecord] = {}
            for d in self._completed_dirs():
                try:
                    rec = MatchRecord.model_validate_json(
                        (d / "match.json").read_text(encoding="utf-8")
                    )
                except Exception:
                    continue
                by_id[rec.match_id] = rec
            if include_archive:
                for z in sorted(self.archive_dir.glob("batch-*.zip")):
                    for rec in self._read_archive(z):
                        by_id.setdefault(rec.match_id, rec)
            ordered = sorted(by_id.values(), key=lambda r: r.started_at)
            if include_archive:
                self._cache_recs = ordered
                self._cache_ts = time.time()
            return ordered[-limit:]

    def find_match(self, match_id: str) -> Optional[MatchRecord]:
        """按 id 取单局：先查目录，再查归档 zip。"""
        with self._lock:
            if self._current and self._current.match_id == match_id:
                return self._current
            for fname in ("match.json", "draft.json"):
                p = self._match_dir(match_id) / fname
                if p.exists():
                    try:
                        return MatchRecord.model_validate_json(p.read_text(encoding="utf-8"))
                    except Exception:
                        return None
            for z in sorted(self.archive_dir.glob("batch-*.zip")):
                try:
                    with zipfile.ZipFile(z) as zf:
                        name = f"{match_id}/match.json"
                        if name in zf.namelist():
                            return MatchRecord.model_validate_json(zf.read(name))
                except Exception:
                    continue
            return None

    def read_shot(self, match_id: str, filename: str) -> Optional[bytes]:
        """读取截图字节：支持本局目录与归档 zip。"""
        filename = Path(filename).name
        with self._lock:
            p = self._match_dir(match_id) / "shots" / filename
            if p.exists():
                try:
                    return p.read_bytes()
                except Exception:
                    return None
            for z in sorted(self.archive_dir.glob("batch-*.zip")):
                try:
                    with zipfile.ZipFile(z) as zf:
                        name = f"{match_id}/shots/{filename}"
                        if name in zf.namelist():
                            return zf.read(name)
                except Exception:
                    continue
            return None

    def read_diag(self, match_id: str, filename: str) -> Optional[bytes]:
        """读取阶段诊断 JSON（支持本局目录与归档 zip）。"""
        filename = Path(filename).name
        with self._lock:
            p = self._match_dir(match_id) / "diagnostics" / filename
            if p.exists():
                try:
                    return p.read_bytes()
                except Exception:
                    return None
            for z in sorted(self.archive_dir.glob("batch-*.zip")):
                try:
                    with zipfile.ZipFile(z) as zf:
                        name = f"{match_id}/diagnostics/{filename}"
                        if name in zf.namelist():
                            return zf.read(name)
                except Exception:
                    continue
            return None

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
            self._write_match(rec)
            return rec

    # ---------- 归档 ----------
    def _next_batch_index(self) -> int:
        return len(list(self.archive_dir.glob("batch-*.zip"))) + 1

    def _maybe_archive(self) -> None:
        """每满 50 局把最早的 50 局整批压缩，然后删除原目录。"""
        with self._lock:
            dirs = self._completed_dirs()
            if len(dirs) < ARCHIVE_BATCH:
                return
            dirs.sort(key=self._dir_started_at)
            batch = dirs[:ARCHIVE_BATCH]
            idx = self._next_batch_index()
            zip_path = self.archive_dir / f"batch-{idx:04d}.zip"
            try:
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    for d in batch:
                        for f in d.rglob("*"):
                            if f.is_file():
                                zf.write(f, str(f.relative_to(self.matches_dir)))
            except Exception:
                try:
                    zip_path.unlink()
                except Exception:
                    pass
                return
            for d in batch:
                _rm_tree(d)
            self._archive_cache.clear()
            self._invalidate_cache()

    # ---------- 统计 ----------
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
