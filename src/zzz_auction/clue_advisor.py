"""候选线索购买/竞拍推荐。

核心思想：一条线索的价值 = 它能消除的「总价值不确定性」× 这份确定性对出价决策的杠杆。

线索分两类，估值方式不同：
1. **揭示型**（随机显示 N 件藏品的品质/品类/轮廓/价值）：价值 ≈ N × 单件价值 × 信息消除率 × 未知占比
2. **约束型**（某品质总数量 / 某品类平均单价）：不针对某一件，而是锁住整层的件数或均值，
   必须按「剩余件数 × 层内均值 × 信息转化率」估算，不能当成只揭示 1 件。

另外三个修正：
- **覆盖折扣**：同类线索已经买过（例：已知 S 级数量），再买同品质线索几乎无用
- **决策联动**：当前已判定不该拍时，信息的边际价值下降
- **竞价上限**：竞拍环节不只给「值不值」，还给「最多出到多少」
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from .catalog import CollectibleCatalog
from .models import (
    CATEGORY_ALIASES,
    LABEL_TO_QUALITY,
    CandidateClue,
    MatchState,
    PredictionResult,
)


# 各揭示维度对「单件价值不确定性」的消除能力（0..1，经验值，可用结算反馈校准）
_KIND_INFO: Dict[str, float] = {
    "quality": 0.72,   # 品质：价值跨度 900 倍，知道品质基本锁定量级
    "outline": 0.80,   # 完整轮廓：可定位到具体藏品，价值几乎确定
    "category": 0.34,  # 品类：同品类内仍有较大跨度
    "value": 0.95,     # 直接给价值：最强
    "count": 0.55,     # 某品质总数量：约束该品质件数
    "avg_value": 0.68, # 某品类平均单件价值：直接给出该品类均价
}

_KIND_CN = {
    "quality": "品质", "outline": "轮廓", "category": "品类",
    "value": "价值", "count": "数量", "avg_value": "均价",
}

# 约束型线索把「层内确定性」转成「总价值确定性」的经验系数
_CONSTRAINT_GAIN = {"count": 0.16, "avg_value": 0.12}

# 竞拍时最多愿意出到信息价值的这个比例（信息价值不能全额变现）
_MAX_BID_RATIO = 0.65

_CAT_PAT = "|".join(sorted(CATEGORY_ALIASES, key=len, reverse=True))


def _combined_info(kinds: List[str]) -> float:
    """组合维度时信息量不是简单相加，用「剩余不确定性被逐层削减」的方式合并。"""
    remain = 1.0
    for k in kinds:
        remain *= 1.0 - _KIND_INFO.get(k, 0.2)
    return 1.0 - remain


def _to_int(text: Optional[str]) -> Optional[int]:
    if not text:
        return None
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) if digits else None


class ClueAdvisor:
    def __init__(self, catalog: CollectibleCatalog) -> None:
        self.catalog = catalog
        self._cache_key: Optional[Tuple] = None
        self._tier_stats: Dict[int, Tuple[float, float]] = {}  # quality -> (mean, std)

    def _recompute_stats(self) -> None:
        """按场馆先验计算各品质的期望单件价值（权重来自 catalog.item_weight）。"""
        key = (self.catalog.venue, tuple(self.catalog.tier_probs.items()))
        if key == self._cache_key:
            return
        self._cache_key = key
        by_q: Dict[int, List[Tuple[float, float]]] = {}
        for it in self.catalog.items:
            w = self.catalog.item_weight(it)
            by_q.setdefault(it.quality, []).append((float(it.value), w))
        stats: Dict[int, Tuple[float, float]] = {}
        for q, pairs in by_q.items():
            vals = np.array([p[0] for p in pairs], dtype=float)
            ws = np.array([p[1] for p in pairs], dtype=float)
            s = ws.sum()
            if s <= 0:
                continue
            mean = float(np.dot(vals, ws) / s)
            var = float(np.dot(ws, (vals - mean) ** 2) / s)
            stats[q] = (mean, float(np.sqrt(var)))
        self._tier_stats = stats

    def _base_item_value(self) -> float:
        """场馆先验下的一件藏品的期望价值。"""
        self._recompute_stats()
        tot_w = 0.0
        tot_v = 0.0
        for q, (mean, _) in self._tier_stats.items():
            w = self.catalog.tier_probs.get(q, 0.0)
            tot_w += w
            tot_v += w * mean
        return tot_v / tot_w if tot_w > 0 else 364913.0

    # ---------- 线索目标解析 ----------
    @staticmethod
    def _parse_target(c: CandidateClue) -> Tuple[Optional[str], Optional[int], Optional[int]]:
        """从卡片描述解析约束对象：('quality', Q, N) / ('category', CID, 均价)。"""
        desc = (c.desc or "").replace(" ", "")
        # 未购买时答案显示为「？」，也要能识别出线索类型
        m = re.search(r"所有([CBASZ])级藏品的总(?:件数|数量)为([\d,]+|[？?])", desc)
        if m:
            return "quality", LABEL_TO_QUALITY[m.group(1)], _to_int(m.group(2))
        m = re.search(rf"({_CAT_PAT})类藏品的平均单[价件价值]*为([\d,]+)?", desc)
        if m:
            return "category", CATEGORY_ALIASES[m.group(1)], _to_int(m.group(2))
        return None, None, None

    def _constraint_worth(
        self,
        c: CandidateClue,
        state: MatchState,
        pred: Optional[PredictionResult],
        base_value: float,
        avg_item_cells: float,
    ) -> float:
        """约束型线索：锁定某品质件数 / 某品类均价，价值落在「剩余未知部分」。"""
        kind, key, value = self._parse_target(c)
        if kind == "quality" and key is not None:
            q = int(key)
            total = int(value or 0)
            revealed = sum(1 for it in state.board_items if it.quality == q)
            if total > 0:
                remaining = max(0, total - revealed)
            else:
                # 候选卡阶段答案是「？」，按平均剩余件数的经验值估
                remaining = 1.5
            mean_v = self._tier_stats.get(q, (base_value, 0.0))[0]
            return remaining * mean_v * _CONSTRAINT_GAIN["count"]
        if kind == "category" and key is not None:
            cid = int(key)
            pool = [it for it in self.catalog.items if it.category_id == cid]
            if not pool:
                return 0.0
            # 品类均价要用「场馆稀有度加权」而非算术均值，否则被少数高价例外拉高
            ws = np.array([self.catalog.item_weight(it) for it in pool], dtype=float)
            vs = np.array([float(it.value) for it in pool], dtype=float)
            cat_mean = float(np.dot(vs, ws) / ws.sum()) if ws.sum() > 0 else base_value
            share = len(pool) / max(1, len(self.catalog.items))
            unknown_items = (
                pred.unknown_cells / max(1.0, avg_item_cells) if pred else 12.0
            )
            return unknown_items * share * cat_mean * _CONSTRAINT_GAIN["avg_value"]
        return 0.0

    def _coverage_factor(self, c: CandidateClue, state: MatchState) -> float:
        """同类线索已买过时几乎无增量价值。"""
        kind, key, _ = self._parse_target(c)
        if kind == "quality" and key is not None:
            row = state.clues.by_quality.get(int(key))
            if row is not None and row.count is not None:
                return 0.05
        elif kind == "category" and key is not None:
            row = state.clues.by_category.get(int(key))
            if row is not None and row.avg_value is not None:
                return 0.05
        return 1.0

    def advise(
        self,
        state: MatchState,
        pred: Optional[PredictionResult],
        candidates: List[CandidateClue],
    ) -> List[CandidateClue]:
        """就每张候选卡给出价值估计、推荐分、竞价上限与理由。原地修改并返回。"""
        if not candidates:
            return []

        self._recompute_stats()
        base_value = self._base_item_value()

        # 用预测结果估计「还有多少未知价值」；没有预测时用保守默认
        unknown_cells = float(pred.unknown_cells) if pred else 60.0
        total_cells = float(pred.estimated_total_cells) if pred else 120.0
        unknown_ratio = min(1.0, max(0.05, unknown_cells / max(total_cells, 1.0)))
        if pred and pred.unknown_cells > 0:
            unknown_per_cell = pred.unknown_expected / pred.unknown_cells
        else:
            avg_cells = np.mean([it.occupied_cells for it in self.catalog.items])
            unknown_per_cell = base_value / max(1.0, avg_cells)
        avg_item_cells = float(np.mean([it.occupied_cells for it in self.catalog.items]))
        unknown_item_value = unknown_per_cell * avg_item_cells

        # 当前出价决策的「价值杠杆」：估值误差每降低 1 万，
        # 大约能避免 0.6 万的错误出价/机会损失（赢家诅咒下偏高估更危险）
        leverage = 0.6
        # 已经判定不该下注时，信息买来也换不成钱
        decision_factor = 1.0 if (pred is None or getattr(pred, "should_bid", True)) else 0.45

        for c in candidates:
            is_constraint = "count" in c.kinds or "avg_value" in c.kinds
            if is_constraint:
                # 约束型线索不适用「揭示 N 件」模型
                worth = self._constraint_worth(c, state, pred, base_value, avg_item_cells)
            elif c.reveal_count > 0:
                info = _combined_info(c.kinds)
                worth = c.reveal_count * unknown_item_value * info * unknown_ratio
            else:
                worth = 0.0

            worth *= self._coverage_factor(c, state) * decision_factor * leverage
            c.worth = float(max(0.0, worth))
            price = c.price or 0
            c.max_bid = int(round(c.worth * _MAX_BID_RATIO))

            if c.worth <= 0:
                c.score = 0.0
                c.verdict = "信息不明"
                c.reason = "未能识别线索类型或揭示件数"
                continue

            if price > 0:
                ratio = c.worth / price
                score = 26.0 * np.log10(max(1.0, ratio)) + 26.0 * np.log10(
                    max(1.0, c.worth / 10000.0)
                )
            else:
                ratio = None
                # 价格没识别到：只按绝对信息价值打分，且不给「强烈推荐」
                score = 18.0 * np.log10(max(1.0, c.worth / 10000.0))
            c.score = float(max(0.0, min(100.0, score)))

            if price <= 0:
                c.verdict = "价格未知"
            elif c.score >= 40:
                c.verdict = "强烈推荐"
            elif c.score >= 25:
                c.verdict = "推荐"
            elif c.score >= 12:
                c.verdict = "一般"
            else:
                c.verdict = "不值"

            kinds_cn = "+".join(_KIND_CN.get(k, k) for k in c.kinds)
            cost_txt = f"花费{price/10000:.1f}万，性价比{ratio:.1f}倍；" if ratio else "价格未识别；"
            if is_constraint:
                c.reason = (
                    f"{kinds_cn}线索锁定整层，约缩小估值误差{c.worth/10000:.1f}万；"
                    f"{cost_txt}最多出{c.max_bid/10000:.1f}万"
                )
            else:
                c.reason = (
                    f"揭示{c.reveal_count}件{kinds_cn}，约缩小估值误差{c.worth/10000:.1f}万；"
                    f"{cost_txt}最多出{c.max_bid/10000:.1f}万"
                )

        return candidates

    @staticmethod
    def best(candidates: List[CandidateClue]) -> Optional[CandidateClue]:
        if not candidates:
            return None
        return max(candidates, key=lambda c: c.score)
