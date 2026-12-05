"""候选线索购买推荐。

核心思想：一条线索的价值 = 它能消除的「总价值不确定性」 × 这份确定性对出价决策的杠杆。

线索揭示的信息维度不同，价值差很多：
- 品质 (quality)：Z 级均值为 C 级的 ~900 倍，品质是价值的最大决定因素 → 信息量最大
- 完整轮廓 (outline)：能确定具体物品 → 价值几乎完全确定 → 信息量很大
- 品类 (category)：同品类内价值跨度仍大 → 信息量中等
- 价值 (value)：直接给出总价值 → 对总量约束最强

实现用「信息增益」的近似：以藏品库和场馆先验构造价值分布，
计算揭示某维度后单件价值方差的下降比例，再乘以揭示件数和未知格子的占比，
得到「这条线索能把总价值的不确定性缩小多少万元」。
再结合线索价格给出性价比与推荐分。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .catalog import CollectibleCatalog
from .models import CandidateClue, MatchState, PredictionResult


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

# 组合维度时信息量不是简单相加，用「剩余不确定性被逐层削减」的方式合并
def _combined_info(kinds: List[str]) -> float:
    remain = 1.0
    for k in kinds:
        remain *= 1.0 - _KIND_INFO.get(k, 0.2)
    return 1.0 - remain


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
        # 归一化（场馆概率可能被手动改过）
        return tot_v / tot_w if tot_w > 0 else 364913.0

    def advise(
        self,
        state: MatchState,
        pred: Optional[PredictionResult],
        candidates: List[CandidateClue],
    ) -> List[CandidateClue]:
        """就每张候选卡给出价值估计、推荐分与理由。原地修改并返回。"""
        if not candidates:
            return []

        self._recompute_stats()
        base_value = self._base_item_value()

        # 用预测结果估计「还有多少未知价值」；没有预测时用保守默认
        unknown_cells = float(pred.unknown_cells) if pred else 60.0
        total_cells = float(pred.estimated_total_cells) if pred else 120.0
        unknown_ratio = min(1.0, max(0.05, unknown_cells / max(total_cells, 1.0)))
        # 未知部分单格价值：预测给的是总量，按格数摊；兜底用藏品库均值
        if pred and pred.unknown_cells > 0:
            unknown_per_cell = pred.unknown_expected / pred.unknown_cells
        else:
            avg_cells = np.mean([it.occupied_cells for it in self.catalog.items])
            unknown_per_cell = base_value / max(1.0, avg_cells)
        # 未知部分单件价值（按藏品库平均占格数）
        avg_item_cells = float(np.mean([it.occupied_cells for it in self.catalog.items]))
        unknown_item_value = unknown_per_cell * avg_item_cells

        # 当前出价决策的「价值杠杆」：估值误差每降低 1 万，
        # 大约能避免 0.6 万的错误出价/机会损失（赢家诅咒下偏高估更危险）
        leverage = 0.6

        for c in candidates:
            if c.reveal_count <= 0:
                c.worth = 0.0
                c.score = 0.0
                c.verdict = "信息不明"
                c.reason = "未能识别揭示件数"
                continue

            info = _combined_info(c.kinds)
            # 揭示 N 件 × 单件价值 × 信息消除率 × 未知比例 = 缩小的估值不确定性
            uncertainty_reduction = (
                c.reveal_count * unknown_item_value * info * unknown_ratio
            )
            # 信息价值：只有一部分能转化为实际收益
            worth = uncertainty_reduction * leverage
            c.worth = float(worth)

            price = c.price or 0
            if price > 0:
                ratio = worth / price
            else:
                ratio = 99.0

            # 推荐分：性价比为主（对数压缩），绝对价值为辅（避免推荐便宜但没用的线索）。
            # 赚钱场景下预算有限，同样花钱应优先买信息量最大的那条，故性价比权重更高。
            score = 26.0 * np.log10(max(1.0, ratio)) + 26.0 * np.log10(max(1.0, worth / 10000.0))
            c.score = float(max(0.0, min(100.0, score)))

            if c.score >= 40:
                c.verdict = "强烈推荐"
            elif c.score >= 25:
                c.verdict = "推荐"
            elif c.score >= 12:
                c.verdict = "一般"
            else:
                c.verdict = "不值"

            kinds_cn = "+".join(_KIND_CN.get(k, k) for k in c.kinds)
            if "count" in c.kinds or "avg_value" in c.kinds:
                # 数量/均价是整条约束型线索，不适用「揭示N件」的说法
                c.reason = (
                    f"{kinds_cn}线索，约缩小估值误差{c.worth/10000:.0f}万；"
                    f"花费{price/10000:.1f}万，性价比{ratio:.1f}倍"
                )
            else:
                c.reason = (
                    f"揭示{c.reveal_count}件{kinds_cn}，约缩小估值误差{c.worth/10000:.0f}万；"
                    f"花费{price/10000:.1f}万，性价比{ratio:.1f}倍"
                )

        return candidates

    @staticmethod
    def best(candidates: List[CandidateClue]) -> Optional[CandidateClue]:
        if not candidates:
            return None
        return max(candidates, key=lambda c: c.score)
