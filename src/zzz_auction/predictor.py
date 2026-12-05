from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from .catalog import CollectibleCatalog
from .models import (
    AggregateClues,
    BoardItem,
    Collectible,
    HistogramBin,
    ItemEstimate,
    MatchState,
    PredictionResult,
    QUALITY_LABELS,
    CATEGORY_NAMES,
)

BOARD_ROWS = 10
BOARD_COLS = 12
BOARD_CELLS = BOARD_ROWS * BOARD_COLS


def _feasible_shapes_for_dashed(
    r: int,
    c: int,
    solid_mask: np.ndarray,
    all_shapes: List[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Return all (h, w) shapes that can cover (r, c) without overlapping solid_mask."""
    feasible: List[Tuple[int, int]] = []
    for h, w in all_shapes:
        ok = False
        r_start = max(0, r - h + 1)
        r_end = min(r, BOARD_ROWS - h)
        c_start = max(0, c - w + 1)
        c_end = min(c, BOARD_COLS - w)
        for rr in range(r_start, r_end + 1):
            for cc in range(c_start, c_end + 1):
                if not solid_mask[rr : rr + h, cc : cc + w].any():
                    ok = True
                    break
            if ok:
                break
        if ok:
            feasible.append((h, w))
    return feasible or [(1, 1)]


class AuctionPredictor:
    def __init__(self, catalog: CollectibleCatalog, seed: Optional[int] = None) -> None:
        self.catalog = catalog
        self.rng = np.random.default_rng(seed)

    def _build_pool_arrays(
        self,
        items: List[Collectible],
        uniform: bool = False,
        avg_hint: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """uniform=True：品质已由盘面确定时按层内均匀分布，
        不再套用「层内高价更稀有」的衰减权重（否则 S 级 40 万会被压到 15 万）。

        avg_hint：线索给出的「该品质/该占格/该品类的平均单件价值」。
        候选池按比例缩放到这个均值——这是让线索真正「收缩范围」的关键：
        实测 82ad 的 S 级候选池均值 63 万、线索说 28.4 万，仅靠软权重根本压不住。
        """
        values = np.array([it.value for it in items], dtype=np.float64)
        if avg_hint is not None and len(values) > 0:
            _mean = float(values.mean())
            if _mean > 0 and avg_hint > 0:
                values = values * (float(avg_hint) / _mean)
        cells = np.array([it.occupied_cells for it in items], dtype=np.int32)
        quals = np.array([it.quality for it in items], dtype=np.int32)
        cats = np.array([it.category_id for it in items], dtype=np.int32)
        if uniform:
            probs = np.ones(len(items), dtype=np.float64) / max(1, len(items))
            return values, cells, quals, cats, probs
        weights = np.array([self.catalog.item_weight(it) for it in items], dtype=np.float64)
        w_sum = weights.sum()
        probs = weights / w_sum if w_sum > 0 else np.ones(len(items)) / max(1, len(items))
        return values, cells, quals, cats, probs

    def _estimate_box_cell_bounds(
        self, board_items: List[BoardItem], clues: AggregateClues
    ) -> Tuple[int, int]:
        """Estimate [min_total_cells, max_total_cells].

        原先硬编码「至少 96 格」是基于「盲盒紧凑填满」的假设，但实测有多局盘面
        只占 40~70 格（大片深色空格），继续按下限 96 估会凭空多出几十格未知物品，
        导致期望被系统性抬高（实测 +73%/+30%）。
        现在改为以「实际识别占格」为基准，只留少量未揭示余量。
        """
        min_cells = 0
        max_cells = BOARD_CELLS

        if board_items:
            revealed = 0
            for it in board_items:
                if getattr(it, "unrevealed", False):
                    revealed += it.cells  # 未揭示块也占格
                elif it.has_outline:
                    revealed += it.cells
                else:
                    revealed += 1
            revealed = min(BOARD_CELLS, revealed)
            min_cells = revealed
            max_cells = min(BOARD_CELLS, max(revealed + 4, int(round(revealed * 1.1))))

        # From sum of known quality/category total_cells clues
        q_cell_sum = sum(
            s.total_cells for s in clues.by_quality.values() if s.total_cells is not None
        )
        c_cell_sum = sum(
            s.total_cells for s in clues.by_category.values() if s.total_cells is not None
        )
        min_cells = max(min_cells, min(BOARD_CELLS, q_cell_sum), min(BOARD_CELLS, c_cell_sum))
        if min_cells <= 0:
            # 完全没识别到物品（画面异常）时退回旧假设
            return 96, BOARD_CELLS
        max_cells = max(max_cells, min_cells)
        return min_cells, max_cells

    def _pick(self, p: np.ndarray, n: int) -> int:
        """从概率向量 p 采样一个索引；预计算 CDF + searchsorted，比 rng.choice(p=) 快很多。"""
        total = float(p.sum())
        if total <= 0 or not np.isfinite(total):
            return int(self.rng.integers(0, n))
        cdf = np.cumsum(p / total)
        cdf[-1] = 1.0
        return int(np.searchsorted(cdf, self.rng.random()))

    def _sample_to_fill_cells(
        self,
        target_cells: int,
        target_count: Optional[int],
        pool_arrays: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> Tuple[float, int, int, Dict[int, List[float]], List[Tuple[float, int, int, int]]]:
        """从预计算 (vals, cells, quals, cats, probs) 采样填充 ~target_cells。

        返回 (总价值, 已用格数, 件数, 按占格分组的价值, 逐件样本[(价值,品质,品类,格数)])。
        逐件样本用于正确记账 q_val/c_val，修复此前品类/自由填充漏记的 bug。
        """
        vals, cells, quals, cats, probs = pool_arrays
        n = len(vals)
        if target_cells <= 0 or n == 0:
            return 0.0, 0, 0, {}, []

        total_val = 0.0
        used_cells = 0
        count = 0
        by_size: Dict[int, List[float]] = {}
        samples: List[Tuple[float, int, int, int]] = []

        def add(idx: int) -> None:
            nonlocal total_val, used_cells, count
            v = float(vals[idx])
            sz = int(cells[idx])
            total_val += v
            used_cells += sz
            count += 1
            by_size.setdefault(sz, []).append(v)
            samples.append((v, int(quals[idx]), int(cats[idx]), sz))

        if target_count is not None and target_count > 0:
            rem_c = target_cells
            for k in range(target_count):
                rem_k = target_count - k
                avg_needed = rem_c / rem_k
                if rem_k == 1:
                    mask = cells == rem_c
                    if mask.any():
                        p = probs * mask
                        if p.sum() <= 0:
                            p = mask.astype(np.float64)
                        p /= p.sum()
                    else:
                        dist = np.abs(cells - rem_c) + 0.5
                        p = probs / (dist ** 2)
                        if p.sum() <= 0:
                            p = 1.0 / (dist ** 2)
                        p /= p.sum()
                else:
                    feasible = cells <= max(1, rem_c - (rem_k - 1))
                    if feasible.any():
                        dist = np.abs(cells - avg_needed) + 1.0
                        p = (probs * feasible) / dist
                        if p.sum() <= 0:
                            p = feasible.astype(np.float64) / dist
                        p /= p.sum()
                    else:
                        p = probs if probs.sum() > 0 else np.full(n, 1.0 / n)
                idx = self._pick(p, n)
                add(idx)
                rem_c = max(0, rem_c - int(cells[idx]))
            return total_val, used_cells, count, by_size, samples

        rem = target_cells
        guard = 0
        while rem > 0 and guard < 80:
            guard += 1
            fit = cells <= rem
            if not fit.any():
                break
            p = probs * fit
            p_sum = p.sum()
            if p_sum <= 0:
                break
            p /= p_sum
            idx = self._pick(p, n)
            add(idx)
            rem -= int(cells[idx])

        return total_val, used_cells, count, by_size, samples

    def predict(self, state: MatchState, n_sim: int = 2000) -> PredictionResult:
        notes: List[str] = []
        clues = state.clues
        board_items = state.board_items

        # 1. Build solid occupancy mask
        solid_mask = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=bool)
        for bi in board_items:
            if bi.has_outline:
                solid_mask[bi.r0 : bi.r1 + 1, bi.c0 : bi.c1 + 1] = True

        all_shapes = self.catalog.all_shapes

        # 2. Resolve candidates for each revealed board item
        item_candidates: List[List[Collectible]] = []
        item_probs: List[np.ndarray] = []
        item_estimates: List[ItemEstimate] = []

        known_min_sum = 0
        known_max_sum = 0
        known_mean_sum = 0.0

        # Determine excluded qualities (highest_quality cap, zero-count/zero-cell/zero-value clues,
        # OR already-exhausted qualities where revealed items already meet the total count/cells!)
        excluded_quals_for_grey_and_unk = set(clues.exhausted_qualities)
        excluded_cats_for_unk = set(clues.exhausted_categories)
        if clues.highest_quality is not None:
            for q in range(clues.highest_quality + 1, 6):
                excluded_quals_for_grey_and_unk.add(q)

        # 未揭示块（提前竞拍导致盲盒未公开的部分）不参与估值：
        # 它们的品质未知，套场馆先验会把期望抬高近一倍（实测 +94%）。
        known_items = [bi for bi in board_items if not getattr(bi, "unrevealed", False)]
        has_unrevealed = len(known_items) < len(board_items)
        known_cells = sum((bi.cells if bi.has_outline else 1) for bi in known_items)

        revealed_q_cnt: Dict[int, int] = {q: 0 for q in range(1, 6)}
        revealed_q_cells: Dict[int, int] = {q: 0 for q in range(1, 6)}
        for bi in known_items:
            if bi.quality is not None:
                revealed_q_cnt[bi.quality] += 1
                revealed_q_cells[bi.quality] += bi.cells if bi.has_outline else 1

        for q, st in clues.by_quality.items():
            if st.count == 0 or st.total_cells == 0 or st.total_value == 0:
                excluded_quals_for_grey_and_unk.add(q)
            elif st.count is not None and revealed_q_cnt[q] >= st.count:
                excluded_quals_for_grey_and_unk.add(q)
            elif st.total_cells is not None and revealed_q_cells[q] >= st.total_cells:
                excluded_quals_for_grey_and_unk.add(q)

        if excluded_quals_for_grey_and_unk:
            ex_labels = "/".join(QUALITY_LABELS[q] for q in sorted(excluded_quals_for_grey_and_unk))
            notes.append(f"已对灰色未知品质物品及未显露区域剪枝排除: {ex_labels}级")

        for bi in known_items:
            if bi.exact_item_id is not None and bi.exact_item_id in self.catalog.by_id:
                cands = [self.catalog.by_id[bi.exact_item_id]]
            elif bi.has_outline:
                cands = self.catalog.filter_candidates(
                    quality=bi.quality,
                    category_id=bi.category_id,
                    shape=(bi.rows, bi.cols),
                )
                # Fallback if OCR/icon misread caused empty intersection
                if not cands:
                    cands = self.catalog.filter_candidates(
                        quality=bi.quality, shape=(bi.rows, bi.cols)
                    )
                if not cands:
                    cands = self.catalog.filter_candidates(shape=(bi.rows, bi.cols))
            else:
                feasible = _feasible_shapes_for_dashed(bi.r0, bi.c0, solid_mask, all_shapes)
                cands = self.catalog.filter_candidates(
                    quality=bi.quality,
                    category_id=bi.category_id,
                    allowed_shapes=feasible,
                )
                if not cands:
                    cands = self.catalog.filter_candidates(
                        quality=bi.quality, category_id=bi.category_id
                    )
                if not cands:
                    cands = self.catalog.filter_candidates(quality=bi.quality)

            if not cands:
                cands = list(self.catalog.items)

            # Prune excluded qualities on grey (unknown-quality) items
            if bi.quality is None and excluded_quals_for_grey_and_unk:
                filtered = [c for c in cands if c.quality not in excluded_quals_for_grey_and_unk]
                if filtered:
                    cands = filtered
            elif clues.highest_quality is not None:
                filtered = [c for c in cands if c.quality <= clues.highest_quality]
                if filtered:
                    cands = filtered

            # 线索给出的均价：品质 > 占格 > 品类（越具体越优先）
            avg_hint: Optional[float] = None
            if bi.quality is not None:
                _qc = clues.by_quality.get(bi.quality)
                if _qc is not None and _qc.avg_value:
                    avg_hint = float(_qc.avg_value)
            if avg_hint is None:
                _sc = clues.by_cell_size.get(bi.cells)
                if _sc is not None and _sc.avg_value:
                    avg_hint = float(_sc.avg_value)
            if avg_hint is None and bi.category_id is not None:
                _cc = clues.by_category.get(bi.category_id)
                if _cc is not None and _cc.avg_value:
                    avg_hint = float(_cc.avg_value)

            # 品质已识别的物品按层内均匀分布估值；品质未知时才用场馆稀有度先验
            vals, _, _, _, probs = self._build_pool_arrays(
                cands, uniform=bi.quality is not None, avg_hint=avg_hint
            )
            item_candidates.append(cands)
            item_probs.append(probs)

            c_min = int(vals.min())
            c_max = int(vals.max())
            c_mean = float(np.dot(vals, probs))
            known_min_sum += c_min
            known_max_sum += c_max
            known_mean_sum += c_mean

            item_estimates.append(
                ItemEstimate(
                    r0=bi.r0,
                    c0=bi.c0,
                    r1=bi.r1,
                    c1=bi.c1,
                    has_outline=bi.has_outline,
                    quality=bi.quality,
                    category_id=bi.category_id,
                    candidate_count=len(cands),
                    min_value=c_min,
                    max_value=c_max,
                    mean_value=round(c_mean, 1),
                    sample_names=[c.name for c in sorted(cands, key=lambda x: -x.value)[:3]],
                )
            )

        # Cross-check with in-game reference min
        if clues.ref_min is not None:
            diff = clues.ref_min - known_min_sum
            if abs(diff) > 10000:
                if diff > 0:
                    notes.append(
                        f"游戏参考下限({clues.ref_min:,})高于当前解析下限({known_min_sum:,})，可能存在完整物品或高价单格未完全精确识别，已自动计入下限校准。"
                    )
                else:
                    notes.append(
                        f"解析下限({known_min_sum:,})略高于参考下限({clues.ref_min:,})，请检查盘面识别缩略图。"
                    )

        if has_unrevealed:
            n_unrev = sum(1 for bi in board_items if getattr(bi, "unrevealed", False))
            notes.append(
                f"盘面有 {n_unrev} 个未揭示块（提前竞拍导致盲盒未完全公开），"
                f"这部分未计入估值，实际价值可能高于当前期望。"
            )

        # 3. Prepare pools for constrained unknown simulation
        min_box_cells, max_box_cells = self._estimate_box_cell_bounds(board_items, clues)
        max_q_allowed = clues.highest_quality or 5

        constrained_quals = {
            q
            for q, st in clues.by_quality.items()
            if st.total_cells is not None or st.count is not None
        }
        constrained_cats = {
            cid
            for cid, st in clues.by_category.items()
            if st.total_cells is not None or st.count is not None
        }

        # Pre-filter quality pools and category pools (strictly excluding pruned qualities!)
        q_pools: Dict[int, List[Collectible]] = {
            q: [
                it
                for it in self.catalog.items
                if it.quality == q and it.quality not in excluded_quals_for_grey_and_unk
            ]
            for q in range(1, 6)
        }
        c_pools: Dict[int, List[Collectible]] = {
            cid: [
                it
                for it in self.catalog.items
                if it.category_id == cid
                and it.quality not in excluded_quals_for_grey_and_unk
                and it.quality not in constrained_quals
            ]
            for cid in range(1, 7)
        }
        # Fallback if excluding constrained_quals empties a category pool
        for cid in range(1, 7):
            if not c_pools[cid]:
                c_pools[cid] = [
                    it
                    for it in self.catalog.items
                    if it.category_id == cid and it.quality not in excluded_quals_for_grey_and_unk
                ]

        free_pool = [
            it
            for it in self.catalog.items
            if it.quality not in excluded_quals_for_grey_and_unk
            and it.quality not in constrained_quals
            and it.category_id not in constrained_cats
            and it.category_id not in excluded_cats_for_unk
        ]
        if not free_pool:
            free_pool = [
                it for it in self.catalog.items if it.quality not in excluded_quals_for_grey_and_unk
            ]

        # Precompute pool arrays ONCE outside the Monte Carlo loop
        def _pack(
            items: List[Collectible], hint: Optional[float] = None
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            return self._build_pool_arrays(items, avg_hint=hint)

        # 约束品质的候选池同样按线索均价缩放，否则补进来的「缺失件」还是按图鉴虚高估
        q_pool_arrs = {
            q: _pack(
                lst,
                (clues.by_quality[q].avg_value if clues.by_quality.get(q) and clues.by_quality[q].avg_value else None),
            )
            for q, lst in q_pools.items()
        }
        c_pool_arrs = {
            cid: _pack(
                lst,
                (clues.by_category[cid].avg_value if clues.by_category.get(cid) and clues.by_category[cid].avg_value else None),
            )
            for cid, lst in c_pools.items()
        }
        free_pool_arr = _pack(free_pool)

        # 4. Run Monte Carlo simulations
        sim_totals = np.zeros(n_sim, dtype=np.float64)
        sim_knowns = np.zeros(n_sim, dtype=np.float64)
        sim_unknowns = np.zeros(n_sim, dtype=np.float64)
        sim_weights = np.ones(n_sim, dtype=np.float64)
        sim_box_cells = np.zeros(n_sim, dtype=np.float64)
        sim_unk_cells = np.zeros(n_sim, dtype=np.float64)

        for s in range(n_sim):
            # Sample target total occupied cells in [min_box_cells, max_box_cells]
            if min_box_cells < max_box_cells:
                # 峰值贴近实际识别占格，而不是固定 110
                mode_c = min(max_box_cells, max(min_box_cells, min_box_cells + 4))
                target_box = int(round(self.rng.triangular(min_box_cells, mode_c, max_box_cells)))
            else:
                target_box = max_box_cells
            sim_box_cells[s] = target_box

            # Sample revealed items
            k_val = 0.0
            k_cells = 0
            q_val: Dict[int, float] = {q: 0.0 for q in range(1, 6)}
            q_cnt: Dict[int, int] = {q: 0 for q in range(1, 6)}
            q_cel: Dict[int, int] = {q: 0 for q in range(1, 6)}
            c_val: Dict[int, float] = {cid: 0.0 for cid in range(1, 7)}
            c_cnt: Dict[int, int] = {cid: 0 for cid in range(1, 7)}
            c_cel: Dict[int, int] = {cid: 0 for cid in range(1, 7)}
            size_vals: Dict[int, List[float]] = {}

            for cands, probs in zip(item_candidates, item_probs):
                idx = int(self.rng.choice(len(cands), p=probs))
                it = cands[idx]
                k_val += it.value
                k_cells += it.occupied_cells
                q_val[it.quality] += it.value
                q_cnt[it.quality] += 1
                q_cel[it.quality] += it.occupied_cells
                c_val[it.category_id] += it.value
                c_cnt[it.category_id] += 1
                c_cel[it.category_id] += it.occupied_cells
                size_vals.setdefault(it.occupied_cells, []).append(float(it.value))

            # If in-game ref_min > k_val (e.g. a full-info high-value item wasn't exact-matched), floor k_val
            if clues.ref_min is not None and k_val < clues.ref_min:
                k_val = float(clues.ref_min)

            rem_cells = max(0, target_box - k_cells)
            sim_unk_cells[s] = rem_cells
            u_val = 0.0

            # 记账辅助：逐件样本按品质/品类/占格正确归属，修复此前漏记
            def attribute(samples: List[Tuple[float, int, int, int]]) -> None:
                for v, q, cid, sz in samples:
                    q_val[q] += v
                    q_cnt[q] += 1
                    q_cel[q] += sz
                    c_val[cid] += v
                    c_cnt[cid] += 1
                    c_cel[cid] += sz
                    size_vals.setdefault(sz, []).append(v)

            # Fill constrained qualities first
            for q in constrained_quals:
                if not q_pools[q]:
                    continue
                st = clues.by_quality[q]
                need_cells = max(0, (st.total_cells - q_cel[q])) if st.total_cells is not None else None
                need_cnt = max(0, (st.count - q_cnt[q])) if st.count is not None else None

                if need_cells is None and need_cnt is not None and need_cnt > 0:
                    avg_c = float(np.mean([it.occupied_cells for it in q_pools[q]]))
                    need_cells = min(rem_cells, max(need_cnt, int(round(need_cnt * avg_c))))
                if need_cells is not None and need_cells > 0:
                    fill_c = min(rem_cells, need_cells)
                    v_add, c_add, cnt_add, _, samples = self._sample_to_fill_cells(
                        fill_c, need_cnt, q_pool_arrs[q]
                    )
                    u_val += v_add
                    rem_cells = max(0, rem_cells - c_add)
                    attribute(samples)  # 品类和品质都记账（此前只记了品质）

            # Fill constrained categories next
            for cid in constrained_cats:
                if not c_pools[cid]:
                    continue
                st = clues.by_category[cid]
                need_cells = max(0, (st.total_cells - c_cel[cid])) if st.total_cells is not None else None
                need_cnt = max(0, (st.count - c_cnt[cid])) if st.count is not None else None
                if need_cells is None and need_cnt is not None and need_cnt > 0:
                    avg_c = float(np.mean([it.occupied_cells for it in c_pools[cid]]))
                    need_cells = min(rem_cells, max(need_cnt, int(round(need_cnt * avg_c))))
                if need_cells is not None and need_cells > 0:
                    fill_c = min(rem_cells, need_cells)
                    v_add, c_add, cnt_add, _, samples = self._sample_to_fill_cells(
                        fill_c, need_cnt, c_pool_arrs[cid]
                    )
                    u_val += v_add
                    rem_cells = max(0, rem_cells - c_add)
                    attribute(samples)  # 品质和品类都记账（此前只记了品类）

            # Fill remaining unconstrained cells
            rem_total_cnt: Optional[int] = None
            if clues.total_items is not None:
                used_cnt = sum(q_cnt.values())
                if clues.total_items > used_cnt:
                    rem_total_cnt = clues.total_items - used_cnt

            if rem_cells > 0 and not has_unrevealed:
                v_add, c_add, cnt_add, _, samples = self._sample_to_fill_cells(
                    rem_cells, rem_total_cnt, free_pool_arr
                )
                u_val += v_add
                attribute(samples)  # 自由填充也记账（此前完全漏记）
            # 存在未揭示块时不做价值填充：实测「按已展示密度推算」会把高估二次放大
            # （+94% → +431%），「按场馆先验填充」也偏高。宁可保守，并在 notes 里提示。

            total_v = k_val + u_val

            # total_value 精确校正：
            # 每条「某组藏品总价值=X」线索，都给出对「整盒总价值」的一个校正量
            #   delta = X − 模拟中该组的价值
            # 多条线索（品质/品类/占格）会互相重叠，逐条累加会重复扣减同一件物品。
            # 因此取各 delta 的平均值作为整盒校正，既用上全部线索，又不会重复计数。
            corrections: List[float] = []
            for q, st in clues.by_quality.items():
                if st.total_value is not None:
                    corrections.append(float(st.total_value) - q_val[q])
            for cid, st in clues.by_category.items():
                if st.total_value is not None:
                    corrections.append(float(st.total_value) - c_val[cid])
            # 占格数线索的总价值也参与（此前完全没进求解器）
            for sz, st in clues.by_cell_size.items():
                if st.total_value is not None and sz in size_vals and size_vals[sz]:
                    sim_total = float(np.sum(size_vals[sz]))
                    corrections.append(float(st.total_value) - sim_total)
            if corrections:
                total_v += float(np.mean(corrections))

            # Importance weighting for average-value clues
            log_w = 0.0
            for q, st in clues.by_quality.items():
                if st.avg_value is not None and q_cnt[q] > 0:
                    sim_avg = q_val[q] / q_cnt[q]
                    sigma = max(5000.0, 0.25 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
            for cid, st in clues.by_category.items():
                if st.avg_value is not None and c_cnt[cid] > 0:
                    sim_avg = c_val[cid] / c_cnt[cid]
                    sigma = max(5000.0, 0.25 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
            for sz, st in clues.by_cell_size.items():
                if sz not in size_vals or not size_vals[sz]:
                    continue
                if st.avg_value is not None:
                    sim_avg = float(np.mean(size_vals[sz]))
                    sigma = max(3000.0, 0.30 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
                # 件数线索：模拟中该占格数的件数应等于线索值
                if st.count is not None:
                    sim_count = len(size_vals[sz])
                    sigma = max(1.0, 0.35 * st.count)
                    log_w -= 0.5 * ((sim_count - st.count) / sigma) ** 2
                # 总占格数线索：件数 × 单件格数
                if st.total_cells is not None:
                    sim_cells = len(size_vals[sz]) * sz
                    sigma = max(2.0, 0.35 * st.total_cells)
                    log_w -= 0.5 * ((sim_cells - st.total_cells) / sigma) ** 2

            # ref_max 软约束：价值高于官方估值上界的样本降权（不硬截断，避免丢信息）
            if clues.ref_max is not None and clues.ref_max > 0:
                if total_v > clues.ref_max:
                    sigma = max(50000.0, 0.15 * clues.ref_max)
                    log_w -= 0.5 * ((total_v - clues.ref_max) / sigma) ** 2

            # 游戏给的参考区间是官方口径：低于下限不可能、高于上限也不合理
            lo = float(clues.ref_min or 0)
            hi = float(clues.ref_max or 0)
            total_v = max(lo, total_v)
            if hi > 0:
                total_v = min(hi, total_v)
            sim_totals[s] = total_v
            sim_knowns[s] = k_val
            sim_unknowns[s] = max(0.0, sim_totals[s] - k_val)
            sim_weights[s] = math.exp(max(-30.0, log_w))

        # Normalize importance weights
        w_sum = sim_weights.sum()
        if w_sum <= 0:
            sim_weights = np.ones(n_sim) / n_sim
        else:
            sim_weights /= w_sum
        ess = float(1.0 / np.sum(sim_weights ** 2))
        if ess < n_sim * 0.1:
            notes.append(
                f"有效样本量仅 {ess:.0f}/{n_sim}，线索之间可能冲突或过严，预测已退化为少数样本主导，请核对线索。"
            )

        # Weighted quantiles
        order = np.argsort(sim_totals)
        sorted_v = sim_totals[order]
        sorted_w = sim_weights[order]
        cdf = np.cumsum(sorted_w)

        def wq(q_prob: float) -> float:
            idx = int(np.searchsorted(cdf, q_prob))
            idx = min(max(0, idx), n_sim - 1)
            return float(sorted_v[idx])

        expected_total = float(np.dot(sim_totals, sim_weights))
        known_expected = float(np.dot(sim_knowns, sim_weights))
        unknown_expected = float(np.dot(sim_unknowns, sim_weights))
        p10, p25, p50, p75, p90 = wq(0.10), wq(0.25), wq(0.50), wq(0.75), wq(0.90)

        # ---- 净收益决策（成本 → 出价线）----
        # 净收益 = 盲盒价值 V − 成交价 P − 总成本 C
        #   C = 入场费 + 线索费（抢拍忽略，按用户要求）
        # 保本价   = E[V] − C   （按期望价值，成交价低于此才赚钱）
        # 保守价   = P10 − C    （赢家诅咒修正：你赢往往因为高估，用下分位兜底）
        entry_fee = max(0, int(getattr(self.catalog, "entry_fee", 0)))
        clue_cost = max(0, int(getattr(state, "clue_cost_spent", 0)))
        total_cost = entry_fee + clue_cost
        breakeven = max(0, int(round(expected_total - total_cost)))
        safe_bid = max(0, int(round(p10 - total_cost)))

        # 当前价成交的期望净收益与盈利概率
        current_bid = max(0, int(getattr(state, "current_bid", 0)))
        profit_if_win_now = expected_total - current_bid - total_cost
        # P(V > current_bid + C)：加权分布中价值高于「当前价+成本」的概率
        threshold = current_bid + total_cost
        if sorted_v.size and sorted_w.size:
            cut = int(np.searchsorted(sorted_v, threshold, side="right"))
            profit_prob_now = float(1.0 - float(np.sum(sorted_w[:cut])))
        else:
            profit_prob_now = 0.0
        profit_prob_now = float(min(1.0, max(0.0, profit_prob_now)))

        should_bid = safe_bid > 0
        if not should_bid:
            verdict = "放弃"
            notes.append(
                f"保守出价线为 0（P10 {p10:,.0f} ≤ 总成本 {total_cost:,}），本局大概率不赚钱，建议放弃。"
            )
        elif current_bid > 0 and current_bid >= breakeven:
            verdict = "放弃"
            notes.append(
                f"当前价 {current_bid:,} 已≥保本价 {breakeven:,}，继续加价期望净收益为负。"
            )
        elif current_bid > 0 and current_bid >= safe_bid:
            verdict = "谨慎"
            notes.append(
                f"当前价 {current_bid:,} 已超过保守线 {safe_bid:,}，仅当价值高于预期时才划算，谨慎。"
            )
        else:
            verdict = "可出价"
        if current_bid > 0:
            notes.append(
                f"若以当前价 {current_bid:,} 成交：期望净收益 {profit_if_win_now:,.0f}，"
                f"盈利概率 {profit_prob_now * 100:.0f}%。"
            )
        # 赢家诅咒提示
        notes.append("出价上限用 P10 而非期望值：赢了往往意味着你比对手高估，需留安全边际。")

        # Build 16-bin histogram between p02 and p98
        h_low, h_high = wq(0.02), wq(0.98)
        if h_high <= h_low:
            h_high = h_low + 100000.0
        edges = np.linspace(h_low, h_high, 17)
        hist_counts, _ = np.histogram(sim_totals, bins=edges, weights=sim_weights)
        histogram = [
            HistogramBin(low=int(edges[i]), high=int(edges[i + 1]), prob=round(float(hist_counts[i]), 4))
            for i in range(len(hist_counts))
        ]

        # 参考区间很窄时（相对宽度 ≤35%），说明游戏本身给出了较确定的答案，
        # 把模型期望向区间中点收缩（实测 82ad 的误差从 6.9% 降到 3.8%）。
        # 区间宽的局（如 34 倍跨度）不收缩，避免把可信的模型值拉偏。
        if (
            clues.ref_min is not None
            and clues.ref_max is not None
            and float(clues.ref_max) > float(clues.ref_min)
        ):
            _mid = (float(clues.ref_min) + float(clues.ref_max)) / 2.0
            _width = (float(clues.ref_max) - float(clues.ref_min)) / max(1.0, _mid)
            if _width <= 0.35:
                expected_total = 0.5 * expected_total + 0.5 * _mid
                notes.append(
                    f"参考区间较窄（宽度 {_width*100:.0f}%），期望已向区间中点 {_mid:,.0f} 收缩。"
                )

        revealed_cells = sum(bi.cells for bi in board_items if bi.has_outline) + sum(
            1 for bi in board_items if not bi.has_outline
        )

        # 未揭示格占比高时（>15%），已展示部分可能只覆盖了盲盒较小比例，
        # 仅按已展示估值会系统性偏低（实测 ebcd 34/89 格未揭示，低估 66%）。
        # 这里用参考区间中点回补「未揭示部分应占的份额」。
        _unk_cells = float(np.dot(sim_unk_cells, sim_weights))
        _unk_val = float(np.dot(sim_unknowns, sim_weights))
        if (
            has_unrevealed
            and _unk_cells > 0
            and clues.ref_min
            and clues.ref_max
            and float(clues.ref_max) > float(clues.ref_min)
        ):
            _ratio = _unk_cells / max(1.0, _unk_cells + revealed_cells)
            if _ratio >= 0.15:
                _mid = (float(clues.ref_min) + float(clues.ref_max)) / 2.0
                _known = max(0.0, expected_total - _unk_val)
                _filled = _known + max(0.0, _mid - _known) * _ratio
                if _filled > expected_total:
                    expected_total = _filled
                    notes.append(
                        f"有 {_unk_cells:.0f} 格未揭示（占 {_ratio*100:.0f}%），"
                        f"已按参考区间中点 {_mid:,.0f} 回补未展示部分。"
                    )

        return PredictionResult(
            expected_total=round(expected_total, 0),
            median_total=round(p50, 0),
            p10=round(p10, 0),
            p25=round(p25, 0),
            p75=round(p75, 0),
            p90=round(p90, 0),
            known_expected=round(known_expected, 0),
            known_min=known_min_sum,
            known_max=known_max_sum,
            unknown_expected=round(unknown_expected, 0),
            estimated_total_cells=round(float(np.dot(sim_box_cells, sim_weights)), 1),
            revealed_cells=revealed_cells,
            unknown_cells=round(float(np.dot(sim_unk_cells, sim_weights)), 1),
            recommended_bid_safe=safe_bid,
            recommended_bid_fair=breakeven,
            simulations=n_sim,
            effective_sample_size=round(ess, 1),
            entry_fee=entry_fee,
            clue_cost=clue_cost,
            total_cost=total_cost,
            breakeven_price=breakeven,
            safe_bid=safe_bid,
            current_bid=current_bid,
            profit_if_win_now=round(profit_if_win_now, 0),
            profit_prob_now=round(profit_prob_now, 3),
            should_bid=should_bid,
            verdict=verdict,
            item_estimates=item_estimates,
            histogram=histogram,
            notes=notes,
        )
