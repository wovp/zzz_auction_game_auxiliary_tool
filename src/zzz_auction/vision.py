from __future__ import annotations

import json
import re
import time
from pathlib import Path
from collections import Counter
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from .models import (
    AggregateClues,
    BoardItem,
    CandidateClue,
    CATEGORY_NAMES,
    CATEGORY_ALIASES,
    LABEL_TO_QUALITY,
    MatchState,
    NAME_TO_CATEGORY,
    StatRow,
)
from .layout import (
    REF_W, REF_H, GRID_XS, GRID_YS,
    ROI_TOP_HEADER, ROI_REF_ESTIMATE, ROI_CLUE_TABLE, ROI_CLUE_TABS,
    ROI_CLUE_LOG, ROI_BOARD_CLUE_TEXT, ROI_DEBRIEF_MID,
    ROI_MY_BID, ROI_BID_STEPS, ROI_BID_COUNT,
    ROI_CANDIDATE_CLUES, ROI_DEBRIEF_TITLE, ROI_DEBRIEF_PROFIT,
    ROI_DEBRIEF_PLAYERS, ROI_DEBRIEF_BADGE,
    CLUE_COL_BOUNDARIES, CLUE_ICON_X, SIZE_ICON_X,
)

DEFAULT_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "data" / "templates"
DEFAULT_SPRITES_DIR = Path(__file__).resolve().parents[2] / "data" / "sprites"
DEFAULT_SPRITES_INDEX = Path(__file__).resolve().parents[2] / "data" / "sprites_index.json"

TEMPLATE_FILES: Dict[int, str] = {
    1: "cat_1_tactical.png",
    2: "cat_2_industrial.png",
    3: "cat_3_jewelry.png",
    4: "cat_4_media.png",
    5: "cat_5_collectible.png",
    6: "cat_6_apparel.png",
}


def _imread_unicode(path: Path, flags: int) -> Optional[np.ndarray]:
    """cv2.imread 在 Windows 上不支持含中文/日文的路径，这里改用 imdecode 绕开。

    直接 imread 会静默返回 None，导致模板/图鉴全部加载失败，
    表现为「识别不出任何品类、精确匹配永远失效」。
    """
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if buf.size == 0:
        return None
    try:
        return cv2.imdecode(buf, flags)
    except cv2.error:
        return None


def _to_720p(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w == REF_W and h == REF_H:
        return frame_bgr
    interp = cv2.INTER_AREA if w > REF_W else cv2.INTER_LINEAR
    return cv2.resize(frame_bgr, (REF_W, REF_H), interpolation=interp)


def _crop_scaled(frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    sx = w / REF_W
    sy = h / REF_H
    rx0, ry0 = max(0, int(round(x0 * sx))), max(0, int(round(y0 * sy)))
    rx1, ry1 = min(w, int(round(x1 * sx))), min(h, int(round(y1 * sy)))
    return frame_bgr[ry0:ry1, rx0:rx1]


def _parse_int(s: str) -> Optional[int]:
    digits = re.sub(r"[^\d]", "", s)
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def _parse_value(s: str) -> Optional[int]:
    """Parse currency amounts supporting K (x1,000), M (x1,000,000), 万 (x10,000), and commas."""
    txt = s.strip().replace(",", "").replace(" ", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*([kKmM万])?", txt)
    if not m:
        return None
    try:
        num = float(m.group(1))
    except ValueError:
        return None
    unit = (m.group(2) or "").upper()
    if unit == "K":
        num *= 1_000.0
    elif unit == "M":
        num *= 1_000_000.0
    elif unit == "万":
        num *= 10_000.0
    return int(round(num))


class BoardVisionParser:
    def __init__(
        self,
        template_dir: Path = DEFAULT_TEMPLATE_DIR,
        sprites_dir: Path = DEFAULT_SPRITES_DIR,
        sprites_index: Path = DEFAULT_SPRITES_INDEX,
    ) -> None:
        # Limit ONNXRuntime CPU threads so OCR never hogs all cores or hurts game FPS
        self.ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        # 本帧所有 OCR 调用的原始输出（ROI + 文本 + 置信度），供阶段诊断落盘。
        # 只保留最后一帧，内存开销很小（每帧几十条）。
        self.last_ocr: List[dict] = []
        self.templates: Dict[int, np.ndarray] = {}
        for cid, fname in TEMPLATE_FILES.items():
            p = template_dir / fname
            if p.exists():
                tpl = _imread_unicode(p, cv2.IMREAD_GRAYSCALE)
                if tpl is not None:
                    self.templates[cid] = tpl
        # Load extracted item sprite templates (from encyclopedia video) if available
        self.sprites: List[dict] = []
        self.detected_venue: Optional[str] = None
        self._load_sprites(sprites_dir, sprites_index)

    def _load_sprites(self, sprites_dir: Path, sprites_index: Path) -> None:
        """加载 sprite 特征向量；优先读 npy 缓存（合并为单矩阵），未命中才解码 PNG。"""
        if not sprites_index.exists():
            return
        try:
            records = json.loads(sprites_index.read_text(encoding="utf-8"))
        except Exception:
            return
        cache_path = sprites_index.with_suffix(".vec.npy")
        vectors: Optional[np.ndarray] = None
        if cache_path.exists():
            try:
                # 缓存失效判断：索引文件比缓存新则重建
                if cache_path.stat().st_mtime >= sprites_index.stat().st_mtime:
                    vectors = np.load(cache_path, allow_pickle=False)
            except Exception:
                vectors = None

        if vectors is None:
            vec_list: List[np.ndarray] = []
            for rec in records:
                p = sprites_dir / rec["file"]
                if not p.exists():
                    vec_list.append(np.zeros(1, dtype=np.float32))
                    continue
                img = _imread_unicode(p, cv2.IMREAD_COLOR)
                if img is None:
                    vec_list.append(np.zeros(1, dtype=np.float32))
                    continue
                s32 = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                mask = np.ones((32, 32), dtype=bool)
                mask[21:, 21:] = False
                vec = s32[mask].reshape(-1)
                vec = vec - vec.mean()
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    vec /= norm
                vec_list.append(vec if norm > 1e-6 else np.zeros(1, dtype=np.float32))
            # 统一维度（正常向量长度一致；退化的用 0 向量补齐）
            dim = max(len(v) for v in vec_list)
            vectors = np.zeros((len(vec_list), dim), dtype=np.float32)
            for i, v in enumerate(vec_list):
                vectors[i, : len(v)] = v
            try:
                np.save(cache_path, vectors)
            except Exception:
                pass

        for i, rec in enumerate(records):
            if i >= vectors.shape[0]:
                break
            rec_copy = dict(rec)
            rec_copy["vec"] = vectors[i]
            self.sprites.append(rec_copy)

    def _match_full_sprite(
        self, f720: np.ndarray, r0: int, c0: int, r1: int, c1: int, quality: Optional[int]
    ) -> Optional[dict]:
        """Match a full-info item sprite on the board against the encyclopedia sprite library."""
        if not self.sprites:
            return None
        rows, cols = r1 - r0 + 1, c1 - c0 + 1
        x0, x1 = int(round(GRID_XS[c0])) + 4, int(round(GRID_XS[c1 + 1])) - 4
        y0, y1 = int(round(GRID_YS[r0])) + 4, int(round(GRID_YS[r1 + 1])) - 4
        crop = f720[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        # Check that crop has actual textured sprite (not a blank solid-color rectangle)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if float(gray.std()) < 22.0:
            return None
        # Center-crop to square if rectangular (sprites are centered inside multi-cell boxes)
        ch, cw = crop.shape[:2]
        side = min(ch, cw)
        cy, cx = ch // 2, cw // 2
        sq = crop[cy - side // 2 : cy - side // 2 + side, cx - side // 2 : cx - side // 2 + side]
        if sq.size == 0:
            return None
        s32 = cv2.resize(sq, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        mask = np.ones((32, 32), dtype=bool)
        mask[21:, 21:] = False
        vec = s32[mask].reshape(-1)
        vec = vec - vec.mean()
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
        vec /= norm

        best_rec = None
        best_score = 0.0
        for rec in self.sprites:
            if rec["rows"] != rows or rec["cols"] != cols:
                continue
            if quality is not None and rec["quality"] != quality:
                continue
            sc = float(np.dot(vec, rec["vec"]))
            if sc > best_score:
                best_score = sc
                best_rec = rec
        if best_rec is None or best_score < 0.58:
            return None
        out = dict(best_rec)
        out["_score"] = best_score
        return out

    def _classify_cell_color(self, hsv_720: np.ndarray, r: int, c: int) -> Tuple[str, Optional[int]]:
        """Classify cell (r, c) into ('empty'|'grey'|'q', quality_or_None)."""
        x0, x1 = int(GRID_XS[c]) + 5, int(GRID_XS[c + 1]) - 5
        y0, y1 = int(GRID_YS[r]) + 5, int(GRID_YS[r + 1]) - 5
        patch = hsv_720[y0:y1, x0:x1]
        # Sample the 4 corners (6x6 each) to avoid the center icon
        corners = np.concatenate(
            [
                patch[:6, :6].reshape(-1, 3),
                patch[:6, -6:].reshape(-1, 3),
                patch[-6:, :6].reshape(-1, 3),
                patch[-6:, -6:].reshape(-1, 3),
            ],
            axis=0,
        )
        h, s, v = np.median(corners, axis=0)
        if v < 42:
            return "empty", None
        if s < 35:
            # 低饱和：暗的是空格背景（实测 V≈53），亮白块才保留为待定品质
            if v < 90:
                return "empty", None
            return "grey", None
        if (h <= 14 or h >= 165) and s >= 110:
            return "q", 5  # Z (red)
        if 15 <= h <= 36 and s >= 120:
            return "q", 4  # S (gold)
        if 52 <= h <= 92 and s >= 65:
            return "q", 1  # C (green)
        if 95 <= h <= 124 and s >= 100:
            return "q", 2  # B (blue)
        if 125 <= h <= 158 and s >= 95:
            return "q", 3  # A (purple)
        return "grey", None

    def _is_dashed_single_cell(self, hsv_720: np.ndarray, r: int, c: int) -> bool:
        """Check if a 1x1 cell has a dashed border (partial reveal, no outline)."""
        x0, x1 = int(round(GRID_XS[c])), int(round(GRID_XS[c + 1]))
        y0, y1 = int(round(GRID_YS[r])), int(round(GRID_YS[r + 1]))
        # Sample 1-2px along the outer colored border of the cell
        top_v = hsv_720[y0 + 1 : y0 + 4, x0 + 6 : x1 - 6, 2].max(axis=0).astype(np.float32)
        bot_v = hsv_720[y1 - 3 : y1, x0 + 6 : x1 - 6, 2].max(axis=0).astype(np.float32)
        left_v = hsv_720[y0 + 6 : y1 - 6, x0 + 1 : x0 + 4, 2].max(axis=1).astype(np.float32)
        right_v = hsv_720[y0 + 6 : y1 - 6, x1 - 3 : x1, 2].max(axis=1).astype(np.float32)
        # Solid borders have uniform brightness along the edge (low std);
        # dashed borders oscillate sharply between bright dash and dark gap (high std).
        stds = [float(arr.std()) for arr in (top_v, bot_v, left_v, right_v) if arr.size > 4]
        if not stds:
            return False
        return float(np.median(stds)) > 26.0

    def _has_separating_trench(
        self, hsv_720: np.ndarray, r1: int, c1: int, r2: int, c2: int, same_color: bool = True
    ) -> bool:
        """Return True iff there is a continuous dark grid trench separating two adjacent cells."""
        if r1 == r2:
            sx = int(round(GRID_XS[max(c1, c2)]))
            y0, y1 = int(round(GRID_YS[r1])) + 4, int(round(GRID_YS[r1 + 1])) - 4
            band = hsv_720[y0:y1, sx - 2 : sx + 3, 2]
            if band.size == 0:
                return True
            trench_profile = band.min(axis=1)
            inner = np.concatenate([band[:, 0], band[:, -1]])
        else:
            sy = int(round(GRID_YS[max(r1, r2)]))
            x0, x1 = int(round(GRID_XS[c1])) + 4, int(round(GRID_XS[c1 + 1])) - 4
            band = hsv_720[sy - 2 : sy + 3, x0:x1, 2]
            if band.size == 0:
                return True
            trench_profile = band.min(axis=0)
            inner = np.concatenate([band[0], band[-1]])
        # 用相对亮度：分隔线要明显暗于物品本体才算真正隔开。
        # 固定阈值 40 在 JPEG 压缩/缩放后失效（黑线被抬亮），会把相邻物品粘成一大块。
        cell_v = float(np.median(inner)) if inner.size else 255.0
        dark_thresh = max(35.0, 0.50 * cell_v)
        # Same-color adjacent cells only split when a nearly continuous black trench runs edge-to-edge (>=78%);
        # different-color adjacent cells split more eagerly (>=50%) so touching distinct items never merge.
        thresh = 0.78 if same_color else 0.50
        dark_frac = float((trench_profile < dark_thresh).mean())
        return dark_frac >= thresh

    def _match_category_icon(
        self, gray_720: np.ndarray, r0: int, c0: int, r1: int, c1: int
    ) -> Optional[int]:
        cx = int(round((GRID_XS[c0] + GRID_XS[c1 + 1]) / 2))
        cy = int(round((GRID_YS[r0] + GRID_YS[r1 + 1]) / 2))
        patch_raw = gray_720[cy - 16 : cy + 16, cx - 16 : cx + 16]
        if patch_raw.shape != (32, 32):
            return None
        if float(patch_raw.std()) < 12.0:
            return None
        patch_norm = cv2.normalize(patch_raw, None, 0, 255, cv2.NORM_MINMAX)
        best_cid = None
        best_score = 0.0
        for cid, tpl in self.templates.items():
            res = cv2.matchTemplate(patch_norm, tpl, cv2.TM_CCOEFF_NORMED)
            sc = float(res.max())
            if sc > best_score:
                best_score = sc
                best_cid = cid
        return best_cid if best_score > 0.65 else None

    def _classify_item_border_quality(
        self,
        hsv_720: np.ndarray,
        r0: int,
        c0: int,
        r1: int,
        c1: int,
        cell_kind: List[List[Tuple[str, Optional[int]]]],
    ) -> Optional[int]:
        """Classify quality of a (possibly multi-cell) item using its outer colored border."""
        x0, x1 = int(round(GRID_XS[c0])), int(round(GRID_XS[c1 + 1]))
        y0, y1 = int(round(GRID_YS[r0])), int(round(GRID_YS[r1 + 1]))
        # Sample 3px inside the 4 outer edges of the bounding box (border is always the item's true quality color)
        strips = [
            hsv_720[y0 + 1 : y0 + 5, x0 + 4 : x1 - 4].reshape(-1, 3),
            hsv_720[y1 - 5 : y1 - 1, x0 + 4 : x1 - 4].reshape(-1, 3),
            hsv_720[y0 + 4 : y1 - 4, x0 + 1 : x0 + 5].reshape(-1, 3),
            hsv_720[y0 + 4 : y1 - 4, x1 - 5 : x1 - 1].reshape(-1, 3),
        ]
        border = np.concatenate(strips, axis=0)
        sat_mask = (border[:, 1] >= 75) & (border[:, 2] >= 60)
        if float(sat_mask.mean()) < 0.15:
            # 最终拍卖界面用「纯色块填充」表示品质，边框只是黑色格线，
            # 这里按物品覆盖的格子颜色投票回退，否则整盘品质都会被判成未知。
            votes: Dict[int, int] = {}
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    cq = cell_kind[rr][cc][1]
                    if cq:
                        votes[cq] = votes.get(cq, 0) + 1
            if votes:
                return max(votes, key=votes.get)
            return None
        h = float(np.median(border[sat_mask, 0]))
        if h <= 14 or h >= 165:
            return 5  # Z (red)
        if 15 <= h <= 36:
            return 4  # S (gold)
        if 52 <= h <= 92:
            return 1  # C (green)
        if 95 <= h <= 124:
            return 2  # B (blue)
        if 125 <= h <= 158:
            return 3  # A (purple)
        return cell_kind[r0][c0][1]

    def is_board_complete(self, frame_bgr: np.ndarray) -> bool:
        """Check that the 12x10 board is fully visible and NOT occluded by drawers/banners."""
        f720 = _to_720p(frame_bgr)
        v = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)[:, :, 2]
        # 1. Outer black borders of the 12x10 grid must be dark
        left_edge = float(np.median(v[165:600, 175:179]))
        right_edge = float(np.median(v[165:600, 717:721]))
        top_edge = float(np.median(v[155:159, 185:710]))
        bot_edge = float(np.median(v[608:612, 185:710]))
        if left_edge > 38 or right_edge > 38 or top_edge > 38 or bot_edge > 38:
            return False
        # 2. The silver-grey right bezel of the board frame (x=723..730) must be visible;
        # when the '已有线索' drawer slides out, it covers this bezel with dark/occluded UI!
        bezel = float(np.median(v[165:600, 723:730]))
        if bezel < 35 or (bezel - right_edge) < 22:
            return False
        return True

    def parse_board(self, frame_bgr: np.ndarray) -> List[BoardItem]:
        f720 = _to_720p(frame_bgr)
        hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)

        # 1. Classify all 10x12 cells
        cell_kind = [[("empty", None) for _ in range(12)] for _ in range(10)]
        cell_v = np.zeros((10, 12), dtype=np.float32)
        for r in range(10):
            for c in range(12):
                kind, q = self._classify_cell_color(hsv, r, c)
                cell_kind[r][c] = (kind, q)
                x0, x1 = int(GRID_XS[c]) + 6, int(GRID_XS[c + 1]) - 6
                y0, y1 = int(GRID_YS[r]) + 6, int(GRID_YS[r + 1]) - 6
                cell_v[r, c] = float(np.median(hsv[y0:y1, x0:x1, 2]))

        # 2. Union-Find on revealed cells sharing an open seam
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

        def find(x: Tuple[int, int]) -> Tuple[int, int]:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for r in range(10):
            for c in range(12):
                if cell_kind[r][c][0] != "empty":
                    parent[(r, c)] = (r, c)

        for r in range(10):
            for c in range(12):
                if cell_kind[r][c][0] == "empty":
                    continue
                for dr, dc in ((0, 1), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 12:
                        if cell_kind[nr][nc][0] == "empty":
                            continue
                        same_col = cell_kind[nr][nc] == cell_kind[r][c]
                        if not self._has_separating_trench(hsv, r, c, nr, nc, same_color=same_col):
                            union((r, c), (nr, nc))

        # 3. Group components into BoardItem objects
        groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for cell in parent:
            groups.setdefault(find(cell), []).append(cell)

        items: List[BoardItem] = []
        for cells in groups.values():
            r0 = min(r for r, _ in cells)
            r1 = max(r for r, _ in cells)
            c0 = min(c for _, c in cells)
            c1 = max(c for _, c in cells)
            rows, cols = r1 - r0 + 1, c1 - c0 + 1

            # 未揭示块判定：覆盖格子多数是低饱和白色/浅灰时，属于「盲盒未公开」区域。
            # 提前竞拍会把盲盒提前结束，出价阶段只公开一部分，这些白块不能被当成
            # 品质未知物品去按场馆先验估值（实测会让期望翻倍）。
            cell_total = rows * cols
            grey_cells = 0
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    if cell_kind[rr][cc][0] == "grey":
                        grey_cells += 1
            unrevealed = grey_cells >= max(1, int(round(cell_total * 0.6)))

            # Determine item quality from its OUTER border strip (robust even when full-info sprite covers center!)
            q = None if unrevealed else self._classify_item_border_quality(
                hsv, r0, c0, r1, c1, cell_kind
            )
            color_quality = q  # 颜色分类的原始结论，保留用于校准颜色映射

            # Check if 1x1 cell is a dashed partial reveal
            has_outline = not unrevealed
            if rows == 1 and cols == 1 and not unrevealed:
                if self._is_dashed_single_cell(hsv, r0, c0):
                    has_outline = False

            cat_id = None if unrevealed else self._match_category_icon(gray, r0, c0, r1, c1)
            is_full = False
            exact_id = None
            # 「揭示所有信息」类线索生效后，盘面物品会从「色块+品类图标」变成完整缩略图，
            # 此时可以精确匹配到具体藏品。实测色块模式的相似度上限只有 0.57，
            # 所以用 0.72 作为「确实是缩略图」的判据，不会误命中。
            sprite = None if unrevealed or not has_outline else self._match_full_sprite(
                f720, r0, c0, r1, c1, q
            )
            sprite_score = float((sprite or {}).get("_score", 0.0))
            if sprite is not None and (sprite_score >= 0.72 or cat_id is None):
                is_full = True
                exact_id = int(sprite["item_id"])
                cat_id = int(sprite["category_id"])
                q = int(sprite["quality"])
            items.append(
                BoardItem(
                    r0=r0,
                    c0=c0,
                    r1=r1,
                    c1=c1,
                    has_outline=has_outline,
                    quality=q,
                    category_id=cat_id,
                    is_full_info=is_full,
                    exact_item_id=exact_id,
                    unrevealed=unrevealed,
                    color_quality=color_quality,
                )
            )

        items.sort(key=lambda it: (it.r0, it.c0))
        return items

    def parse_bid_panel(self, frame_bgr: np.ndarray, state) -> None:
        """解析出价面板：我的出价、加价档位（-25万/+25万/+100万）、可出价次数。"""
        bid_items = self._ocr_roi(frame_bgr, *ROI_MY_BID)
        for i, (_bx, _by, t, _sc) in enumerate(bid_items):
            m = re.search(r"我的出价[：:]\s*([\d,]+)", t.replace(" ", ""))
            if not m:
                continue
            val = _parse_int(m.group(1))
            if val is not None and val >= 10000:
                state.current_bid = int(val)
            elif i + 1 < len(bid_items):
                # OCR 会把「250,000」拆成「我的出价：2」+「250,000」，取紧随的纯数字
                nxt = re.sub(r"[^\d]", "", bid_items[i + 1][2])
                if nxt:
                    state.current_bid = int(nxt)
            break
        steps: List[int] = []
        for _, _, t, _ in self._ocr_roi(frame_bgr, *ROI_BID_STEPS):
            for m in re.finditer(r"([+-])\s*([\d,]+)", t.replace(" ", "")):
                val = _parse_int(m.group(2))
                if val is not None:
                    steps.append(int(val) if m.group(1) == "+" else -int(val))
        if steps:
            state.bid_steps = sorted(set(steps))
        for _, _, t, _ in self._ocr_roi(frame_bgr, *ROI_BID_COUNT):
            # OCR 可能把「次数」读成「块数」，只取末尾数字
            m = re.search(r"可出价.*?(\d+)", t.replace(" ", ""))
            if m:
                state.bid_count = int(m.group(1))
                break

    def _ocr_roi(self, frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int):
        crop = _crop_scaled(frame_bgr, x0, y0, x1, y1)
        res, _ = self.ocr(crop)
        # 记录原始 OCR 输出（含低置信度），便于事后判断是「没读到」还是「读错」
        raw_items = [
            {"t": str(t).strip(), "s": round(float(sc), 3)} for _box, t, sc in (res or [])
        ]
        if not res:
            self.last_ocr.append({"roi": [x0, y0, x1, y1], "raw": raw_items, "kept": 0})
            return []
        h, w = frame_bgr.shape[:2]
        sx, sy = REF_W / w, REF_H / h
        out = []
        kept_items = []
        for box, txt, score in res:
            if score < 0.55:
                continue
            bx = x0 + (min(p[0] for p in box) + max(p[0] for p in box)) * 0.5 * sx
            by = y0 + (min(p[1] for p in box) + max(p[1] for p in box)) * 0.5 * sy
            out.append((bx, by, txt.strip(), float(score)))
            kept_items.append({"t": txt.strip(), "x": round(bx, 1), "y": round(by, 1), "s": round(float(score), 3)})
        self.last_ocr.append(
            {"roi": [x0, y0, x1, y1], "raw": raw_items, "kept": len(kept_items), "items": kept_items}
        )
        return out

    def _looks_like_auction_ui(self, frame_bgr: np.ndarray) -> bool:
        """Ultra-fast (<0.5ms) pixel pre-check before running any OCR.

        Returns False immediately when on desktop/lobby/combat so idle CPU stays ~1%.
        """
        f720 = _to_720p(frame_bgr)
        v = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)[:, :, 2]
        # 参考估值暗条：标题条实际位于 y≈80..104（此前用 82:142 过长，采到下方白底导致误判 idle）
        ref_pill_dark = float(np.median(v[80:104, 310:580])) < 62.0
        # 12×10 盘面左侧外黑边（最稳定的特征）
        left_edge_dark = float(np.median(v[165:600, 175:179])) < 45.0
        # 顶部阶段栏暗条（最终拍卖/出价阶段）
        top_bar_dark = float(np.median(v[22:58, 480:790])) < 65.0
        # 盘面整体暗框：估值条没采到时，用左黑边 + 底黑边兜底
        bottom_edge_dark = float(np.median(v[608:612, 185:710])) < 45.0
        if left_edge_dark and bottom_edge_dark:
            return True
        return (ref_pill_dark and left_edge_dark) or (ref_pill_dark and top_bar_dark)

    def detect_screen_and_header(
        self, frame_bgr: np.ndarray, check_debrief: bool = False
    ) -> Tuple[str, int, str, Optional[int], Optional[int]]:
        """Return (screen_type, round_num, phase, ref_min, ref_max)."""
        if not self._looks_like_auction_ui(frame_bgr):
            if check_debrief:
                # 主判据：结算页独有的左侧标签，至少命中 2 个才算（避免单标签误判）。
                # 拍卖界面也可能出现「BID」字样，所以标题不再作为第一判据。
                mid_items = self._ocr_roi(frame_bgr, *ROI_DEBRIEF_MID)
                mid_text = " ".join(t for _, _, t, _ in mid_items)
                marker_hits = sum(
                    1
                    for k in ("盲盒价值", "获拍者花费", "获拍者收益", "拍得者")
                    if k in mid_text
                )
                if marker_hits >= 2:
                    return "debrief", 0, "结算", None, None
                # 右侧竖排 DEBRIEF：实测 3/3 稳定命中，比标题可靠得多
                badge = self._ocr_roi(frame_bgr, *ROI_DEBRIEF_BADGE)
                if any("DEBRIEF" in t.upper() for _, _, t, _ in badge):
                    return "debrief", 0, "结算", None, None
                # 标题：必须是 BID + WON/LOST 的完整组合，不能只凭 "BID"
                # （实测常被读成 BID IOST、甚至拆成 BIL/1O/DST）
                title_items = self._ocr_roi(frame_bgr, *ROI_DEBRIEF_TITLE)
                title_text = " ".join(t for _, _, t, _ in title_items).upper()
                if "BID" in title_text and any(
                    k in title_text for k in ("WON", "LOST", "IOST")
                ):
                    return "debrief", 0, "结算", None, None
                # 最后兜底：「盲盒价值」是结算页独有词
                if "盲盒价值" in mid_text:
                    return "debrief", 0, "结算", None, None
            return "idle", 0, "", None, None

        top_items = self._ocr_roi(frame_bgr, *ROI_TOP_HEADER)
        top_text = " ".join(t for _, _, t, _ in top_items)

        # 场馆名一般在画面顶部，尝试 OCR 左侧区域（不额外增加太多开销时）
        venue_items = self._ocr_roi(frame_bgr, 30, 12, 430, 70)
        venue_text = " ".join(t for _, _, t, _ in venue_items)
        self.detected_venue = None
        if "富豪" in venue_text or "富豪" in top_text:
            self.detected_venue = "fuhao"
        elif "新贵" in venue_text or "新贵" in top_text:
            self.detected_venue = "xingui"
        elif "大众" in venue_text or "大众" in top_text:
            self.detected_venue = "dazhong"

        # Check if debrief/settlement screen
        if "盲盒价值" in top_text or "DEBRIEF" in top_text:
            return "debrief", 0, "结算", None, None

        round_num = 0
        m_round = re.search(r"第(\d)回合", top_text)
        if m_round:
            round_num = int(m_round.group(1))
        elif "最终拍卖" in top_text:
            round_num = 5

        phase = ""
        for p in ("线索购买", "公共线索", "线索拍卖", "抢拍阶段", "出价阶段"):
            if p in top_text:
                phase = p
                break

        # Check if clue modal is open (记录 / 表格 at top right)
        is_clue_modal = ("记录" in top_text and "表格" in top_text)

        # Read reference estimate (always visible when in auction!)
        ref_items = self._ocr_roi(frame_bgr, *ROI_REF_ESTIMATE)
        ref_text = " ".join(t for _, _, t, _ in ref_items)
        ref_min: Optional[int] = None
        ref_max: Optional[int] = None
        if "参考估值" in ref_text or "~" in ref_text or "～" in ref_text:
            val_tokens = sorted(
                [
                    (bx, t)
                    for bx, by, t, _ in ref_items
                    if by > 108 and len(re.sub(r"[^\d]", "", t)) >= 3
                ],
                key=lambda x: x[0],
            )
            if len(val_tokens) == 1:
                m_ref = re.search(r"([\d,]+)\s*[~～\-—]\s*([\d,]+)", val_tokens[0][1])
                if m_ref:
                    ref_min = _parse_int(m_ref.group(1))
                    ref_max = _parse_int(m_ref.group(2))
            elif len(val_tokens) >= 2:
                # RapidOCR can split as ("2,510,150", "0~8,737,650") OR ("1,432,311 ~ 8", "8,984,350")
                left_part = re.split(r"[~～\-—]", val_tokens[0][1])[0]
                right_part = re.split(r"[~～\-—]", val_tokens[-1][1])[-1]
                ref_min = _parse_int(left_part)
                ref_max = _parse_int(right_part)
                if ref_min is not None and ref_max is not None and ref_min > ref_max:
                    ref_min = None

        if ref_min is None and round_num == 0 and not phase:
            if check_debrief:
                mid_items = self._ocr_roi(frame_bgr, *ROI_DEBRIEF_MID)
                mid_text = " ".join(t for _, _, t, _ in mid_items)
                if "盲盒价值" in mid_text:
                    return "debrief", 0, "结算", None, None
            return "idle", 0, "", None, None

        if is_clue_modal:
            # Check if Table tab or Log tab is active
            tab_items = self._ocr_roi(frame_bgr, *ROI_CLUE_TABS)
            tab_text = " ".join(t for _, _, t, _ in tab_items)
            if "总件数" in tab_text or "总占格数" in tab_text:
                return "clue_table", round_num, phase, ref_min, ref_max
            return "clue_log", round_num, phase, ref_min, ref_max

        return "board", round_num, phase, ref_min, ref_max

    @staticmethod
    def _count_size_icon_cells(gray_720: np.ndarray, row_y: float) -> Optional[int]:
        """Count bright white mini-cells in the '占格数' row icon (1, 2, 4, 6, 9, or 12)."""
        iy = int(round(row_y))
        crop = gray_720[max(0, iy - 20) : min(REF_H, iy + 20), SIZE_ICON_X[0]:SIZE_ICON_X[1]]
        if crop.size == 0:
            return None
        # Bright white squares in the 4x3 mini-grid have gray > 175
        mask = (crop > 175).astype(np.uint8)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        # Each mini-cell at 720p is roughly 4x4 to 7x7 px (area 6..60)
        dot_count = 0
        for i in range(1, n_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if 5 <= area <= 65:
                dot_count += 1
        if dot_count in (1, 2, 4, 6, 9, 12):
            return dot_count
        # Snap to nearest valid cell size if 2 adjacent white dots merged slightly
        if dot_count > 0:
            valid = (1, 2, 4, 6, 9, 12)
            return min(valid, key=lambda v: abs(v - dot_count))
        return None

    def parse_clue_table(self, frame_bgr: np.ndarray, clues: AggregateClues) -> None:
        """Parse the '已有线索 -> 表格' panel and merge into clues."""
        manual = set(clues.manual_keys)
        f720 = _to_720p(frame_bgr)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)

        entries = self._ocr_roi(frame_bgr, *ROI_CLUE_TABLE)
        if not entries:
            return

        # Find section Y headers: 稀有度, 类型, 占格数
        rarity_y = None
        type_y = None
        size_y = None
        for bx, by, txt, _ in entries:
            if "稀有度" in txt:
                rarity_y = by
            elif "类型" in txt:
                type_y = by
            elif "占格" in txt:
                size_y = by

        # Group OCR tokens into horizontal rows (within 18px in Y)
        rows_list: List[List[Tuple[float, float, str, float]]] = []
        for tok in sorted(entries, key=lambda e: e[1]):
            if any(h in tok[2] for h in ("稀有度", "类型", "占格")):
                continue
            placed = False
            for row in rows_list:
                if abs(row[0][1] - tok[1]) < 18:
                    row.append(tok)
                    placed = True
                    break
            if not placed:
                rows_list.append([tok])

        for row in rows_list:
            row_y = float(np.mean([t[1] for t in row]))
            # Parse column values by X coordinate
            stat = StatRow()
            label_tok = None
            for bx, by, txt, _ in row:
                if bx < CLUE_COL_BOUNDARIES[0]:
                    label_tok = txt
                elif CLUE_COL_BOUNDARIES[0] <= bx < CLUE_COL_BOUNDARIES[1]:
                    val = _parse_int(txt)
                    if val is not None and "?" not in txt and "？" not in txt:
                        stat.count = val
                elif CLUE_COL_BOUNDARIES[1] <= bx < CLUE_COL_BOUNDARIES[2]:
                    val = _parse_value(txt)
                    if val is not None and (val == 0 or val >= 300) and "?" not in txt and "？" not in txt:
                        stat.total_value = val
                elif CLUE_COL_BOUNDARIES[2] <= bx < CLUE_COL_BOUNDARIES[3]:
                    val = _parse_value(txt)
                    if val is not None and (val == 0 or val >= 300) and "?" not in txt and "？" not in txt:
                        stat.avg_value = float(val)
                elif bx >= CLUE_COL_BOUNDARIES[3]:
                    val = _parse_int(txt)
                    if val is not None and "?" not in txt and "？" not in txt:
                        stat.total_cells = val

            if stat.count is None and stat.total_value is None and stat.avg_value is None and stat.total_cells is None:
                continue

            # Determine which section this row belongs to (稀有度 / 类型 / 占格数)
            sections = [
                (y, name)
                for y, name in ((rarity_y, "rarity"), (type_y, "type"), (size_y, "size"))
                if y is not None and row_y > y
            ]
            if not sections:
                continue
            section = max(sections, key=lambda x: x[0])[1]
            in_rarity = section == "rarity"
            in_type = section == "type"
            in_size = section == "size"

            if in_rarity:
                q_id: Optional[int] = None
                if label_tok:
                    for ch in label_tok.upper():
                        if ch in LABEL_TO_QUALITY:
                            q_id = LABEL_TO_QUALITY[ch]
                            break
                if q_id is None:
                    # Fallback: sample HSV color of badge at x=730, y=row_y
                    iy = int(round(row_y))
                    patch = hsv[max(0, iy - 10) : min(REF_H, iy + 10), 715:745]
                    if patch.size > 0:
                        sat_mask = patch[:, :, 1] > 80
                        if sat_mask.any():
                            h_med = float(np.median(patch[:, :, 0][sat_mask]))
                            if h_med <= 14 or h_med >= 165:
                                q_id = 5
                            elif 15 <= h_med <= 36:
                                q_id = 4
                            elif 52 <= h_med <= 92:
                                q_id = 1
                            elif 95 <= h_med <= 124:
                                q_id = 2
                            elif 125 <= h_med <= 158:
                                q_id = 3
                if q_id is not None:
                    cur = clues.by_quality.setdefault(q_id, StatRow())
                    self._merge_stat(cur, stat, manual, f"quality:{q_id}")

            elif in_type:
                # Match category icon at x=728, y=row_y (table icons are ~38px wide, larger than 28px board templates)
                iy = int(round(row_y))
                crop = gray[max(0, iy - 22) : min(REF_H, iy + 22), CLUE_ICON_X[0]:CLUE_ICON_X[1]]
                if crop.shape[0] >= 36 and crop.shape[1] >= 40:
                    crop_norm = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)
                    best_cid, best_sc = None, 0.0
                    for cid, tpl in self.templates.items():
                        for scale in (0.85, 1.0, 1.15, 1.3):
                            th = max(12, int(round(tpl.shape[0] * scale)))
                            tw = max(12, int(round(tpl.shape[1] * scale)))
                            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                            t_rs = cv2.resize(tpl, (tw, th), interpolation=interp)
                            if t_rs.shape[0] <= crop_norm.shape[0] and t_rs.shape[1] <= crop_norm.shape[1]:
                                sc = float(cv2.matchTemplate(crop_norm, t_rs, cv2.TM_CCOEFF_NORMED).max())
                                if sc > best_sc:
                                    best_sc = sc
                                    best_cid = cid
                    if best_cid is not None and best_sc > 0.62:
                        cur = clues.by_category.setdefault(best_cid, StatRow())
                        self._merge_stat(cur, stat, manual, f"category:{best_cid}")

            elif in_size:
                sz = self._count_size_icon_cells(gray, row_y)
                if sz is not None:
                    cur = clues.by_cell_size.setdefault(sz, StatRow())
                    self._merge_stat(cur, stat, manual, f"size:{sz}")

    def parse_clue_texts(self, frame_bgr: np.ndarray, clues: AggregateClues, roi: Tuple[int, int, int, int]) -> None:
        """Parse natural-language clue sentences from right panel or clue log."""
        manual = set(clues.manual_keys)

        def put(kind: str, key, field: str, target: StatRow, value) -> None:
            if AggregateClues.field_key(kind, key, field) not in manual:
                setattr(target, field, value)

        entries = self._ocr_roi(frame_bgr, *roi)
        if not entries:
            return
        # Combine nearby lines into paragraphs
        lines = [t for _, _, t, _ in sorted(entries, key=lambda e: (e[1], e[0]))]
        full_text = "".join(lines).replace(" ", "")

        # 1. 所有[CBASZ]级藏品的总占格数为N格
        for m in re.finditer(r"所有([CBASZ])级藏品的总占格数为(\d+)格", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            cur = clues.by_quality.setdefault(q, StatRow())
            put("quality", q, "total_cells", cur, int(m.group(2)))
            self._add_raw(clues, m.group(0))

        # 2. 所有[CBASZ]级藏品的总件数/总数量为N件（游戏里写的是"总数量"）
        for m in re.finditer(r"所有([CBASZ])级藏品的总(?:件数|数量)为(\d+)件?", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            cur = clues.by_quality.setdefault(q, StatRow())
            put("quality", q, "count", cur, int(m.group(2)))
            self._add_raw(clues, m.group(0))

        # 3. 所有[CBASZ]级藏品的总价值为X
        for m in re.finditer(r"所有([CBASZ])级藏品的总价值为([\d,]+)", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            val = _parse_int(m.group(2))
            if val is not None:
                cur = clues.by_quality.setdefault(q, StatRow())
                put("quality", q, "total_value", cur, val)
                self._add_raw(clues, m.group(0))

        # 4. 所有[CBASZ]级藏品的平均单价/平均单件价值为X
        for m in re.finditer(r"所有([CBASZ])级藏品的平均单[价件价值]*为([\d,]+)", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            val = _parse_int(m.group(2))
            if val is not None:
                cur = clues.by_quality.setdefault(q, StatRow())
                put("quality", q, "avg_value", cur, float(val))
                self._add_raw(clues, m.group(0))

        # 5. Category clues: XX类藏品...（含"文件/装备"等简写）
        cat_pat = "|".join(sorted(CATEGORY_ALIASES, key=len, reverse=True))
        for m in re.finditer(rf"({cat_pat})类藏品的平均单[价件价值]*为([\d,\.]+)", full_text):
            cid = CATEGORY_ALIASES[m.group(1)]
            val = _parse_int(m.group(2).split(".")[0])
            if val is not None and val >= 300:
                cur = clues.by_category.setdefault(cid, StatRow())
                put("category", cid, "avg_value", cur, float(val))
                self._add_raw(clues, m.group(0))

        for m in re.finditer(rf"({cat_pat})类藏品的总(?:件数|数量)为(\d+)", full_text):
            cid = CATEGORY_ALIASES[m.group(1)]
            cur = clues.by_category.setdefault(cid, StatRow())
            put("category", cid, "count", cur, int(m.group(2)))
            self._add_raw(clues, m.group(0))

        for m in re.finditer(rf"({cat_pat})类藏品的总占格数为(\d+)", full_text):
            cid = CATEGORY_ALIASES[m.group(1)]
            cur = clues.by_category.setdefault(cid, StatRow())
            put("category", cid, "total_cells", cur, int(m.group(2)))
            self._add_raw(clues, m.group(0))

        for m in re.finditer(rf"({cat_pat})类藏品的总价值为([\d,]+)", full_text):
            cid = CATEGORY_ALIASES[m.group(1)]
            val = _parse_int(m.group(2))
            if val is not None:
                cur = clues.by_category.setdefault(cid, StatRow())
                put("category", cid, "total_value", cur, val)
                self._add_raw(clues, m.group(0))

        # 6. 所有占格恰好为N格的藏品，其平均单价为X
        for m in re.finditer(r"占格恰好为(\d+)格的藏品.*?平均单[价件价值]*为([\d,]+)", full_text):
            sz = int(m.group(1))
            val = _parse_int(m.group(2))
            if val is not None:
                cur = clues.by_cell_size.setdefault(sz, StatRow())
                put("size", sz, "avg_value", cur, float(val))
                self._add_raw(clues, m.group(0))

        # 7. Total items in box（总件数 / 总数量）
        for m in re.finditer(r"(?:盲盒内|所有)藏品的总(?:件数|数量)为(\d+)", full_text):
            if AggregateClues.field_key("total_items", "", "value") not in manual:
                clues.total_items = int(m.group(1))
            self._add_raw(clues, m.group(0))

        # 8. Highest quality cap / zero-tier clues
        for m in re.finditer(r"(?:最高品质|最高稀有度)(?:藏品)?(?:为|是)([CBASZ])级?", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            clues.highest_quality = min(clues.highest_quality, q) if clues.highest_quality else q
            self._add_raw(clues, m.group(0))

        for m in re.finditer(r"(?:不含|没有|不存在)([CBASZ])级", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            cur = clues.by_quality.setdefault(q, StatRow())
            cur.count = 0
            cur.total_cells = 0
            self._add_raw(clues, m.group(0))

        # 9. "All items of quality Q / category C already revealed" -> prune from unknown region!
        for m in re.finditer(r"(?:已揭示|显示)(?:所有|全部)([CBASZ])级藏品", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            if q not in clues.exhausted_qualities:
                clues.exhausted_qualities.append(q)
            self._add_raw(clues, m.group(0))

        for m in re.finditer(rf"(?:已揭示|显示)(?:所有|全部)?({cat_pat})(?:品类下|类)?(?:所有|全部)藏品", full_text):
            cid = CATEGORY_ALIASES[m.group(1)]
            if cid not in clues.exhausted_categories:
                clues.exhausted_categories.append(cid)
            self._add_raw(clues, m.group(0))

    # 候选线索描述 → 可揭示的信息维度。
    # 游戏固定句式：「随机显示N件藏品的品质/品类/轮廓/价值」「随机显示N件藏品的品质和轮廓」
    _CLUE_DESC_RE = re.compile(
        r"(?:随机)?(?:显示|展示|揭示|公开)\s*(\d+)\s*件藏品(?:的)?[\s,，]*(.+?)[。.]?$"
    )

    def parse_candidate_clues(self, frame_bgr: np.ndarray) -> List[CandidateClue]:
        """解析右侧 3 张候选线索卡：描述、揭示维度、品级、价格。

        OCR 按 y 聚类成卡片；每张卡内，描述行下方最近的数字即价格。
        珍贵线索拍卖中一张卡可能带「竞价」与两个数字（当前价 / 我的报价），
        这里取较大者作为当前成交价。
        """
        entries = self._ocr_roi(frame_bgr, *ROI_CANDIDATE_CLUES)
        if not entries:
            return []

        # 找出描述行，作为每张卡的锚点。游戏有 3 类句式：
        #   1) 随机显示N件藏品的品质/品类/轮廓/价值
        #   2) 所有B级藏品的总数量为N件
        #   3) 当前文件类藏品的平均单件价值为X
        cat_pat = "|".join(sorted(CATEGORY_ALIASES, key=len, reverse=True))
        desc_rows: List[tuple] = []
        for bx, by, txt, sc in entries:
            raw = txt.strip()
            m = self._CLUE_DESC_RE.search(raw)
            if m:
                desc_rows.append((by, bx, raw, "reveal", m))
                continue
            # 候选卡未购买时答案是「？」，这里只认句式，不要求数字
            if re.search(r"所有([CBASZ])级藏品的总(?:件数|数量)为", raw):
                desc_rows.append((by, bx, raw, "count", None))
                continue
            if re.search(rf"(?:当前)?({cat_pat})类藏品的平均单[价件价值]*为", raw):
                desc_rows.append((by, bx, raw, "avg", None))
                continue
        if not desc_rows:
            return []
        desc_rows.sort(key=lambda r: r[0])

        cards: List[CandidateClue] = []
        for slot, (dy, dx, raw, kind, m) in enumerate(desc_rows[:3]):
            kinds: List[str] = []
            if kind == "reveal":
                cnt = int(m.group(1))
                detail = m.group(2)
                # 最强线索：「显示/揭示 N 件藏品的所有信息」= 品质+品类+轮廓+价值全给，
                # 等于直接锁定具体藏品，必须按四维全开处理，否则整张卡会被丢弃。
                if any(
                    k in detail for k in ("所有信息", "全部信息", "完整信息", "全部资料", "全部属性")
                ):
                    kinds.extend(["quality", "category", "outline", "value"])
                else:
                    if "品质" in detail or "稀有度" in detail:
                        kinds.append("quality")
                    if "品类" in detail or "类型" in detail or "种类" in detail:
                        kinds.append("category")
                    if "轮廓" in detail or "形状" in detail:
                        kinds.append("outline")
                    if "价值" in detail:
                        kinds.append("value")
            elif kind == "count":
                cnt = 1
                kinds.append("count")
            else:
                cnt = 1
                kinds.append("avg_value")
            if not kinds:
                continue

            # 卡片价格：描述行下方 15~70px 的数字（跳过 ID/人数等小数字）
            prices: List[int] = []
            for bx2, by2, txt2, _ in entries:
                if 0 < by2 - dy <= 105:
                    digits = re.sub(r"[^\d]", "", txt2)
                    if len(digits) >= 3:
                        val = _parse_int(txt2)
                        if val is not None and val >= 100:
                            prices.append(val)
            price = max(prices) if prices else None

            # 品级角标：卡片左上角 1..5（用「S1」「Z级」等文本；识别不到就留空）
            tier = None
            tm = re.search(r"([1-5])级|([SABZC])(\d)", raw)
            if tm:
                tier = int(tm.group(1)) if tm.group(1) else LABEL_TO_QUALITY.get(tm.group(2))

            cards.append(
                CandidateClue(
                    slot=slot,
                    desc=raw,
                    reveal_count=cnt,
                    kinds=kinds,
                    quality_tier=tier,
                    price=price,
                )
            )
        return cards

    def parse_debrief(self, frame_bgr: np.ndarray) -> Optional[dict]:
        """解析结算页，返回 {actual_value, winning_bid, my_profit, my_investment, won}。"""
        entries = self._ocr_roi(frame_bgr, 210, 150, 800, 620)
        if not entries:
            return None

        def value_under(label: str) -> Optional[int]:
            # 精确匹配标签（"获拍者花费"不能被"获拍者"抢先匹配）
            labs = [e for e in entries if e[2].strip() == label]
            if not labs:
                return None
            lx, ly = labs[0][0], labs[0][1]
            cands = [
                (abs(e[0] - lx) + abs(e[1] - (ly + 26)), e)
                for e in entries
                if e[1] > ly + 8 and (e[1] - ly) <= 45 and re.search(r"\d", e[2])
            ]
            if not cands:
                return None
            return _parse_int(min(cands, key=lambda x: x[0])[1][2])

        actual = value_under("盲盒价值")
        spent = value_under("获拍者花费")
        # 是否获胜：BID WON / BID LOST 标题（OCR 常把 LOST 读成 IOST/OST）
        title = " ".join(e[2] for e in self._ocr_roi(frame_bgr, *ROI_DEBRIEF_TITLE)).upper()
        won = ("WON" in title) and not any(k in title for k in ("LOST", "IOST", "OST", "IOST"))
        def signed(txt: str) -> Optional[int]:
            """解析带 +/- 符号的金额；RapidOCR 的 _parse_int 会丢符号。"""
            v = _parse_int(txt)
            if v is None:
                return None
            return -abs(v) if "-" in txt else v

        # 我的收益：
        # - 拍得时用「获拍者收益」（官方值），符号按 盲盒价值 vs 获拍者花费 判断
        # - 未拍得时「获拍者收益」是别人的，改读底部玩家列表里第一位（自己）
        my_profit = None
        players: List[int] = []
        if not won:
            for _, _, txt, _ in self._ocr_roi(frame_bgr, *ROI_DEBRIEF_PLAYERS):
                if not re.search(r"\d\s*[,\d]{4,}", txt):
                    continue
                v = signed(txt)
                if v is not None:
                    players.append(v)
            if players:
                my_profit = players[0]
        else:
            for _, _, txt, _ in self._ocr_roi(frame_bgr, *ROI_DEBRIEF_PROFIT):
                if not re.search(r"[,\d]{5,}", txt):
                    continue
                v = _parse_int(txt)
                if v is not None and abs(v) > 1:
                    negative = (
                        actual is not None and spent is not None and spent > actual
                    ) or ("-" in txt)
                    my_profit = -abs(v) if negative else abs(v)
                    break
        # 本局投入：顶部被弹窗遮挡时可能读不到，返回 None 由用户补填
        invest = None
        top = self._ocr_roi(frame_bgr, 600, 90, 1050, 130)
        for _, _, txt, _ in top:
            if "投入" in txt:
                nums = re.findall(r"[\d,]+", txt)
                if nums:
                    invest = _parse_int(nums[-1])
                break
        return {
            "actual_value": actual,
            "winning_bid": spent,
            "my_profit": my_profit,
            # 获拍者收益单独返回：调用方若用出价交叉校验改判 won，可据此重选收益
            "winner_profit": my_profit if won else None,
            "my_investment": invest,
            "won": won,
            "all_profits": players,
        }

    @staticmethod
    def _merge_stat(
        target: StatRow, src: StatRow, manual: Optional[set] = None, prefix: str = ""
    ) -> None:
        """合并 OCR 统计；manual 中标记的字段由用户手动录入，不被覆盖。"""
        manual = manual or set()

        def allowed(field: str) -> bool:
            return not prefix or f"{prefix}:{field}" not in manual

        if src.count is not None and allowed("count"):
            target.count = src.count
        if src.total_value is not None and allowed("total_value"):
            target.total_value = src.total_value
        if src.avg_value is not None and allowed("avg_value"):
            target.avg_value = src.avg_value
        if src.total_cells is not None and allowed("total_cells"):
            target.total_cells = src.total_cells

    @staticmethod
    def _add_raw(clues: AggregateClues, text: str) -> None:
        if text not in clues.raw_texts:
            clues.raw_texts.append(text)


class MatchStateTracker:
    """Maintains incremental state across continuous low-FPS captures."""

    def __init__(self, parser: BoardVisionParser) -> None:
        self.parser = parser
        self.state = MatchState()
        self._last_revealed_count = 0
        self._last_thumb: Optional[np.ndarray] = None
        self.last_changed: bool = True
        self.detected_venue: Optional[str] = None
        # 参考估值多帧投票：单帧 OCR 会把 1,034,550 读成 1,000,550，
        # 用最近若干帧的众数可以几乎完全消除这类偶发误读。
        self._ref_votes: List[Tuple[int, int]] = []

    def reset(self) -> None:
        self.state = MatchState()
        self._last_revealed_count = 0
        self._last_thumb = None
        self.last_changed = True
        self.detected_venue = None
        self._ref_votes = []

    def _frame_changed(self, frame_bgr: np.ndarray) -> bool:
        # Compare downscaled ROI covering board + right panel (excluding top countdown timer y<75)
        f720 = _to_720p(frame_bgr)
        roi = f720[75:640, 170:1220]
        thumb = cv2.resize(roi, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._last_thumb is None:
            self._last_thumb = thumb
            return True
        diff = float(np.abs(thumb - self._last_thumb).mean())
        if diff < 1.2:
            return False
        self._last_thumb = thumb
        return True

    def update(self, frame_bgr: np.ndarray) -> MatchState:
        now = time.time()
        self.parser.last_ocr = []  # 每帧重置，诊断只取本帧的 OCR
        changed = self._frame_changed(frame_bgr)
        # Skip heavy OCR/parsing if already in auction and screen hasn't changed
        if self.state.in_auction and not changed:
            self.last_changed = False
            self.state.last_updated = now
            return self.state

        self.last_changed = True
        # 注意：不能用 in_auction 作为唯一条件。出价结束后某一帧会被判成 idle，
        # in_auction 随之变 False，之后结算页就永远检测不到（日志里只剩 idle 的根因）。
        # round_num > 0 表示本局仍在进行，继续检查结算页。
        screen_type, round_num, phase, ref_min, ref_max = self.parser.detect_screen_and_header(
            frame_bgr, check_debrief=self.state.in_auction or self.state.round_num > 0
        )
        # OCR 识别到的场馆，供后端自动切换先验
        self.detected_venue = getattr(self.parser, "detected_venue", None)

        if screen_type == "idle":
            self.state.screen_type = "idle"
            self.state.in_auction = False
            self.state.last_updated = now
            return self.state

        if screen_type == "debrief":
            parsed = self.parser.parse_debrief(frame_bgr)
            # 必须解析到有效盲盒价值才算真结算页。否则是画面切换/弹窗造成的误判，
            # 误判会把同一局拆成两局（实测 18:13:27 就发生过）。
            if not parsed or not parsed.get("actual_value"):
                self.state.screen_type = "idle"
                self.state.in_auction = False
                self.state.last_updated = now
                return self.state
            self.state.screen_type = "debrief"
            self.state.in_auction = False
            self.state.debrief = parsed
            self.state.last_updated = now
            return self.state

        # Auto-reset when transitioning from debrief/idle to Round 1, or when ref_min drops sharply
        if (
            self.state.screen_type == "debrief"
            or (round_num == 1 and self.state.round_num >= 2)
            or (
                ref_min is not None
                and self.state.clues.ref_min is not None
                and ref_min < self.state.clues.ref_min * 0.5
                and round_num == 1
            )
        ):
            self.reset()

        self.state.in_auction = True
        self.state.screen_type = screen_type
        if round_num > 0:
            if round_num != self.state.round_num:
                self._ref_votes = []  # 参考区间随回合变化，跨回合不能投票
            self.state.round_num = round_num
        if phase:
            self.state.phase = phase
        if ref_min is not None and ref_max is not None:
            # 多帧投票：同一局的参考区间不变，取最近 7 帧里出现最多的那一组
            self._ref_votes.append((int(ref_min), int(ref_max)))
            self._ref_votes = self._ref_votes[-7:]
            voted, votes = Counter(self._ref_votes).most_common(1)[0]
            if votes >= 2:
                ref_min, ref_max = voted
        if ref_min is not None:
            self.state.clues.ref_min = ref_min
        if ref_max is not None:
            self.state.clues.ref_max = ref_max

        # Only parse board when on main board screen AND the 12x10 board is completely unoccluded!
        # When '已有线索' (clue_table / clue_log) is open, skip board parsing and only read clues.
        if screen_type == "board" and self.parser.is_board_complete(frame_bgr):
            board_items = self.parser.parse_board(frame_bgr)
            if len(board_items) >= max(0, self._last_revealed_count - 2):
                self.state.board_items = board_items
                self._last_revealed_count = len(board_items)

        # Parse clues depending on screen type
        if screen_type == "clue_table":
            self.parser.parse_clue_table(frame_bgr, self.state.clues)
        elif screen_type == "clue_log":
            self.parser.parse_clue_texts(frame_bgr, self.state.clues, ROI_CLUE_LOG)
        elif screen_type == "board" and phase in ("公共线索", "抢拍阶段"):
            self.parser.parse_clue_texts(frame_bgr, self.state.clues, ROI_BOARD_CLUE_TEXT)

        # 候选线索卡：个人选购 / 珍贵竞拍阶段右侧 3 张卡
        if phase in ("线索购买", "线索拍卖"):
            self.state.candidate_clues = self.parser.parse_candidate_clues(frame_bgr)

        # 出价面板：我的出价 / 加价档位 / 可出价次数（仅出价阶段）
        if screen_type == "board" and phase == "出价阶段":
            self.parser.parse_bid_panel(frame_bgr, self.state)

        self.state.last_updated = now
        return self.state
