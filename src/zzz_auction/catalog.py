from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .models import Collectible

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "bidking_collectibles.json"

# Venue-specific tier-level prior probabilities (sum = 1.0)
# Normalized by item count in each tier so having 121 S-items vs 32 C-items doesn't inflate S/Z frequency.
VENUE_PROFILES: Dict[str, dict] = {
    "fuhao": {
        "id": "fuhao",
        "name": "富豪场",
        "entry_fee": 100000,
        "value_decay_alpha": 1.0,
        "tier_probs": {
            1: 0.32,   # C (绿)
            2: 0.32,   # B (蓝)
            3: 0.23,   # A (紫)
            4: 0.105,  # S (金)
            5: 0.025,  # Z (红)
        },
    },
    "xingui": {
        "id": "xingui",
        "name": "新贵场",
        "entry_fee": 50000,
        "value_decay_alpha": 0.65,
        "tier_probs": {
            1: 0.44,   # C (绿)
            2: 0.36,   # B (蓝)
            3: 0.16,   # A (紫)
            4: 0.035,  # S (金)
            5: 0.005,  # Z (红)
        },
    },
    "dazhong": {
        "id": "dazhong",
        "name": "大众场",
        "entry_fee": 0,
        "value_decay_alpha": 0.65,
        "tier_probs": {
            1: 0.62,   # C (绿)
            2: 0.28,   # B (蓝)
            3: 0.09,   # A (紫)
            4: 0.01,   # S (金)
            5: 0.0,    # Z (红)
        },
    },
}

DEFAULT_VENUE = "fuhao"
DEFAULT_TIER_PROBS: Dict[int, float] = VENUE_PROFILES[DEFAULT_VENUE]["tier_probs"]


class CollectibleCatalog:
    def __init__(
        self,
        data_path: Path = DEFAULT_DATA_PATH,
        quality_weights: Optional[Dict[int, float]] = None,
        venue: str = DEFAULT_VENUE,
    ) -> None:
        self.items: List[Collectible] = []
        self.by_id: Dict[int, Collectible] = {}
        self.venue: str = venue if venue in VENUE_PROFILES else DEFAULT_VENUE
        self.tier_probs: Dict[int, float] = dict(
            quality_weights or VENUE_PROFILES[self.venue]["tier_probs"]
        )
        self.value_decay_alpha: float = float(VENUE_PROFILES[self.venue]["value_decay_alpha"])
        self.entry_fee: int = int(VENUE_PROFILES[self.venue].get("entry_fee", 0))
        self._tier_norm: Dict[int, float] = {}
        self._load(data_path)
        self._compute_tier_norms()

    def set_venue(self, venue: str) -> None:
        if venue not in VENUE_PROFILES:
            raise ValueError(f"Unknown venue: {venue}")
        self.venue = venue
        self.tier_probs = dict(VENUE_PROFILES[venue]["tier_probs"])
        self.value_decay_alpha = float(VENUE_PROFILES[venue]["value_decay_alpha"])
        self.entry_fee = int(VENUE_PROFILES[venue].get("entry_fee", 0))
        self._compute_tier_norms()

    def _raw_item_factor(self, item: Collectible) -> float:
        size_factor = 1.0 / (item.occupied_cells ** 0.35)
        val_factor = 1.0 / ((max(1000, item.value) / 100000.0) ** self.value_decay_alpha)
        return size_factor * val_factor

    def _compute_tier_norms(self) -> None:
        # Normalize so total weight of all items in tier q equals tier_probs[q]
        totals: Dict[int, float] = {}
        for it in self.items:
            totals[it.quality] = totals.get(it.quality, 0.0) + self._raw_item_factor(it)
        # 大众场把 Z 级设成 0.0，若原样保留会让整档权重恒为 0：
        # 一旦某尺寸（如 12 格）只剩该档物品可填，采样时 p.sum()==0 会 0/0 变 NaN。
        # 这里给一个极小下限，语义上仍然「实际抽不到」，但数值上不会除零。
        self._tier_norm = {
            q: max(1e-6, self.tier_probs.get(q, 0.1)) / max(1e-9, tot)
            for q, tot in totals.items()
        }

    def _load(self, data_path: Path) -> None:
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                # 只用必要字段：name_key/icon*/shape_icon/category_icon 等字段从未被程序读取
                shape_size = raw["shape_size"]
                item = Collectible(
                    item_id=int(raw["item_id"]),
                    name=str(raw["name"]).strip(),
                    value=int(raw["value"]),
                    quality=int(raw["quality"]),
                    category_id=int(raw["category_id"]),
                    category_name=str(raw["category_name"]).strip(),
                    shape_id=int(raw["shape_id"]),
                    rows=int(shape_size[0]),
                    cols=int(shape_size[1]),
                    occupied_cells=int(raw["occupied_cells"]),
                )
                self.items.append(item)
                self.by_id[item.item_id] = item

    def filter_candidates(
        self,
        quality: Optional[int] = None,
        category_id: Optional[int] = None,
        shape: Optional[Tuple[int, int]] = None,
        allowed_shapes: Optional[List[Tuple[int, int]]] = None,
        occupied_cells: Optional[int] = None,
    ) -> List[Collectible]:
        out: List[Collectible] = []
        allowed_set = set(allowed_shapes) if allowed_shapes is not None else None
        for it in self.items:
            if quality is not None and it.quality != quality:
                continue
            if category_id is not None and it.category_id != category_id:
                continue
            if shape is not None and (it.rows, it.cols) != shape:
                continue
            if allowed_set is not None and (it.rows, it.cols) not in allowed_set:
                continue
            if occupied_cells is not None and it.occupied_cells != occupied_cells:
                continue
            out.append(it)
        return out

    def item_weight(self, item: Collectible) -> float:
        # Tier-normalized weight with within-tier inverse-value decay
        return self._tier_norm.get(item.quality, 0.01) * self._raw_item_factor(item)

    @property
    def all_shapes(self) -> List[Tuple[int, int]]:
        return sorted({(it.rows, it.cols) for it in self.items})
