from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

QUALITY_LABELS: Dict[int, str] = {
    1: "C",
    2: "B",
    3: "A",
    4: "S",
    5: "Z",
}

LABEL_TO_QUALITY: Dict[str, int] = {v: k for k, v in QUALITY_LABELS.items()}

CATEGORY_NAMES: Dict[int, str] = {
    1: "战术装备",
    2: "工业物资",
    3: "珠宝饰品",
    4: "音像文件",
    5: "收藏纪念",
    6: "日用服饰",
}

NAME_TO_CATEGORY: Dict[str, int] = {v: k for k, v in CATEGORY_NAMES.items()}

# 游戏线索里品类常用简写（"文件类藏品"而不是"音像文件类藏品"），OCR 也常漏字。
# 顺序无关，匹配时按长度倒序，保证长名优先。
CATEGORY_ALIASES: Dict[str, int] = {
    "战术装备": 1, "战术": 1, "装备": 1,
    "工业物资": 2, "工业": 2, "物资": 2,
    "珠宝饰品": 3, "珠宝": 3, "饰品": 3,
    "音像文件": 4, "音像": 4, "文件": 4,
    "收藏纪念": 5, "收藏": 5, "纪念": 5,
    "日用服饰": 6, "日用": 6, "服饰": 6,
}


class Collectible(BaseModel):
    item_id: int
    name: str
    value: int
    quality: int  # 1=C, 2=B, 3=A, 4=S, 5=Z
    category_id: int  # 1..6
    category_name: str
    shape_id: int
    rows: int  # shape_size[0]
    cols: int  # shape_size[1]
    occupied_cells: int


class BoardItem(BaseModel):
    """A revealed item or partial single-cell reveal on the 12x10 board."""
    r0: int
    c0: int
    r1: int  # inclusive
    c1: int  # inclusive
    has_outline: bool = True  # False for dashed single-cell partial reveals
    quality: Optional[int] = None  # 1..5 or None if grey/unknown
    category_id: Optional[int] = None  # 1..6 or None if no icon
    is_full_info: bool = False  # True if actual sprite is shown (not solid color + category icon)
    exact_item_id: Optional[int] = None
    # 未揭示块（白色/浅色虚线区域，通常是提前竞拍导致盲盒未完全公开）：
    # 占格但内容未知，不应猜品质，也不该按场馆先验估值。
    unrevealed: bool = False
    # 颜色分类得到的品质（未被子图精确匹配覆盖前的原始值），
    # 用于对照真值自动校准「颜色 → 品质」映射。
    color_quality: Optional[int] = None

    @property
    def rows(self) -> int:
        return self.r1 - self.r0 + 1

    @property
    def cols(self) -> int:
        return self.c1 - self.c0 + 1

    @property
    def cells(self) -> int:
        return self.rows * self.cols


class StatRow(BaseModel):
    count: Optional[int] = None
    total_value: Optional[int] = None
    avg_value: Optional[float] = None
    total_cells: Optional[int] = None


class AggregateClues(BaseModel):
    by_quality: Dict[int, StatRow] = Field(default_factory=dict)
    by_category: Dict[int, StatRow] = Field(default_factory=dict)
    by_cell_size: Dict[int, StatRow] = Field(default_factory=dict)
    total_items: Optional[int] = None
    highest_quality: Optional[int] = None
    highest_quality_cells: Optional[int] = None
    exhausted_qualities: List[int] = Field(default_factory=list)
    exhausted_categories: List[int] = Field(default_factory=list)
    ref_min: Optional[int] = None
    ref_max: Optional[int] = None
    raw_texts: List[str] = Field(default_factory=list)
    # 手动录入标记：形如 "quality:4:count"，OCR 不再覆盖这些字段
    manual_keys: List[str] = Field(default_factory=list)

    @staticmethod
    def field_key(kind: str, key: Any, field: str) -> str:
        return f"{kind}:{key}:{field}"


class CandidateClue(BaseModel):
    """一张候选线索卡（个人选购 / 珍贵线索竞拍）。"""
    slot: int  # 0..2 卡片位置
    desc: str  # 原始描述，如「随机显示2件藏品的品质」
    reveal_count: int = 0  # 展示几件
    kinds: List[str] = Field(default_factory=list)  # quality/category/outline/value/shape
    quality_tier: Optional[int] = None  # 线索品级 1..5（卡面角标）
    price: Optional[int] = None  # 竞拍价/购买价
    # 推荐
    worth: Optional[float] = None  # 信息价值估计（万）
    score: float = 0.0  # 0..100 综合推荐分
    verdict: str = ""  # 强烈推荐/推荐/一般/不值/价格未知
    reason: str = ""
    max_bid: Optional[int] = None  # 竞拍时最多出到这个价


class MatchState(BaseModel):
    in_auction: bool = False
    screen_type: str = "idle"  # idle, board, clue_table, clue_log, debrief
    round_num: int = 0
    phase: str = ""
    board_items: List[BoardItem] = Field(default_factory=list)
    clues: AggregateClues = Field(default_factory=AggregateClues)
    candidate_clues: List[CandidateClue] = Field(default_factory=list)  # 当前候选线索卡
    # 经济参数：入场费由场馆决定，其余两项由用户从游戏页面录入
    clue_cost_spent: int = 0  # 本局已花线索费（个人选购 + 珍贵线索拍卖）
    current_bid: int = 0  # 当前最终拍卖的最高价，0 表示尚未出价/未知
    bid_steps: List[int] = Field(default_factory=list)  # 加价档位（-25万/+25万/+100万）
    bid_count: Optional[int] = None  # 剩余可出价次数
    # 线索读取提示：需要玩家打开线索栏时亮起，读取完成后变为「已更新」
    clue_hint: str = ""
    clue_hint_kind: str = ""  # "need" = 等你打开线索栏；"done" = 已读取
    clue_hint_at: float = 0.0
    debrief: Optional[dict] = None  # 结算页自动解析结果
    last_updated: float = 0.0


class ItemEstimate(BaseModel):
    r0: int
    c0: int
    r1: int
    c1: int
    has_outline: bool
    quality: Optional[int]
    category_id: Optional[int]
    candidate_count: int
    min_value: int
    max_value: int
    mean_value: float
    sample_names: List[str] = Field(default_factory=list)


class HistogramBin(BaseModel):
    low: int
    high: int
    prob: float


class PredictionResult(BaseModel):
    expected_total: float
    median_total: float
    p10: float
    p25: float
    p75: float
    p90: float
    known_expected: float
    known_min: int
    known_max: int
    unknown_expected: float
    estimated_total_cells: float
    revealed_cells: int
    unknown_cells: float
    # 旧字段保留兼容，语义改为「扣成本后的决策价」
    recommended_bid_safe: int  # 保守价：P10 - 成本
    recommended_bid_fair: int  # 保本价：P50 - 成本（期望净收益=0）
    simulations: int
    effective_sample_size: float
    # 净收益决策
    entry_fee: int = 0
    clue_cost: int = 0
    total_cost: int = 0  # 入场费 + 线索费
    breakeven_price: int = 0  # 期望价值 - 成本，成交价低于此才赚钱
    safe_bid: int = 0  # P10 - 成本，赢家诅咒修正后的保守上限
    current_bid: int = 0
    profit_if_win_now: float = 0.0  # 以当前价成交的期望净收益
    profit_prob_now: float = 0.0  # 当前价成交仍有正收益的概率
    should_bid: bool = False  # 保守价是否仍为正
    verdict: str = ""  # 出价建议：可出价 / 谨慎 / 放弃
    item_estimates: List[ItemEstimate] = Field(default_factory=list)
    histogram: List[HistogramBin] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)
