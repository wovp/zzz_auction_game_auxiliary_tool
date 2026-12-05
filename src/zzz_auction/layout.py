"""屏幕布局常量集中管理。

所有坐标以 1280×720 (16:9) 为基准，实际帧会等比缩放到该分辨率。
修改分辨率或 UI 缩放时，只需改这里。
"""
from __future__ import annotations

import numpy as np

REF_W = 1280
REF_H = 720

# 12×10 盘面网格边界
GRID_X_EDGES = (177.5, 718.5)
GRID_Y_EDGES = (157.5, 609.5)
GRID_XS = np.linspace(GRID_X_EDGES[0], GRID_X_EDGES[1], 13)
GRID_YS = np.linspace(GRID_Y_EDGES[0], GRID_Y_EDGES[1], 11)
BOARD_ROWS = 10
BOARD_COLS = 12

# ROI 区域 (x0, y0, x1, y1)
ROI_TOP_HEADER = (430, 15, 1000, 70)
ROI_REF_ESTIMATE = (250, 70, 650, 160)
ROI_CLUE_TABLE = (700, 155, 1210, 620)
ROI_CLUE_TABS = (700, 105, 1210, 165)
ROI_CLUE_LOG = (710, 100, 1210, 620)
ROI_BOARD_CLUE_TEXT = (870, 150, 1180, 320)
ROI_DEBRIEF_MID = (240, 210, 640, 420)
# 右侧候选线索卡（个人选购 / 珍贵线索拍卖）：3 张卡竖排
ROI_CANDIDATE_CLUES = (770, 150, 1200, 600)
ROI_DEBRIEF_TITLE = (500, 70, 780, 150)      # BID WON / BID LOST（OCR 常读成 IOST）
ROI_DEBRIEF_PROFIT = (370, 385, 465, 415)    # 获拍者收益数值（赢家视角）
ROI_DEBRIEF_PLAYERS = (275, 495, 570, 540)   # 底部 3 位玩家收益，用于非赢家
ROI_DEBRIEF_BADGE = (1000, 175, 1095, 270)   # 右侧竖排 DEBRIEF 字样（兜底判定）

# 出价面板（右侧，1280×720 基准，按实测定标）
ROI_MY_BID = (875, 446, 1245, 486)      # 「我的出价：250,000」
ROI_BID_STEPS = (815, 505, 1245, 545)   # 加价档位：-250,000 / +250,000 / +1,000,000
ROI_BID_COUNT = (900, 598, 1245, 638)   # 「可出价次数：5」

# 线索表格列边界（OCR token 的 x 坐标）
CLUE_COL_BOUNDARIES = (760, 860, 975, 1095)

# 品类图标模板/占格图标的 x 区间
CLUE_ICON_X = (704, 752)
SIZE_ICON_X = (708, 750)
