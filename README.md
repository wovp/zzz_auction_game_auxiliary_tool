# 绝区零 · 拍卖大亨实时预测器 (ZZZ Auction Predictor)

基于屏幕低频捕获 + OpenCV 12×10 盘面解析 + RapidOCR 线索识别 + 带约束蒙特卡洛模拟的
「拍卖大亨」总价值实时预测工具。

**v0.2 新增：悬浮 HUD 模式** —— 不用双屏，一个置顶、半透明、可鼠标穿透的小窗直接盖在游戏上。

**v0.2.1 同步上游** —— 合并「占格数」分组识别（见第六节）。

**v0.2.2 同步上游** —— 合并多场馆支持（富豪场/新贵场/大众场），并修掉大众场必崩的除零 bug
（见第七节）。

---

## 关于本项目

本仓库是社区版 `zzz-auction-predictor` v0.2.2 的**改造分支**，在原版基础上做了三件事：

1. **修掉三个致命启动问题**（uv 不在 PATH、中文路径导致导入失败、`cv2.imread` 读不了非 ASCII
   路径），详见第三节
2. **新增悬浮 HUD 模式** —— 单屏玩家不用再切窗口，详见第二、五节
3. **修掉上游大众场的除零崩溃**，详见第七节

> ⚠️ **版权说明**
>
> - 原始代码版权归上游作者所有，本仓库仅做兼容性修复与功能扩展，未获得原作者明确授权。
> - `data/templates/`、`data/sprites/` 内的图标素材提取自《绝区零》游戏，版权归米哈游所有，
>   仅用于技术研究与个人学习，请勿用于商业用途。
> - 本项目不含任何游戏内购、自动化操作或作弊功能，仅做屏幕内容识别与概率推算。
> - 如需转载或分发，请自行评估相关风险。

---

## 一、怎么启动

双击 **`启动.bat`** 即可（首次会自动下载依赖，约 1~3 分钟）。

浏览器会自动打开 `http://127.0.0.1:8765`：

1. 顶部选择游戏所在的显示器与捕获间隔（默认 `1.0 秒/帧`）。
2. 点击 **开始持续捕获**。
3. 游戏中正常看盘面即可；**点开一次「已有线索 → 表格」**，工具会自动把
   各品质 / 品类 / 占格数的总件数、总占格数、总价值、平均单价读进来。
4. 新开一局会自动重置状态，也可点右上角 **重置本局**，或在底部手动补充/修正线索。

> 命令行等价写法：
> ```
> .venv\Scripts\python.exe -m zzz_auction.cli
> ```

---

## 二、悬浮 HUD（不用双屏）

双击 **`启动悬浮窗.bat`**。

会出现一个置顶小窗，显示：期望总价值、核心区间、建议出价、稳健止损、已露/未知格数、
12×10 迷你盘面缩略图。

| 热键 | 作用 |
| --- | --- |
| `Ctrl+Alt+O` | 切换鼠标穿透（开启后点击直接落到游戏里） |
| `Ctrl+Alt+H` | 显示 / 隐藏 HUD |
| `Ctrl+Alt+↑` / `↓` | 调整不透明度 |

也可以直接拖标题栏移动，拖右下角边缘缩放。

**注意事项：**

- **游戏要设成「无边框窗口」模式**（不是独占全屏），否则置顶窗口盖不上去。
- 悬浮窗对截屏 API 不可见（`SetWindowDisplayAffinity`），所以不会被自己截进画面、
  污染盘面识别 —— 可以把它放在屏幕任何位置，包括盘面正上方。
- 想调大小：`启动悬浮窗.bat` 里把 `--overlay` 改成
  `--overlay --overlay-size 420x340`。

---

## 三、三个致命的启动问题（已修复）

上游原版在中文 Windows 上会遇到三个独立的问题，任意一个都能让程序起不来：

### 1. `uv` 不在 PATH 里

`start.ps1` 里直接 `& uv run zzz-auction`。uv 装在了 `%USERPROFILE%\.local\bin\uv.exe`，
但这个目录没进 PATH，于是 PowerShell 抛 `CommandNotFoundException`，
被 `$ErrorActionPreference = "Stop"` 捕获 → 打印「启动失败」。

**修法**：新的 `启动.bat` 会自己按常见路径找 uv（`.local\bin`、`.cargo\bin`、
`%LOCALAPPDATA%\Programs\uv`、`%ProgramFiles%\uv`），找不到才提示安装。

### 2. 项目路径含中文 → `ModuleNotFoundError: No module named 'zzz_auction'`

`uv sync` 会把项目以 editable 方式装进 `.venv`，写一个 `.pth` 文件指向 `src` 目录。
这个 `.pth` 是 **UTF-8** 写的，而 Python 3.11 在中文 Windows 上按 **GBK(cp936)** 读它：

```
raw : E:\我的项目\zzz-auction\src     (UTF-8 字节)
读成: E:\鎴戠殑椤圭洰\...\src          (按 cp936 解码 → 路径不存在)
```

结果就是包根本导不进来，`uv run zzz-auction` 直接崩。

**修法**：启动脚本先 `set "PYTHONPATH=%~dp0src"`，再用
`python -m zzz_auction.cli` 启动，彻底绕开 `.pth`；`uv sync` 也加了
`--no-install-project`，不再生成那个坏文件。

### 3. `cv2.imread` 读不了中文路径 → 模板和图鉴全部加载失败

这个更阴险：**不报错，只是静默返回 `None`**。表现是程序能跑，但
`data/templates/` 里 6 个品类图标、`data/sprites/` 里 252 张藏品图标**一个都没加载**，
于是「品类识别」和「完整信息精确匹配」全废，预测精度大打折扣。

**修法**：`vision.py` 里新增 `_imread_unicode()`，改用
`np.fromfile()` + `cv2.imdecode()` 读图，中文路径也正常。
实测修复前后：`templates 0 → 6`，`sprites 0 → 252`。

### 4. 首次装依赖时卡十几分钟

直连 pypi.org 在国内经常龟速。启动脚本默认把
`UV_DEFAULT_INDEX` 指到阿里云镜像（已有配置则不覆盖），34 个包 47 秒装完。

---

## 四、目录结构

```
启动.bat                 普通模式（浏览器控制台）
启动悬浮窗.bat           悬浮 HUD 模式
data/bidking_collectibles.json   355 件藏品数据库
data/templates/          6 大品类图标模板
data/sprites/ + sprites_index.json   藏品图标库（精确匹配用）
src/zzz_auction/catalog.py    藏品加载、过滤、多场馆先验（富豪/新贵/大众）
src/zzz_auction/predictor.py  12×10 紧密排布估算与蒙特卡洛约束求解
src/zzz_auction/vision.py     盘面分割、品质/虚线/图标识别与 OCR 线索解析
src/zzz_auction/capture.py    mss 低频后台截屏
src/zzz_auction/server.py     FastAPI 后端
src/zzz_auction/static/index.html   完整网页控制台
src/zzz_auction/static/hud.html     悬浮 HUD 精简界面
src/zzz_auction/overlay.py    悬浮窗（WebView2 + 原生窗口属性）
src/zzz_auction/winutil.py    置顶 / 透明度 / 鼠标穿透 / 截图排除 / 全局热键
```

## 五、悬浮窗是怎么实现的

和 [akasha-navigator](https://github.com/ColinXHL/akasha-navigator) 同一套思路
（WPF + WebView2），这里用 Python 版的 WebView2 承载：

| 需求 | 手段 |
| --- | --- |
| 无边框 | `frameless=True` + `WS_CAPTION/WS_THICKFRAME` 清除 |
| 始终置顶 | `SetWindowPos(HWND_TOPMOST)` |
| 半透明 | `WS_EX_LAYERED` + `SetLayeredWindowAttributes(LWA_ALPHA)` |
| 鼠标穿透 | `WS_EX_TRANSPARENT` 开关 |
| 不进截图 | `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` |
| 全局热键 | 独立线程 `RegisterHotKey` + `GetMessage` 循环 |
| 拖拽 | 标题栏 `WM_NCLBUTTONDOWN / HTCAPTION` |

**DPI 说明**：pywebview 建窗时的坐标换算在 125%/175% 缩放下会算错
（请求 380×330 实际只得到 475×310），所以窗口尺寸统一在拿到 HWND 之后用
Win32 按「CSS 像素 × devicePixelRatio」重新设定，页面再把自身内容高度回调给后端，
保证任何缩放下都不会裁掉底部。

## 六、上游 v0.2.1 的改动：「占格数」分组

上游 v0.2.1 补上了之前 OCR 完全没读到的一块：「已有线索 → 表格」里的**第三组「占格数」**。
原来只解析「稀有度」和「类型」两组，占格数那一整组数据是丢的。

具体三处改动（都在 `vision.py` 的 `parse_clue_table()` 里）：

1. **新增 `_count_size_icon_cells()`** —— 占格数那一行的图标不是文字，是 1/2/4/6/9/12 个
   白色小方块组成的迷你网格。这个函数用连通域分析数白点个数，再吸附到合法档位：

   ```python
   mask = (crop > 175)                          # 白点阈值
   n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
   dot_count = sum(1 for i in range(1, n) if 5 <= stats[i, cv2.CC_STAT_AREA] <= 65)
   return min((1,2,4,6,9,12), key=lambda v: abs(v - dot_count))
   ```

2. **分区判断重写** —— 原来只有 `in_rarity` / `in_type` 两个布尔判断，
   现在改成收集所有「在行上方」的标题，取 y 最大的那个作为归属分区：

   ```python
   sections = [(y, name) for y, name in ((rarity_y,"rarity"), (type_y,"type"), (size_y,"size"))
               if y is not None and row_y > y]
   section = max(sections, key=lambda x: x[0])[1]
   ```

3. **品类图标匹配放宽** —— 表格里的品类图标实际约 38px，比盘面上的 28px 模板大，
   所以裁剪区从 `32×32` 扩到 `44×48`，缩放档位从 `(0.75, 0.85, 1.0)` 改成
   `(0.85, 1.0, 1.15, 1.3)`，匹配阈值 `0.55 → 0.62`。

配套的前端改动：`by_cell_size` 从「只显示均价」变成显示 `件数 / 格数 / 总价 / 均价` 全套。

**验证情况**：`_count_size_icon_cells` 已用合成图逐个验证
1 / 2 / 4 / 6 / 9 / 12 格，全部识别正确，空白图标返回 `None`。

> ⚠️ 注意：`predictor.py` 没有跟着改，`by_cell_size` 里的 `count` / `total_cells` /
> `total_value` 目前只用于界面展示，**没有参与蒙特卡洛求解**（只有 `avg_value` 用于重要性加权）。
> 也就是说占格数线索现在能让界面更准，但不会改变预测数字。想让求解器也用上得另外改。

## 七、上游 v0.2.2 的改动：多场馆 + 一个必崩的 bug

### 1. 三个场馆

上游把「新贵场」硬编码的先验拆成了 `VENUE_PROFILES`，并新增 `value_decay_alpha`：

| 场馆 | C | B | A | S | Z | alpha |
| --- | --- | --- | --- | --- | --- | --- |
| 富豪场 `fuhao` | 0.32 | 0.32 | 0.23 | 0.105 | 0.025 | 1.00 |
| 新贵场 `xingui` | 0.44 | 0.36 | 0.16 | 0.035 | 0.005 | 0.65 |
| 大众场 `dazhong` | 0.62 | 0.28 | 0.09 | 0.01 | **0.0** | 0.65 |

新增的 `value_decay_alpha` 是同品质内部的**反向价值衰减**：

```python
val_factor = 1.0 / ((max(1000, item.value) / 100000.0) ** alpha)
```

意思是「同一品质里，越贵的藏品越稀有」。品质层面的总量仍然严格等于 `tier_probs`，
所以这个参数只改变**品质内部**的分布。

**实测影响**（同一盘面，1500 次模拟）：

| 场馆 | 期望总价值 | 相对新贵场 |
| --- | --- | --- |
| 富豪场 | 4,143,383 | +15.7% |
| 新贵场 | 3,581,599 | — |
| 大众场 | 3,341,509 | −6.7% |

> ⚠️ **重要**：新贵场的品质参数和旧版**一模一样**，但因为多了 `alpha=0.65` 的价值衰减，
> 预测值比旧版**低 7.5%**。如果发现更新后数字普遍偏保守，就是这个参数造成的。
> 它是作者的先验假设、没有数据验证，需要调整可直接改 `VENUE_PROFILES[...]["value_decay_alpha"]`。
> 设成 `0.0` 即退回旧版行为。

默认场馆是 **富豪场**（`DEFAULT_VENUE = "fuhao"`），不是原来的新贵场。切换方式：
控制台左上角下拉框，或者点悬浮 HUD 顶栏的金色场次标签循环切换。

### 2. 大众场会直接崩溃（已修复）

这是上游 v0.2.2 最严重的问题，实测必现：

```
ValueError: Probabilities contain NaN
  predictor.py:139  idx = int(self.rng.choice(n, p=p))
```

**成因链条**：

1. 大众场把 Z 级概率设成 `0.0` → `_tier_norm[5] = 0` → 47 件 Z 级藏品的权重**全是 0**
2. 12 格的藏品只有 S 级和 Z 级才有（C/B/A 都是 1/2/4/6/9 格）
3. 一旦 S 级线索饱和被排除，`free_pool` 里 12 格就**只剩权重为 0 的 Z 级**
4. 采样时 `p = probs * mask` 全是 0 → `p /= p.sum()` 就是 `0/0` → NaN
5. numpy 的 `rng.choice` 拒绝 NaN 概率 → 抛异常

**后果**：`predict()` 抛异常，`/api/clue` 直接 500，连续捕获时预测永久失败。

**修法（两层）**：

- `predictor.py`：`_sample_to_fill_cells()` 的 `target_count` 分支补上除零保护，
  命中项权重全为 0 时退化为等概率采样（另外两处 `p.sum()` 也一并加了保护）
- `catalog.py`：`_compute_tier_norms()` 给 `tier_probs` 加 `1e-6` 下限，
  语义上「实际抽不到」但数值上不会除零

修完做了压力测试：**60 个随机盘面 × 3 场馆 = 180 次预测，0 次失败**。

## 八、已知限制

- 单次蒙特卡洛 1500 次模拟在纯 Python 循环下约 1.2~2.2 秒，盘面变化后有短暂延迟。
- 识别严重依赖固定的 16:9 界面布局（以 1280×720 为基准等比缩放），
  非 16:9 分辨率或改了 UI 缩放会失准。
- 独占全屏下置顶窗口不可见，必须用无边框窗口模式。
- 「占格数」的白点计数依赖图标亮度（灰度 > 175），如果游戏内 UI 主题变暗可能数不准。
- **场馆要手动选**：OCR 不识别当前是哪个场，选错了预测会整体偏移（富豪 vs 大众差 20%+）。
- `value_decay_alpha` 三个值都是经验值，没有用真实对局数据校准过。
