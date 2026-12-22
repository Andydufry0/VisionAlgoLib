---
name: VisionAlgoLib-Py
description: 工业 2D 视觉算子开发（Python 全流程验证 → C++ 交付）。用于 Google Gemini 网页版等只有 Python + OpenCV 的环境：算子一律先用 Python 编写、运行、改错、profile、优化、跑三层测试与暴力测试，全部达标并通过门禁后，才按映射表转成 C++ 交付。当用户提出定位、匹配、测量、缺陷、Blob、卡尺、边缘等工业算子需求，或要求在 AI 沙箱里直接跑通并优化视觉算法时调用。
---

# VisionAlgoLib-Py｜工业 2D 视觉算子（Python 全流程 → C++ 交付）

> 本 skill 是 `VisionAlgoLib`（C++ 版）的 Python 变体，用于 **Google Gemini 网页版**这类自带 Python + OpenCV、**没有 C++ 编译环境**的地方。

## 0. 核心原则：一切验证在 Python 里完成

这个环境只有 Python，所以**写代码、改代码、跑测试、profile、优化、回归，全部在 Python 里做**，反复迭代到彻底没问题；**达标之后**才做一次 C++ 翻译（§8）。C++ 阶段的职责只有「忠实翻译 + 交叉验证」，不再承担算法探索与性能试错。

```
┌────────────── 阶段一：Python（本环境，可无限次迭代）──────────────┐
│ ① 环境探针                                                      │
│ ② 写算子  →  ③ L1/L2/L3 测试  →  ④ profile  →  ⑤ 优化          │
│                    ↑__________________________|                 │
│                    └── 没达标就回到 ②/③/⑤ 继续改（本环境内完成）  │
│ ⑥ 暴力测试（fuzz/极值/反复调用）  ⑦ 稳定性  ⑧ 冻结参数与基准     │
└───────────────────── 门禁 G1~G7 全过 ─────────────────────────┘
                              ↓  只此一次
┌────────────── 阶段二：C++（翻译 + 本地验证）─────────────────────┐
│ ⑨ 按映射表逐函数翻译   ⑩ 本地编译   ⑪ 与 Python 逐值比对   ⑫ 性能对照 │
└──────────────────────────────────────────────────────────────────┘
```

**三条红线**：

1. **Python 没跑通，不许输出 C++ 代码。** 那等于把未验证的算法翻译成更难调试的语言。
2. **不许把测试或优化推到 C++ 阶段。** 本环境没有编译器，推过去就等于没做。
3. **不许为了「早点给 C++」而跳过 ⑥⑦。** 门禁是硬条件，不是建议。

## 0.1 门禁清单（G1~G7，全过才准转 C++）

| 编号 | 条件 | 判据 |
|---|---|---|
| **G1** | 三层测试全绿 | L1/L2/L3 合计 FAIL = 0 |
| **G2** | 精度达标 | A 档 ≤0.1 px（默认）／B 档 0.1~0.5 px；跌破 C 档 ≤1 px 一律不通过 |
| **G3** | 性能达标 | 满足 §5.3 可达性判据（相对 cv2 内置 ≤3×、相对朴素循环 ≥20×） |
| **G4** | 暴力测试通过 | fuzz ≥3000 组：0 崩溃、0 返回 nan、0 契约外异常 |
| **G5** | 无内存增长 | 预热后连续调用 ≥1 万次，`tracemalloc` 增长 < 1 MB |
| **G6** | 稳定性通过 | 连续运行 3 分钟，输出零漂移（位数级一致） |
| **G7** | 已冻结 | 参数默认值/合法区间、合成图生成公式、`(输入, 期望输出)` 基准对，全部写成常量 |

任一项不过：**停在阶段一继续改**，并在回复里说明卡在哪一条、还差多少。

## 1. 目标与判定

工业算子的判定标准与 C++ 版完全一致，只是实现语言不同：

| 维度 | 要求 |
|---|---|
| 精度 | A 档 ≤0.1 px（默认够用）、B 档 0.1~0.5 px、C 档 ≤1 px（硬底线） |
| 速度 | 进产线节拍；Python 阶段用「与 cv2 内置算子同量级」作可达性判据（§5.3） |
| 稳定性 | 重复调用 σ≈0、无漂移、无内存增长 |
| 鲁棒性 | 极端参数/尺寸不崩溃，异常契约明确 |

**速度优先**：能达标就不额外优化，不为了「更好看」的数字牺牲可读性。

## 2. Gemini 沙箱环境约定

先跑一次环境探针，后面的所有口径都基于它的输出：

```python
import sys, cv2, numpy as np
print("python", sys.version.split()[0])
print("cv2", cv2.__version__, "numpy", np.__version__)
print("threads", cv2.getNumThreads(), "cpus", __import__("os").cpu_count())
print("opencl", cv2.ocl.haveOpenCL(), "opencl_use", cv2.ocl.useOpenCL())

cv2.setNumThreads(min(4, (__import__("os").cpu_count() or 2)))
print("threads after set:", cv2.getNumThreads())
```

**必须遵守的沙箱约束**：

| 约束 | 做法 |
|---|---|
| 无持久文件系统 | 全部用合成图 + 代码内数据；不要依赖 `cv2.imread` 读不存在的文件 |
| 可能装不了包 | 只用预装的 `cv2` / `numpy`；**不要** `import scipy`、`skimage`、`matplotlib` |
| 无法交互 | 结果用文本表格 + 数值输出，不用 `cv2.imshow` / `plt.show()` |
| 单次回复长度有限 | 代码分段给出（算子主体、测试、性能三块），不要一次贴 2000 行 |
| 无 C++ 编译器 | 阶段二产出的 C++ 代码是**交付物**，不能在此环境编译，需在 §8.4 注明验证方式 |
| 每次会话可能重开 | 关键数字与结论写进回复正文，不要只留在变量里 |

**`cv2.setNumThreads` 的真实作用范围**（易误解）：

- 只影响 OpenCV 内置函数（`remap`、`matchTemplate`、`Sobel`、`filter2D`…）；
- **不影响 numpy 运算**（`np.dot` / 广播靠 MKL/OpenBLAS 自己的线程，由 `OMP_NUM_THREADS` 控制）；
- 因此报性能必须同时给：线程数（回读值）+ 是否含 numpy 主导段。

## 3. 阶段一：Python 实现

### 3.1 先定数据契约

```python
# —— 与 OpenCV / Halcon 一致的约定，写死在函数签名上 ——
# 图像:  np.ndarray, dtype=uint8, shape=(H, W), 单通道灰度
# 坐标:  (row, col) 整数坐标 = 像素中心；像素 (r,c) 覆盖 [c-0.5, c+0.5) × [r-0.5, r+0.5)
# 角度:  弧度制，0 = 列方向(+x)，顺时针为正（与 Halcon phi 一致）
# 实参:  float64；中间计算 float64；输出像素图再转 uint8/float32
```

**坐标约定是最容易错的一条**：合成真值图若按 `[c, c+1)` 理解，真值会整体偏 0.5 px，症状是「宽度精确、单边齐偏 0.5 px」。

### 3.2 向量化纪律（本 skill 最重要的一条）

实测基线（Python 3.12 + cv2 5.1.0 + 4 线程，1080P）：

| 任务 | 向量化 | 朴素 Python 循环 | 差距 |
|---|---|---|---|
| 卡尺边缘对（521 点剖面） | **0.065 ms** | 2.218 ms | **34×** |
| 1080P 局部极大（逐像素 8 邻域） | **4.14 ms** | 271.96 ms | **66×** |

**结论：Python 版唯一不可接受的就是「逐像素 Python 循环」。** 1080P 全图逐像素循环 ≈ 0.27 秒/次，产线完全不可用；向量化后与 C++ 同一量级。

必须遵守：

1. **禁止** `for r in range(H): for c in range(W):` 遍历图像。一次都不行。
2. **禁止** `np.vectorize`（本质仍是 Python 循环，通常只快 2~3 倍，仍不够）；用真正的数组运算或 cv2 内置函数。
3. 优先顺序：`cv2 内置函数` > `numpy 数组运算/广播` > `np.einsum/矩阵化` > ~~`np.vectorize`~~ > ~~Python 循环~~。
4. 一维剖面（卡尺）用 `cv2.remap` 一次性采样整条带，再 `mean(axis=1)`，**不要**逐点双线性。
5. 邻域比较（NMS、局部极值）用 `cv2.dilate` / `cv2.erode` 代替 8 邻域手写比较。
6. 抛物线亚像素用数组公式一次性算完（10 万点 0.37 ms）。
7. 列表推导只在「次数 ≤ 数千」时使用（例如候选目标去重），不可用于像素级。

### 3.3 dtype 与精度陷阱

| 陷阱 | 现象 | 正确做法 |
|---|---|---|
| `uint8` 相减溢出 | `np.uint8(10) - np.uint8(20) == 246` | 先 `astype(np.float32)` 再运算 |
| cv2 的 map 类型 | `remap` 传 `float64` 报错或慢 | `map1/map2` 必须 `np.float32` |
| 整数除法 | `/` 得 float，`//` 截断 | 索引用 `int()` 显式转换，不用 `//` 猜 |
| 隐式拷贝 | `img[:, ::-1]`、转置、切片后不连续 | 传给 cv2 前 `np.ascontiguousarray` |
| 累加顺序 | float32 累加 1e6 项误差累积 | 用 `float64` 累加，最后再转 |
| 空数组 | `np.mean([])` 产生 nan + 警告 | 先判 `size == 0` 再算 |

### 3.4 性能陷阱（除循环外）

- `img[r][c]` 触发两次索引和一次临时对象，`img[r, c]` 快 2~3 倍 —— 但在向量化代码里根本不该出现标量索引。
- 函数内反复 `img.shape` 不是问题，反复创建大临时数组才是：1080P float32 = 8 MB，链式运算容易瞬间吃掉几百 MB。
- `cv2.GaussianBlur` 对 1D 数组不友好，一维平滑用 `np.convolve(prof, kernel, mode="same")`（10 万点约 0.2 ms）。
- 频繁 `np.concatenate` / `np.append` 是 O(n²)，改用预分配 + 切片写入。

## 4. 三层测试（Python 版）

结构与 C++ 版一致，但写法有 Python 特点：用断言函数累计 PASS/FAIL，不依赖 pytest（沙箱可能没有）。

```python
PASS = FAIL = 0
def check(name, ok, detail=""):
    global PASS, FAIL
    if ok: PASS += 1; print(f"[PASS] {name} {detail}")
    else:  FAIL += 1; print(f"[FAIL] {name} {detail}")

def near(a, b, tol): return abs(a - b) <= tol
```

| 层 | 测什么 | Python 写法要点 |
|---|---|---|
| **L1 接口** | 空图、非灰度、dtype 错、参数越界 | 用 `pytest.raises` 的替代：`try/except` 断言异常类型 |
| **L2 参数** | 每个参数双向生效 | 改一个参数、其余固定，断言输出必须**变化**（防「参数被忽略」） |
| **L3 精度** | 合成真值 + 等价变换 | 真值用解析式生成（半平面/矩形/圆），断言亚像素误差 |

**L2 的关键**：只测「参数改了不报错」是无效测试。必须断言输出**发生了变化**，且变化方向正确。

**L3 的等价变换**：同一几何关系的两条独立实现路径（如直接采样 vs `remap`）结果必须逐点一致，容差 `1e-9`（浮点）或完全相等（布尔/整型）。

## 5. 性能测量

### 5.1 计时骨架

```python
import time
def bench(fn, warm=3, n=15):
    for _ in range(warm): fn()          # 必须预热：首次调用含缓存/内存分配
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return ts[0], ts[len(ts)//2], ts[-1]   # min / median / max
```

**必须报中位数**，不能报单次。Python 的 GC 与调度抖动大，`min` 偏乐观、`max` 偏悲观。

### 5.2 三同原则

同图、同参、同机同线程。改任何一项都要重新报数。

### 5.3 Python 的可达性判据

Python 里没有「4.9 ms 算达标」这种绝对标准（机器差异太大）。用**相对判据**：

| 判据 | 门槛 |
|---|---|
| 与 cv2 内置同类算子同量级 | 目标算子耗时 ≤ 同规模 cv2 内置算子（如 `matchTemplate`、`remap`、`filter2D`）的 **3 倍** |
| 相对朴素循环的加速比 | ≥ **20×**（实测向量化通常 30~70×，达不到说明还有循环残留） |
| 绝对节拍 | 若已知产线节拍 T，则单次 ≤ T 的 20% |

示例（1080P 实测）：卡尺向量化 0.065 ms，`cv2.remap` 本身约 0.03 ms → 2.2 倍，**达标**。

## 6. 优化纪律

### 6.1 先 profile

```python
import cProfile, pstats, io
pr = cProfile.Profile(); pr.enable(); op(...); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumtime").print_stats(12)
print(s.getvalue())
```

先看时间花在哪个函数，**不要凭直觉改**。Python 里最常见的真相是「90% 时间在某个 numpy 临时数组或隐藏循环里」。

### 6.2 白名单（可放心用）

| 手段 | 收益 | 前提 |
|---|---|---|
| cv2 内置替代手写 | 10~100× | 语义等价，必须做等价性比对 |
| 广播替代循环 | 20~70× | 中间数组大小可控 |
| `cv2.remap` 一次采整条带 | 30× | 采样点坐标矩阵一次建好可复用 |
| `cv2.dilate/erode` 做邻域 | 60× | 结构元与邻域形状一致 |
| 预分配 + 切片写入 | 2~5× | 输出尺寸已知 |
| `np.float32` 而非 float64 | 1.5~2× | 精度仍达标（先验证再切换） |
| 结果缓存（同输入复用） | ∞ | 只对固定模板/固定 ROI 有效 |

### 6.3 黑名单（禁止）

1. 降采样冒充精度（测量类）；
2. 跳像素 / 隔行隔列；
3. 丢低分候选；
4. 整像素结果冒充亚像素；
5. **逐像素 Python 循环**（本 skill 新增的首要黑名单）；
6. 用 `np.vectorize` 冒充向量化。

唯一例外：模板匹配的**多尺度粗定位**是正规机制（见 §6.4），但必须逐级回验精度。

### 6.4 模板匹配的多尺度

与 C++ 版一致：金字塔是**默认开启**的标准机制，不是可选项。

```python
# 粗层只出候选，原图细化，位姿必须回验
# 层数判定: 最粗层模板短边 >= 32 px, 最多 4 层
def auto_levels(th, tw):
    lv = 0
    while lv < 4 and min(th, tw) / (2 ** (lv + 1)) >= 32:
        lv += 1
    return lv
```

硬要求：粗层只缩范围；粗层无解必须**回退全图**（宁可慢不漏检）；细化后与单尺度结果差 ≤0.05 px。

## 7. 暴力测试（Python 版）

Python 崩溃方式与 C++ 不同：C++ 是访问违例，Python 是**抛异常 / 返回 nan / 静默给错结果**。因此契约要更明确：

**契约**：要么返回正确结果，要么抛 `ValueError`（参数非法）/ `TypeError`（类型错误）；**不允许**返回 nan、不允许静默截断。

```python
import numpy as np
rng = np.random.default_rng(20241222)
ok = rejected = bad = 0
for _ in range(3000):
    h, w = rng.integers(1, 201), rng.integers(1, 201)
    img = rng.integers(0, 256, (h, w), dtype=np.uint8)
    if rng.integers(0, 4) == 0:
        img[:] = rng.integers(0, 256)          # 常数图（零方差）
    try:
        out = op(img, **random_params(rng))
        if out is None or (isinstance(out, float) and not np.isfinite(out)): bad += 1
        else: ok += 1
    except (ValueError, TypeError):
        rejected += 1
```

必测项：

| 类别 | 内容 | 判据 |
|---|---|---|
| 尺寸极值 | 1×1、1×N、N×1、模板=图像、模板>图像、空数组 | 不崩，不返回 nan |
| 内容极值 | 全黑、全白、饱和、常数模板（零方差） | 零方差要拒绝或给确定值 |
| 参数极值 | 上下界、越界、0、负、`np.nan`、`np.inf` | 抛 `ValueError` 或正确返回 |
| 反复调用 | ≥1 万次 | 内存不增长（`tracemalloc` 对比首尾）、结果不变 |
| 稳定性 | 连续调用 3 分钟 | 输出零漂移 |

```python
import tracemalloc
tracemalloc.start()
for _ in range(2000): op(img)            # 预热
snap0 = tracemalloc.take_snapshot()
for _ in range(10000): op(img)
snap1 = tracemalloc.take_snapshot()
growth = sum(s.size_diff for s in snap1.compare_to(snap0, "filename"))
check("内存无增长", growth < 1_000_000, f"{growth/1024:.1f} KB")   # < 1 MB
```

## 8. 阶段二：转 C++

> **进入前提**：§0.1 的 G1~G7 全部通过。任何一项没过，就回阶段一继续改，不要在这里开始写 C++。

### 8.1 转之前必须冻结

转 C++ 前，Python 版必须**全部达标**，并把下面三样固化成常量写进 C++ 测试：

1. **参数集**：每个默认值、每个合法区间；
2. **真值集**：合成图的生成公式与断言阈值；
3. **基准数据**：`(输入, 期望输出)` 对，用于逐值比对。

**没达标就转 C++ = 把 bug 翻译成更难查的语言。**

### 8.2 映射表

| Python / numpy | C++ / OpenCV | 注意 |
|---|---|---|
| `cv2.remap(img, mx, my, INTER_LINEAR)` | `cv::remap(img, out, mx, my, cv::INTER_LINEAR)` | map 必须 `CV_32F` |
| `cv2.matchTemplate` | `cv::matchTemplate` | 不吃 `cv::setNumThreads`，需按行分块并行 |
| `cv2.dilate/erode` | `cv::dilate/erode` | 结构元保持一致 |
| `cv2.connectedComponentsWithStats` | `cv::connectedComponentsWithStats` | 输出结构体数组，索引 0 是背景 |
| `np.convolve(prof, k, "same")` | `cv::filter2D` 或手写一维卷积 | 边界填充要与 Python 一致 |
| `np.gradient(x)` | 中心差分手写 | 首尾元素处理要与 Python 一致 |
| `np.where(cond, a, b)` | 三元表达式 / `cv::Mat::setTo(mask)` | 关注 NaN 分支 |
| 广播 `a[:, None] * b[None, :]` | 双重循环建坐标矩阵 | 只建一次，别在循环里建 |
| `arr.mean(axis=1)` | `cv::reduce(m, out, 1, REDUCE_AVG)` | 行/列方向别搞反 |
| 切片 `img[r1:r2, c1:c2]` | `img(cv::Rect(c1, r1, w, h))` | **Rect 是 (x,y,w,h)，顺序与 numpy 相反** |
| `float64` 中间量 | `double` | 别降成 float 导致精度倒退 |
| `np.ascontiguousarray` | `.clone()` / `isContinuous()` 检查 | 跨行指针访问必须连续 |

### 8.3 精度对齐

| 项 | Python | C++ | 处理 |
|---|---|---|---|
| 累加精度 | float64 默认 | 手写可能用 float | C++ 累加用 `double`，最后转 |
| 亚像素拟合 | float64 | float32 也可能够 | 容差 ≤1e-3 px 可接受 |
| 布尔掩码 | bool 数组 | `CV_8U` 0/255 或 0/1 | **约定成 0/1**，比对时统一 |
| 排序稳定性 | `np.argsort` 默认 quicksort | `std::sort` 不稳定 | 同分必须补位置 tie-break，否则顺序会跳 |

### 8.4 交叉验证（不可省）

C++ 版本写完，必须做「同图同参逐值比对」：

| 输出类型 | 容差 | 说明 |
|---|---|---|
| 坐标 / 尺寸（px） | **≤1e-3** | 亚像素结果 |
| 分数 / 灰度 | ≤1e-5 | 浮点归一化 |
| 计数 / 索引 | **完全相等** | 整型 |
| 布尔掩码 | **完全相等** | 逐像素 |
| 位姿角（rad） | ≤1e-4 | |

任一超差都要查：多半是边界填充、累加顺序、或 Rect 的 (x,y,w,h) 与 (row,col) 搞混。

**在 Gemini 里无法编译 C++**：把上面的比对逻辑写成 Python 参考实现 + C++ 测试代码骨架一起交付，并明确写「C++ 侧需在本地编译后运行此比对，容差见上表」。

### 8.5 性能预期

| 场景 | C++ 相对 Python | 说明 |
|---|---|---|
| 已充分向量化（cv2 内置 + 数组运算） | **1~3×** | Python 的瓶颈本来就在 cv2 内部，C++ 拿不到多少额外收益 |
| 含大量小数组运算 / 标量逻辑 | 3~10× | C++ 免掉解释器开销 |
| 残存 Python 循环（不该有） | 30~100× | 说明 Python 版还没优化到位，应先回阶段一 |

**这条很重要**：如果 Python 版已经向量化到 0.065 ms，C++ 版只可能到 0.05 ms 量级，不要期待 10 倍提升。转 C++ 的目的是**部署**（无 Python 依赖、可直接集成到 C#/MFC），不是再快十倍。

## 9. 交付物模板

阶段一（Python）交付：

```
1. 环境探针输出（python/cv2/numpy 版本、线程数、OpenCL）
2. 算子说明（对标哪个 Halcon/VisionPro 函数、参数表含默认值与区间）
3. 完整代码（单文件可运行：算子 + L1/L2/L3 + bench + fuzz）
4. 测试结果（PASS/FAIL 计数、失败明细）
5. 性能表（min/median/max，线程数，预热次数，相对 cv2 基准的倍数）
6. 暴力测试结果（fuzz 组数、异常分类、内存增长）
7. 已知边界（§10 三段式）
```

阶段二（C++）交付：在上面基础上增加

```
8. C++ 源码（与 Python 一一对应，函数名与参数名保持一致，便于比对）
9. Python↔C++ 交叉验证表（逐值、容差、结论）
10. 性能对照（同机同图同参，注明线程口径差异）
```

## 10. 「能不能用」三段式

回答必须分段，禁止一句话结论：

| 段 | 判据 |
|---|---|
| **能直接用** | 精度/速度/稳定性/暴力测试全达标，且不依赖额外前提 |
| **有条件可用** | 达标但依赖工况前提（角度由机构保证、模板尺寸固定、搜索范围由业务给定） |
| **不能用** | 实测不达标，给数字 + 替代方案 |

每句都要指到数据或明确写「未验证」。把「没验过」写成「已通过」是红线；把「已验证达标」写成「未验证」同样有害。

## 11. 反推与回写

本 skill 与 C++ 版一样，是**用算子磨出来的**。每完成一轮（Python 实现 + 转 C++），必须回写：

| 类型 | 写入位置 |
|---|---|
| 新增禁忌/手法 | §6.2 / §6.3 |
| 实测性能基线 | §12 表格 |
| 踩过的坑（含现象与修法） | 对应章节 + §12 的「坑表」 |
| Python↔C++ 映射遗漏 | §8.2 |

**判据**：如果这一轮没有产生任何条款更新，说明要么算子太简单，要么测试不够狠。

## 12. 实测基线（Python 侧）

环境：Python 3.12.13 + cv2 5.1.0 + numpy 2.5.5，`cv2.setNumThreads(4)`，1080P。

| 算子 / 任务 | min | median | max | 备注 |
|---|---|---|---|---|
| 卡尺边缘对（521 点剖面，向量化） | 0.061 | **0.065** | 0.126 ms | 与 C++ 版 0.047 ms 同量级 |
| 卡尺边缘对（朴素循环） | 2.085 | 2.218 | 3.241 ms | **34× 慢，禁止** |
| NCC 1080P 64×64（`cv2.matchTemplate`，单尺度） | 31.36 | **32.71** | 33.96 ms | 未开金字塔；必须加多尺度 |
| 1080P 局部极大（`dilate` 向量化） | 3.34 | **4.14** | 5.69 ms | 替代 8 邻域手写 |
| 1080P 局部极大（双层 Python 循环） | 265.3 | 271.96 | 276.1 ms | **66× 慢，禁止** |
| Blob 连通域（`connectedComponentsWithStats`） | 4.28 | **4.93** | 5.80 ms | 不要手写 flood fill |
| 亚像素抛物线（10 万点，数组公式） | 0.31 | **0.37** | 0.51 ms | 一次性算完 |

> 与 C++ 版的数字**不可直接横向比**：C++ 组是 OpenCV 4.12 + 16 线程，这里是 cv2 5.1 + 4 线程，且 Python 的 `matchTemplate` 尚未加金字塔。

**坑表**

| 坑 | 现象 | 修法 |
|---|---|---|
| 逐像素 Python 循环 | 1080P 一次 272 ms | 换 `dilate`/数组运算，降到 4 ms |
| `uint8` 相减 | 出现 246 之类异常值 | 先 `astype(np.float32)` |
| 合成真值按 `[c, c+1)` | 宽度精确但单边齐偏 0.5 px | 按 `[c-0.5, c+0.5)` |
| `remap` 传 float64 map | 报错或异常慢 | map 用 `np.float32` |
| 不预热就计时 | 首次调用慢 2~5 倍 | 预热 ≥3 次，报中位数 |
| `np.vectorize` 当向量化用 | 只快 2~3 倍 | 用数组运算或 cv2 内置 |
| numpy 切片传给 cv2 | 结果错或崩溃 | `np.ascontiguousarray` |
