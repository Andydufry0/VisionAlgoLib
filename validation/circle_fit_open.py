#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
circle_fit_open.py — 亚像素圆拟合

对标算子
  Halcon      : fit_circle_contour_xld(Contours, Algorithm, MaxNumPoints, MaxClosureDist,
                                        ClippingEndPoints, Iterations, ClippingFactor,
                                        Row, Column, Radius, StartPhi, EndPhi, PointOrder)
  Cognex      : Circle Fit / Caliper 圆周多点拟合

参考路线：Halcon 路线

公开原理
  algebraic : Kasa/Pratt 代数最小二乘，把 x²+y²+Dx+Ey+F=0 线性化求解，一次闭式解，快但
              对离群点敏感、对小弧段偏差大。
  geometric : 在代数解基础上做 Levenberg-Marquardt/Gauss-Newton 迭代，最小化
              Σ(dist_i - R)²（真实几何距离），精度最高，是工业首选。
  ahuber    : 几何拟合 + Huber 权函数迭代重加权，抑制中等离群点。
  atukey    : 几何拟合 + Tukey biweight，强抑制离群点（更激进，可能欠拟合）。

可调参数（全部外部传入）
  algorithm      algebraic / geometric / ahuber / atukey   (默认 geometric)
  max_num_points 最多使用点数, <=0 表示全部                  (默认 0)
  iterations     迭代次数                                   (1 ~ 200, 默认 50)
  clipping_factor Huber/Tukey 的阈值倍数                     (1.0 ~ 10.0, 默认 2.0)

用法
  python circle_fit_open.py           # 三层测试 + 性能基准
  python circle_fit_open.py bench     # 只跑性能
  python circle_fit_open.py demo      # 一个可视化例子
"""

import sys
import math
import numpy as np
from time import perf_counter

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

ALGORITHMS = ("algebraic", "geometric", "ahuber", "atukey")
ITER_MIN, ITER_MAX, ITER_DEFAULT = 1, 200, 50
CLIP_MIN, CLIP_MAX, CLIP_DEFAULT = 1.0, 10.0, 2.0


class CircleFitError(ValueError):
    """参数或输入非法。"""


# ============================== 输入校验 ==============================
def _check_points(rows, cols):
    if rows is None or cols is None:
        raise CircleFitError("点集为空 (None)")
    rows = np.asarray(rows, dtype=np.float64).ravel()
    cols = np.asarray(cols, dtype=np.float64).ravel()
    if rows.size != cols.size:
        raise CircleFitError("rows 与 cols 长度不一致: %d vs %d" % (rows.size, cols.size))
    if rows.size < 3:
        raise CircleFitError("至少需要 3 个点才能拟合圆, 当前=%d" % rows.size)
    if not np.all(np.isfinite(rows)) or not np.all(np.isfinite(cols)):
        raise CircleFitError("点集中包含 NaN/Inf")
    return rows, cols


def _check_params(algorithm, iterations, clipping_factor):
    if algorithm not in ALGORITHMS:
        raise CircleFitError("algorithm 非法: %s, 可选 %s" % (algorithm, ALGORITHMS))
    if not (ITER_MIN <= iterations <= ITER_MAX):
        raise CircleFitError("iterations 超出范围 [%d, %d], 当前=%s"
                             % (ITER_MIN, ITER_MAX, iterations))
    if not (CLIP_MIN <= clipping_factor <= CLIP_MAX):
        raise CircleFitError("clipping_factor 超出范围 [%.1f, %.1f], 当前=%s"
                             % (CLIP_MIN, CLIP_MAX, clipping_factor))


# ============================== 拟合核心 ==============================
def _kasa(x, y):
    """代数解: 最小化 Σ(x²+y² + D x + E y + F)², x=col, y=row。"""
    a = np.column_stack((x, y, np.ones_like(x)))
    b = -(x * x + y * y)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    d, e, f = sol
    cx = -d * 0.5
    cy = -e * 0.5
    r2 = cx * cx + cy * cy - f
    if r2 <= 0:
        return None
    return cx, cy, math.sqrt(r2)


def _lmeds_init(x, y, trials=64, seed=0):
    """
    最小中值残差初值 (LMedS)。代数解一旦被强离群点拉飞, 后续加权也救不回来,
    所以稳健算法先用「随机 3 点解 + 中值残差最小」挑一个干净初值。
    """
    n = x.size
    if n < 4:
        return None
    rng = np.random.default_rng(seed)
    best = None
    best_med = float("inf")
    for _ in range(trials):
        idx = rng.choice(n, 3, replace=False)
        c = _kasa(x[idx], y[idx])
        if c is None:
            continue
        cx, cy, r = c
        if not (np.isfinite(cx) and np.isfinite(cy) and r > 0):
            continue
        med = float(np.median(np.abs(np.hypot(x - cx, y - cy) - r)))
        if med < best_med:
            best_med = med
            best = (cx, cy, r)
    return best


def _geometric(x, y, cx, cy, r, iterations, weights=None):
    """Gauss-Newton 迭代最小化 Σ w_i (dist_i - R)²。"""
    for _ in range(int(iterations)):
        dx = x - cx
        dy = y - cy
        dist = np.hypot(dx, dy)
        dist[dist < 1e-12] = 1e-12
        res = dist - r

        if weights is not None:
            # 加权法方程: (JᵀWJ) Δ = -JᵀW r
            jac = np.column_stack((-dx / dist, -dy / dist, -np.ones_like(dist)))
            jw = jac * weights[:, None]
            normal = jac.T @ jw
            rhs = -(jw.T @ res)
        else:
            jac = np.column_stack((-dx / dist, -dy / dist, -np.ones_like(dist)))
            normal = jac.T @ jac
            rhs = -(jac.T @ res)

        try:
            delta = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            break

        cx += delta[0]
        cy += delta[1]
        r += delta[2]
        if abs(delta[0]) < 1e-10 and abs(delta[1]) < 1e-10 and abs(delta[2]) < 1e-10:
            break

    return cx, cy, r


def _weights(x, y, cx, cy, r, kind, clipping_factor):
    res = np.abs(np.hypot(x - cx, y - cy) - r)
    s = 1.4826 * np.median(res) + 1e-12      # 稳健标准差估计 (MAD)
    c = clipping_factor * s
    if kind == "ahuber":
        # Huber: |u|<=1 权重 1, 否则 c/|u|
        u = res / c
        w = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
    elif kind == "atukey":
        u = res / c
        w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        w = np.maximum(w, 1e-6)
    else:
        w = np.ones_like(res)
    return w


def fit_circle_contour_xld(rows, cols, algorithm="geometric", max_num_points=0,
                           iterations=ITER_DEFAULT, clipping_factor=CLIP_DEFAULT):
    """
    亚像素圆拟合。

    参数
      rows, cols      轮廓点坐标（行、列；行在前）
      algorithm       algebraic / geometric / ahuber / atukey
      max_num_points  最多使用点数, <=0 用全部
      iterations      几何迭代次数
      clipping_factor 稳健权函数阈值倍数

    返回 dict
      row, column     圆心（行、列）
      radius          半径
      rms             残差均方根（像素）
      max_error       最大残差
      start_phi       起始角（弧度, 相对圆心, x=col 轴起算）
      end_phi         结束角
      point_order     正向/反向
      used_points     实际参与拟合点数
      algorithm       实际使用的算法
    """
    _check_params(algorithm, iterations, clipping_factor)
    rows, cols = _check_points(rows, cols)

    if max_num_points and max_num_points > 0 and rows.size > max_num_points:
        idx = np.linspace(0, rows.size - 1, int(max_num_points)).astype(np.int32)
        rows, cols = rows[idx], cols[idx]

    x = cols
    y = rows

    # 退化检测: 近共线点集无法唯一确定圆, 必须显式报错而不是返回巨大半径。
    # 用 2x2 协方差特征值判夹角, 比 SVD 快一个量级。
    centred = np.column_stack((x - x.mean(), y - y.mean()))
    cov = centred.T @ centred
    ev = np.linalg.eigvalsh(cov)
    if ev[1] <= 0 or ev[0] / ev[1] < 1e-12:
        raise CircleFitError("点集近共线, 无法拟合圆 (eig_ratio=%.3e)"
                             % (ev[0] / ev[1] if ev[1] > 0 else 0.0))

    kasa = _kasa(x, y)
    if kasa is None:
        # 退化情形（近共线）：用包围盒估初值
        cx = float((x.min() + x.max()) * 0.5)
        cy = float((y.min() + y.max()) * 0.5)
        r = float(max(x.max() - x.min(), y.max() - y.min()) * 0.5)
        if r <= 0:
            raise CircleFitError("点集退化, 无法拟合圆")
    else:
        cx, cy, r = kasa

    if algorithm == "algebraic":
        pass
    elif algorithm == "geometric":
        cx, cy, r = _geometric(x, y, cx, cy, r, iterations)
    else:
        # 稳健: 先 LMedS 取干净初值, 再用 Huber/Tukey 权函数逐步收紧
        cand = _lmeds_init(x, y)
        if cand is not None:
            cx, cy, r = cand
        cx, cy, r = _geometric(x, y, cx, cy, r, max(1, iterations // 3))
        for _ in range(4):
            w = _weights(x, y, cx, cy, r, algorithm, clipping_factor)
            cx, cy, r = _geometric(x, y, cx, cy, r, max(1, iterations // 4), w)

    res = np.hypot(x - cx, y - cy) - r
    rms = float(np.sqrt(np.mean(res * res)))
    max_err = float(np.max(np.abs(res)))

    ang = np.arctan2(y - cy, x - cx)
    diffs = np.diff(np.unwrap(ang))
    order = "positive" if float(np.sum(diffs)) >= 0 else "negative"

    return {
        "row": float(cy), "column": float(cx), "radius": float(abs(r)),
        "rms": rms, "max_error": max_err,
        "start_phi": float(ang[0]), "end_phi": float(ang[-1]),
        "point_order": order, "used_points": int(rows.size),
        "algorithm": algorithm,
    }


# ============================== 亚像素点提取（配套工具）==============================
def extract_subpixel_arc_points(image, row_c, col_c, radius_min, radius_max,
                               angle_start=0.0, angle_extent=2.0 * math.pi,
                               num_points=360, level=127.5, radial_step=0.2):
    """
    由粗定位圆心，沿各角度做径向搜索，取灰度穿越 level 的亚像素点。
    用于给 fit_circle_contour_xld 提供工业级输入（替代 HALCON 的 edges_sub_pix）。
    """
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise CircleFitError("图像非法：需要非空单通道灰度图")
    if radius_min <= 0 or radius_max <= radius_min:
        raise CircleFitError("半径范围非法: [%s, %s]" % (radius_min, radius_max))
    if num_points < 3:
        raise CircleFitError("num_points 至少为 3")

    img = image
    h, w = img.shape
    ang = angle_start + np.linspace(0.0, angle_extent, int(num_points), endpoint=False)
    radii = np.arange(radius_min, radius_max + 1e-9, radial_step)

    rs = row_c + radii[None, :] * np.sin(ang)[:, None]
    cs = col_c + radii[None, :] * np.cos(ang)[:, None]

    # 采样: 优先用 cv2.remap (SIMD 双线性), 比手写 numpy 双线性快数倍
    if cv2 is not None:
        vals = cv2.remap(img, cs.astype(np.float32), rs.astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                         ).astype(np.float64)
    else:
        h, w = img.shape
        r = np.clip(rs, 0.0, h - 1.001)
        c = np.clip(cs, 0.0, w - 1.001)
        r0 = np.floor(r).astype(np.int32)
        c0 = np.floor(c).astype(np.int32)
        wr = r - r0
        wc = c - c0
        vals = (img[r0, c0].astype(np.float64) * (1 - wr) * (1 - wc)
                + img[r0, c0 + 1].astype(np.float64) * (1 - wr) * wc
                + img[r0 + 1, c0].astype(np.float64) * wr * (1 - wc)
                + img[r0 + 1, c0 + 1].astype(np.float64) * wr * wc)

    # 向量化求首次穿越: 逐角度判断方向, 再整体取首个满足位置
    going_up = vals[:, 0] < level
    mask = np.where(going_up[:, None], vals >= level, vals <= level)
    has = mask.any(axis=1)
    k = np.argmax(mask, axis=1)
    valid = has & (k > 0)

    if not np.any(valid):
        raise CircleFitError("未找到穿越给定灰度值的边缘点")

    rows_i = np.nonzero(valid)[0]
    kk = k[rows_i]
    v0 = vals[rows_i, kk - 1]
    v1 = vals[rows_i, kk]
    denom = v1 - v0
    t = np.where(np.abs(denom) > 1e-12, (level - v0) / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    rad = radii[kk - 1] + t * (radii[kk] - radii[kk - 1])

    out_r = row_c + rad * np.sin(ang[rows_i])
    out_c = col_c + rad * np.cos(ang[rows_i])
    return out_r, out_c


# ============================== 合成真值图 ==============================
def render_disk(h, w, row_c, col_c, radius, inner=255.0, outer=0.0):
    """抗锯齿实心圆盘，真值边缘精确在 radius 处。"""
    rr, cc = np.mgrid[0:h, 0:w].astype(np.float64)
    dist = np.hypot(rr - row_c, cc - col_c)
    cover = np.clip(0.5 + (radius - dist), 0.0, 1.0)
    return (outer + (inner - outer) * cover).astype(np.uint8)


# ============================== 三层测试 ==============================
def _report(name, ok, detail=""):
    print(("  [PASS] " if ok else "  [FAIL] ") + name + (("  " + detail) if detail else ""))
    return 0 if ok else 1


def _circle_points(row_c, col_c, r, n=360, noise=0.0, seed=1):
    """生成圆上点, 返回 (rows, cols)。"""
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    y = row_c + r * np.sin(ang)
    x = col_c + r * np.cos(ang)
    if noise > 0:
        rng = np.random.default_rng(seed)
        x = x + rng.normal(0, noise, n)
        y = y + rng.normal(0, noise, n)
    return y, x


def test_l1_smoke():
    print("[L1] 接口冒烟")
    fails = 0
    rows, cols = _circle_points(300.0, 400.0, 80.0)

    for algo in ALGORITHMS:
        r = fit_circle_contour_xld(rows, cols, algorithm=algo)
        fails += _report("algorithm=%s 可调用且结果有限" % algo,
                         all(np.isfinite(r[k]) for k in ("row", "column", "radius", "rms")),
                         "center=(%.3f,%.3f) R=%.3f rms=%.4f"
                         % (r["row"], r["column"], r["radius"], r["rms"]))

    r = fit_circle_contour_xld(rows, cols, max_num_points=50)
    fails += _report("max_num_points=50 生效", r["used_points"] == 50,
                     "used=%d" % r["used_points"])

    for bad in ((None, None), ([], []), ([1, 2], [1, 2]),
                ([1, 2, 3], [1, 2]), ([0, np.nan, 5], [0, 1, 2])):
        try:
            fit_circle_contour_xld(bad[0], bad[1])
            fails += _report("非法点集应抛异常 %s" % (bad,), False)
        except CircleFitError:
            fails += _report("非法点集抛异常", True)

    for kw in ({"algorithm": "kasa"}, {"iterations": 0}, {"iterations": 999},
               {"clipping_factor": 0.1}, {"clipping_factor": 99.0}):
        try:
            fit_circle_contour_xld(rows, cols, **kw)
            fails += _report("非法参数 %s 应抛异常" % kw, False)
        except CircleFitError:
            fails += _report("非法参数 %s 抛异常" % kw, True)
    return fails


def test_l2_params():
    print("[L2] 参数生效")
    fails = 0

    # 1) 点数减少 -> rms 变化（噪声图上点数越少 rms 越小）
    rows, cols = _circle_points(300.0, 400.0, 80.0, n=720, noise=0.3, seed=3)
    a = fit_circle_contour_xld(rows, cols, max_num_points=0)
    b = fit_circle_contour_xld(rows, cols, max_num_points=60)
    fails += _report("max_num_points 改变参与点数", a["used_points"] == 720 and b["used_points"] == 60,
                     "all=%d sub=%d" % (a["used_points"], b["used_points"]))

    # 2) algebraic vs geometric：几何残差应 <= 代数残差
    ra = fit_circle_contour_xld(rows, cols, algorithm="algebraic")
    rg = fit_circle_contour_xld(rows, cols, algorithm="geometric")
    fails += _report("geometric 残差 <= algebraic", rg["rms"] <= ra["rms"] + 1e-9,
                     "alg=%.6f geo=%.6f" % (ra["rms"], rg["rms"]))

    # 3) 迭代次数增加 -> 继续收敛（残差单调不增）
    r10 = fit_circle_contour_xld(rows, cols, iterations=1)
    r50 = fit_circle_contour_xld(rows, cols, iterations=50)
    fails += _report("iterations 1->50 残差不增", r50["rms"] <= r10["rms"] + 1e-9,
                     "it1=%.6f it50=%.6f" % (r10["rms"], r50["rms"]))

    # 4) 工业常见离群: 5% 轮廓点径向偏 8px（毛刺/反光导致）
    y, x = _circle_points(300.0, 400.0, 80.0, n=360)
    rng = np.random.default_rng(5)
    idx = rng.choice(360, 18, replace=False)
    ang_o = np.arctan2(y[idx] - 300.0, x[idx] - 400.0)
    y2 = y.copy()
    x2 = x.copy()
    y2[idx] += 8.0 * np.sin(ang_o)
    x2[idx] += 8.0 * np.cos(ang_o)

    ra2 = fit_circle_contour_xld(y2, x2, algorithm="algebraic")
    rt2 = fit_circle_contour_xld(y2, x2, algorithm="atukey", clipping_factor=2.0)
    rh2 = fit_circle_contour_xld(y2, x2, algorithm="ahuber", clipping_factor=2.0)
    ea = math.hypot(ra2["row"] - 300.0, ra2["column"] - 400.0)
    et = math.hypot(rt2["row"] - 300.0, rt2["column"] - 400.0)
    eh = math.hypot(rh2["row"] - 300.0, rh2["column"] - 400.0)
    fails += _report("5% 8px 离群: atukey 明显优于 algebraic", et < ea * 0.5 and et < 0.6,
                     "alg=%.3fpx huber=%.3fpx tukey=%.3fpx" % (ea, eh, et))

    # 5) Huber 也应优于纯代数
    fails += _report("5% 8px 离群: ahuber 优于 algebraic", eh < ea,
                     "huber=%.3fpx alg=%.3fpx" % (eh, ea))

    # 6) 极端离群(3 个点偏 50px): 稳健算法仍能拉回
    y3 = np.concatenate([y, np.array([180.0, 420.0, 300.0])])
    x3 = np.concatenate([x, np.array([400.0, 400.0, 250.0])])
    rg3 = fit_circle_contour_xld(y3, x3, algorithm="atukey", clipping_factor=2.0)
    eg3 = math.hypot(rg3["row"] - 300.0, rg3["column"] - 400.0)
    fails += _report("3 个 50px 极端离群: atukey 误差 < 0.5px", eg3 < 0.5,
                     "err=%.4fpx" % eg3)
    return fails


def test_l3_accuracy():
    print("[L3] 精度与鲁棒")
    fails = 0

    # 1) 无噪声理论精度
    rows, cols = _circle_points(300.0, 400.0, 80.0, n=720)
    r = fit_circle_contour_xld(rows, cols, algorithm="geometric")
    ec = math.hypot(r["row"] - 300.0, r["column"] - 400.0)
    er = abs(r["radius"] - 80.0)
    fails += _report("无噪声圆心/半径误差 < 1e-6", ec < 1e-6 and er < 1e-6,
                     "dc=%.2e dR=%.2e" % (ec, er))

    # 2) 从抗锯齿合成图提取亚像素点再拟合（端到端真值）
    truth_r, truth_c, truth_rad = 200.37, 300.61, 80.0
    img = render_disk(420, 620, truth_r, truth_c, truth_rad)
    pr, pc = extract_subpixel_arc_points(img, truth_r, truth_c, 70.0, 90.0, num_points=720)
    rf = fit_circle_contour_xld(pr, pc, algorithm="geometric")
    ec2 = math.hypot(rf["row"] - truth_r, rf["column"] - truth_c)
    er2 = abs(rf["radius"] - truth_rad)
    fails += _report("端到端圆心误差 < 0.03px", ec2 < 0.03,
                     "measured=(%.4f,%.4f) truth=(%.2f,%.2f) err=%.4f"
                     % (rf["row"], rf["column"], truth_r, truth_c, ec2))
    fails += _report("端到端半径误差 < 0.03px", er2 < 0.03,
                     "measured=%.4f truth=%.1f err=%.4f" % (rf["radius"], truth_rad, er2))

    # 3) 部分弧段（1/4 圆）
    pr3, pc3 = extract_subpixel_arc_points(img, truth_r, truth_c, 70.0, 90.0,
                                           angle_start=0.0, angle_extent=math.pi / 2,
                                           num_points=180)
    rf3 = fit_circle_contour_xld(pr3, pc3, algorithm="geometric")
    ec3 = math.hypot(rf3["row"] - truth_r, rf3["column"] - truth_c)
    fails += _report("1/4 圆弧段圆心误差 < 0.1px", ec3 < 0.1,
                     "err=%.4f R=%.4f" % (ec3, rf3["radius"]))

    # 4) 噪声 1.0px 时几何拟合误差
    rng = np.random.default_rng(11)
    rows4, cols4 = _circle_points(300.0, 400.0, 80.0, n=720)
    rows4 = rows4 + rng.normal(0, 1.0, rows4.size)
    cols4 = cols4 + rng.normal(0, 1.0, cols4.size)
    r4 = fit_circle_contour_xld(rows4, cols4, algorithm="geometric")
    ec4 = math.hypot(r4["row"] - 300.0, r4["column"] - 400.0)
    fails += _report("噪声 1px 下圆心误差 < 0.12px", ec4 < 0.12,
                     "err=%.4f (理论 ~%.3f)" % (ec4, 1.0 / math.sqrt(720) * 1.414))

    # 5) 退化：共线点
    try:
        fit_circle_contour_xld(np.arange(20, dtype=np.float64),
                               np.arange(20, dtype=np.float64) * 2.0)
        fails += _report("共线点不应静默返回无效值", False, "未抛异常")
    except (CircleFitError, np.linalg.LinAlgError):
        fails += _report("共线点安全报错", True)

    # 6) 空图提取安全报错
    try:
        extract_subpixel_arc_points(np.zeros((10, 10), np.uint8), 5, 5, 1.0, 3.0)
        fails += _report("无边缘时提取应报错", False)
    except CircleFitError:
        fails += _report("无边缘时提取报错", True)
    return fails


# ============================== 性能基准 ==============================
def bench(runs=10, warmup=2):
    img = render_disk(1080, 1920, 540.37, 960.61, 300.0)
    t_extract, t_fit = [], []
    for _ in range(warmup):
        pr, pc = extract_subpixel_arc_points(img, 540.37, 960.61, 285.0, 315.0, num_points=720)
        fit_circle_contour_xld(pr, pc)
    for _ in range(runs):
        t0 = perf_counter()
        pr, pc = extract_subpixel_arc_points(img, 540.37, 960.61, 285.0, 315.0, num_points=720)
        t_extract.append((perf_counter() - t0) * 1000.0)

        t0 = perf_counter()
        fit_circle_contour_xld(pr, pc)
        t_fit.append((perf_counter() - t0) * 1000.0)

    te = np.asarray(t_extract)
    tf = np.asarray(t_fit)
    return {"extract": (float(te.min()), float(te.mean()), float(te.max())),
            "fit": (float(tf.min()), float(tf.mean()), float(tf.max())),
            "total_avg": float(te.mean() + tf.mean()), "runs": runs}


def main(argv):
    if cv2 is not None:
        print("环境: python %s / numpy %s / cv2 %s"
              % (sys.version.split()[0], np.__version__, cv2.__version__))
    else:
        print("环境: python %s / numpy %s / cv2 未安装" % (sys.version.split()[0], np.__version__))

    mode = argv[1] if len(argv) > 1 else "all"

    if mode == "demo":
        img = render_disk(420, 620, 200.37, 300.61, 80.0)
        pr, pc = extract_subpixel_arc_points(img, 200.0, 300.0, 70.0, 90.0, num_points=720)
        r = fit_circle_contour_xld(pr, pc, algorithm="geometric")
        print("拟合结果: 圆心=(%.4f, %.4f) 半径=%.4f rms=%.5f"
              % (r["row"], r["column"], r["radius"], r["rms"]))
        print("真值    : 圆心=(200.37, 300.61) 半径=80.0")
        return 0

    fails = 0
    if mode in ("all", "test"):
        print("=== 亚像素圆拟合 | 三层测试 ===")
        fails += test_l1_smoke()
        fails += test_l2_params()
        fails += test_l3_accuracy()
        print("测试结果: %s" % ("全部通过" if fails == 0 else "%d 项失败" % fails))

    if mode in ("all", "bench"):
        print("\n=== 性能基准 ===")
        print("条件: 1080P 灰度 / 半径 300px 圆弧 / 720 点 / 径向步长 0.2px")
        print("方法: 预热 2 次 + 连续 10 次")
        b = bench()
        print("点提取: min=%.3f avg=%.3f max=%.3f ms" % b["extract"])
        print("圆拟合: min=%.3f avg=%.3f max=%.3f ms" % b["fit"])
        print("端到端: avg=%.3f ms" % b["total_avg"])

    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
