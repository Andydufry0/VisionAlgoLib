#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
caliper_measure_open.py — 卡尺亚像素边缘测量

对标算子
  Halcon      : gen_measure_rectangle2 + measure_pos / measure_pairs
  Cognex      : Caliper 工具（投影剖面 → 平滑 → 求导 → 亚像素插值）

参考路线：Halcon 路线（两平台公开原理一致，接口语义按 Halcon 对齐）

公开原理
  1. gen_measure_rectangle2 定义测量区域：中心 (Row, Column)、角度 Phi、
     Length1 = 沿测量方向半长，Length2 = 垂直方向半宽（该方向做平均投影降噪）。
  2. measure_pos 沿测量方向逐像素采样灰度，垂直方向平均成一条剖面，
     高斯平滑（Sigma）后求一阶导数，导数极值处用抛物线拟合得到亚像素位置。

可调参数（全部外部传入，括号内为合法范围与默认值）
  sigma        剖面高斯平滑系数        (0.4 ~ 20.0,   默认 1.0)
  threshold    边缘强度阈值（导数绝对值）(0.0 ~ 255.0,  默认 10.0)
  transition   边缘极性 all/positive/negative
  select       选择策略 all/first/last
  interpolation 插值方式 bilinear/nearest_neighbor

用法
  python caliper_measure_open.py            # 三层测试 + 性能基准
  python caliper_measure_open.py bench      # 只跑性能
  python caliper_measure_open.py demo       # 只跑一个可视化例子
"""

import sys
import math
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

# ============================== 参数合法范围 ==============================
SIGMA_MIN, SIGMA_MAX, SIGMA_DEFAULT = 0.4, 20.0, 1.0
THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_DEFAULT = 0.0, 255.0, 10.0
TRANSITIONS = ("all", "positive", "negative")
SELECTS = ("all", "first", "last")
INTERPOLATIONS = ("bilinear", "nearest_neighbor")

_EPS = 1e-12


class CaliperError(ValueError):
    """参数或输入非法。"""


# ============================== 内部工具 ==============================
def _check_input(image, length1, length2, sigma, threshold, transition, select, interpolation):
    if image is None:
        raise CaliperError("图像为空 (None)")
    if not isinstance(image, np.ndarray):
        raise CaliperError("图像必须是 numpy 数组")
    if image.ndim != 2:
        raise CaliperError("仅支持单通道灰度图, 当前维度=%d" % image.ndim)
    if image.size == 0:
        raise CaliperError("图像尺寸为 0")
    if length1 <= 0:
        raise CaliperError("length1 必须 > 0, 当前=%s" % length1)
    if length2 < 0:
        raise CaliperError("length2 必须 >= 0, 当前=%s" % length2)
    if not (SIGMA_MIN <= sigma <= SIGMA_MAX):
        raise CaliperError("sigma 超出范围 [%.1f, %.1f], 当前=%s" % (SIGMA_MIN, SIGMA_MAX, sigma))
    if not (THRESHOLD_MIN <= threshold <= THRESHOLD_MAX):
        raise CaliperError("threshold 超出范围 [%.1f, %.1f], 当前=%s"
                           % (THRESHOLD_MIN, THRESHOLD_MAX, threshold))
    if transition not in TRANSITIONS:
        raise CaliperError("transition 非法: %s, 可选 %s" % (transition, TRANSITIONS))
    if select not in SELECTS:
        raise CaliperError("select 非法: %s, 可选 %s" % (select, SELECTS))
    if interpolation not in INTERPOLATIONS:
        raise CaliperError("interpolation 非法: %s, 可选 %s" % (interpolation, INTERPOLATIONS))


def _bilinear(img, rs, cs):
    """向量化双线性采样, 越界按边缘像素钳制。

    注意: 只对采样点做浮点转换。若在调用方把整幅图 astype(float64),
    1080P 每次要拷贝 16MB, 单次即多花 2ms 以上, 是纯浪费。
    """
    h, w = img.shape
    r = np.clip(rs, 0.0, h - 1.001)
    c = np.clip(cs, 0.0, w - 1.001)
    r0 = np.floor(r).astype(np.int32)
    c0 = np.floor(c).astype(np.int32)
    wr = r - r0
    wc = c - c0

    v00 = img[r0, c0].astype(np.float64)
    v01 = img[r0, c0 + 1].astype(np.float64)
    v10 = img[r0 + 1, c0].astype(np.float64)
    v11 = img[r0 + 1, c0 + 1].astype(np.float64)
    return (v00 * (1 - wr) * (1 - wc) + v01 * (1 - wr) * wc
            + v10 * wr * (1 - wc) + v11 * wr * wc)


def _nearest(img, rs, cs):
    h, w = img.shape
    r = np.clip(np.rint(rs), 0, h - 1).astype(np.int32)
    c = np.clip(np.rint(cs), 0, w - 1).astype(np.int32)
    return img[r, c].astype(np.float64)


def _gauss_smooth_1d(x, sigma):
    """一维高斯平滑, 边界反射填充。核半径 3*sigma。"""
    if sigma <= 0:
        return x
    radius = max(1, int(round(3.0 * sigma)))
    k = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(k * k) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    padded = np.pad(x, radius, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def _subpixel_offset(y_prev, y_cur, y_next):
    """抛物线顶点偏移, 返回 [-0.5, 0.5]。分母接近 0 时返回 0。"""
    denom = y_prev - 2.0 * y_cur + y_next
    if abs(denom) < _EPS:
        return 0.0
    delta = 0.5 * (y_prev - y_next) / denom
    if delta > 0.5:
        return 0.5
    if delta < -0.5:
        return -0.5
    return float(delta)


# ============================== 核心算子 ==============================
def measure_pos(image, row, column, phi, length1, length2,
                sigma=SIGMA_DEFAULT, threshold=THRESHOLD_DEFAULT,
                transition="all", select="all", interpolation="bilinear"):
    """
    提取垂直于测量矩形的直边（单边集合）。

    参数
      image          单通道灰度图 (uint8/uint16/float 均可)
      row, column    测量矩形中心（行、列，注意顺序：行在前）
      phi            测量方向弧度（(dRow,dCol)=(sin phi, cos phi)），逆时针为正
      length1        沿测量方向半长（像素，>0）
      length2        垂直方向半宽（像素，>=0，用于平均投影降噪）
      sigma          剖面高斯平滑系数
      threshold      边缘强度阈值（导数绝对值）
      transition     边缘极性：all / positive(暗->亮) / negative(亮->暗)
      select         选择：all / first / last
      interpolation  采样插值方式

    返回 dict
      rows, cols      亚像素边缘坐标（行、列）
      amplitudes      边缘强度
      distances       相邻边缘间距（首条为 0）
      polarity        每条边的极性: +1 暗->亮, -1 亮->暗
      count           边缘数量
      profile         平均后的原始剖面（调试用）
    """
    _check_input(image, length1, length2, sigma, threshold,
                 transition, select, interpolation)

    img = image  # 不做全图 dtype 转换, 只在采样点处转换

    # 测量方向 d 与垂直方向 p
    d_r, d_c = math.sin(phi), math.cos(phi)
    p_r, p_c = math.cos(phi), -math.sin(phi)

    # 剖面采样位置 s ∈ [-length1, length1]（步长 1 像素）
    s = np.arange(-length1, length1 + 1e-9, 1.0)
    if s.size < 3:
        raise CaliperError("length1 过小, 剖面采样点不足 3 个")

    # 垂直方向 t ∈ [-length2, length2]
    if length2 >= 0.5:
        t = np.arange(-length2, length2 + 1e-9, 1.0)
    else:
        t = np.zeros(1)

    s_grid, t_grid = np.meshgrid(s, t, indexing="ij")
    rs = row + s_grid * d_r + t_grid * p_r
    cs = column + s_grid * d_c + t_grid * p_c

    sampler = _bilinear if interpolation == "bilinear" else _nearest
    prof2d = sampler(img, rs, cs).astype(np.float64)
    profile = prof2d.mean(axis=1)          # 垂直方向平均投影

    smooth = _gauss_smooth_1d(profile, sigma)
    deriv = np.gradient(smooth)            # 步长为 1，梯度即导数

    # 极性判定：用带符号导数，避免平台处同时被当作极大和极小
    if transition == "positive":
        cand = deriv
    elif transition == "negative":
        cand = -deriv
    else:
        cand = np.abs(deriv)

    n = cand.size
    rows_out, cols_out, amps, pols = [], [], [], []
    for i in range(1, n - 1):
        if not (cand[i] > threshold):
            continue
        # 严格大于前一点、严格大于等于后一点：平台只取最左一个，防止重复输出
        if cand[i] > cand[i - 1] and cand[i] >= cand[i + 1]:
            delta = _subpixel_offset(cand[i - 1], cand[i], cand[i + 1])
            s_edge = s[i] + delta
            r_edge = row + s_edge * d_r
            c_edge = column + s_edge * d_c
            rows_out.append(r_edge)
            cols_out.append(c_edge)
            amps.append(abs(float(deriv[i])))
            pols.append(1 if deriv[i] >= 0 else -1)

    if not rows_out:
        return {
            "rows": np.zeros(0), "cols": np.zeros(0), "amplitudes": np.zeros(0),
            "distances": np.zeros(0), "polarity": np.zeros(0, dtype=np.int32),
            "count": 0, "profile": profile,
        }

    rows_a = np.asarray(rows_out, dtype=np.float64)
    cols_a = np.asarray(cols_out, dtype=np.float64)
    amps_a = np.asarray(amps, dtype=np.float64)
    pols_a = np.asarray(pols, dtype=np.int32)

    # 边缘按 s 递增顺序采集, 本身已有序, 无需再排序
    if select == "first":
        rows_a, cols_a, amps_a, pols_a = rows_a[:1], cols_a[:1], amps_a[:1], pols_a[:1]
    elif select == "last":
        rows_a, cols_a, amps_a, pols_a = rows_a[-1:], cols_a[-1:], amps_a[-1:], pols_a[-1:]

    dist = np.zeros(rows_a.size, dtype=np.float64)
    if rows_a.size > 1:
        dist[1:] = np.hypot(np.diff(rows_a), np.diff(cols_a))

    return {
        "rows": rows_a, "cols": cols_a, "amplitudes": amps_a,
        "distances": dist, "polarity": pols_a,
        "count": int(rows_a.size), "profile": profile,
    }


def measure_pairs(image, row, column, phi, length1, length2,
                  sigma=SIGMA_DEFAULT, threshold=THRESHOLD_DEFAULT,
                  transition="positive", interpolation="bilinear"):
    """
    提取边缘对（用于宽度测量）。positive 表示"暗->亮 后接 亮->暗"。
    返回 dict: rows1/cols1 前边, rows2/cols2 后边, widths, amplitudes, count
    """
    if transition not in ("positive", "negative"):
        raise CaliperError("measure_pairs 的 transition 只能是 positive/negative")

    r = measure_pos(image, row, column, phi, length1, length2, sigma,
                    threshold, "all", "all", interpolation)
    pol = r["polarity"]
    want_first = 1 if transition == "positive" else -1
    want_second = -want_first

    rows1, cols1, rows2, cols2, amps = [], [], [], [], []
    i = 0
    m = pol.size
    while i < m - 1:
        if pol[i] == want_first and pol[i + 1] == want_second:
            rows1.append(r["rows"][i]); cols1.append(r["cols"][i])
            rows2.append(r["rows"][i + 1]); cols2.append(r["cols"][i + 1])
            amps.append(min(r["amplitudes"][i], r["amplitudes"][i + 1]))
            i += 2
        else:
            i += 1

    rows1 = np.asarray(rows1); cols1 = np.asarray(cols1)
    rows2 = np.asarray(rows2); cols2 = np.asarray(cols2)
    amps = np.asarray(amps)
    widths = np.hypot(rows2 - rows1, cols2 - cols1) if rows1.size else np.zeros(0)

    return {"rows1": rows1, "cols1": cols1, "rows2": rows2, "cols2": cols2,
            "widths": widths, "amplitudes": amps, "count": int(rows1.size)}


# ============================== 合成真值图 ==============================
def render_half_plane(h, w, row0, col0, phi, lo=0.0, hi=255.0):
    """
    以 (row0,col0) 为过点、法向为 (sin phi, cos phi) 的半平面直边,
    按面积覆盖率做抗锯齿渲染。真值边缘精确落在 (row0,col0) 直线上。
    """
    rr, cc = np.mgrid[0:h, 0:w].astype(np.float64)
    dist = (rr - row0) * math.sin(phi) + (cc - col0) * math.cos(phi)
    cover = np.clip(0.5 + dist, 0.0, 1.0)
    return (lo + (hi - lo) * cover).astype(np.uint8)


def render_bar(h, w, row0, col0, phi, half_width, lo=0.0, hi=255.0):
    """渲染一条宽度 2*half_width 的亮条，两条边缘真值在纵向 ±half_width 处。"""
    rr, cc = np.mgrid[0:h, 0:w].astype(np.float64)
    dist = (rr - row0) * math.sin(phi) + (cc - col0) * math.cos(phi)
    cover = np.clip(0.5 + (half_width - np.abs(dist)), 0.0, 1.0)
    return (lo + (hi - lo) * cover).astype(np.uint8)


# ============================== 三层测试 ==============================
def _report(name, ok, detail=""):
    print(("  [PASS] " if ok else "  [FAIL] ") + name + (("  " + detail) if detail else ""))
    return 0 if ok else 1


def test_l1_smoke():
    print("[L1] 接口冒烟")
    fails = 0
    img = render_half_plane(200, 300, 100.0, 150.0, 0.0)

    r = measure_pos(img, 100.0, 140.0, 0.0, 30.0, 5.0)
    fails += _report("正常调用返回有限值", np.all(np.isfinite(r["rows"])) and r["count"] >= 1,
                     "count=%d" % r["count"])

    r2 = measure_pos(img, 100.0, 140.0, 0.0, 30.0, 0.0)
    fails += _report("length2=0 (单线剖面) 可运行", r2["count"] >= 1, "count=%d" % r2["count"])

    p = measure_pairs(img, 100.0, 140.0, 0.0, 30.0, 5.0, transition="positive")
    fails += _report("measure_pairs 可调用", isinstance(p["count"], int), "count=%d" % p["count"])

    for bad in (None, np.zeros((0, 0), np.uint8), np.zeros((10, 10, 3), np.uint8)):
        try:
            measure_pos(bad, 5, 5, 0.0, 10.0, 2.0)
            fails += _report("非法输入应抛异常", False)
        except CaliperError:
            fails += _report("非法输入抛 CaliperError", True)

    for kw in ({"sigma": 0.1}, {"threshold": -1.0}, {"transition": "up"},
               {"select": "middle"}, {"interpolation": "cubic"}):
        args = dict(sigma=SIGMA_DEFAULT, threshold=THRESHOLD_DEFAULT, transition="all",
                    select="all", interpolation="bilinear")
        args.update(kw)
        try:
            measure_pos(img, 100.0, 140.0, 0.0, 30.0, 5.0, **args)
            fails += _report("非法参数 %s 应抛异常" % kw, False)
        except CaliperError:
            fails += _report("非法参数 %s 抛异常" % kw, True)

    try:
        measure_pos(img, 100.0, 140.0, 0.0, 0.0, 5.0)
        fails += _report("length1=0 应抛异常", False)
    except CaliperError:
        fails += _report("length1=0 抛异常", True)
    return fails


def test_l2_params():
    print("[L2] 参数生效")
    fails = 0
    img = render_bar(200, 300, 100.0, 150.0, 0.0, 15.0)

    allr = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=5.0)
    fails += _report("threshold=5 命中 2 条边", allr["count"] == 2, "count=%d" % allr["count"])

    hi = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=200.0)
    fails += _report("threshold 调高到 200 后无边缘", hi["count"] == 0, "count=%d" % hi["count"])

    pos = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=5.0, transition="positive")
    neg = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=5.0, transition="negative")
    fails += _report("transition=positive 只留 1 条", pos["count"] == 1, "count=%d" % pos["count"])
    fails += _report("transition=negative 只留 1 条", neg["count"] == 1, "count=%d" % neg["count"])
    fails += _report("两种极性位置不同",
                     pos["count"] == 1 and neg["count"] == 1
                     and abs(pos["cols"][0] - neg["cols"][0]) > 10.0,
                     "pos=%.2f neg=%.2f" % (pos["cols"][0] if pos["count"] else -1,
                                            neg["cols"][0] if neg["count"] else -1))

    first = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=5.0, select="first")
    last = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=5.0, select="last")
    fails += _report("select=first 取第一条", first["count"] == 1 and first["cols"][0] < 150.0,
                     "col=%.2f" % (first["cols"][0] if first["count"] else -1))
    fails += _report("select=last 取最后一条", last["count"] == 1 and last["cols"][0] > 150.0,
                     "col=%.2f" % (last["cols"][0] if last["count"] else -1))

    amp_low = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=5.0, sigma=0.5)
    amp_high = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=5.0, sigma=5.0)
    fails += _report("sigma 增大后边缘幅值下降",
                     amp_low["count"] > 0 and amp_high["count"] > 0
                     and amp_high["amplitudes"].mean() < amp_low["amplitudes"].mean(),
                     "sigma0.5=%.1f sigma5=%.1f" % (
                         amp_low["amplitudes"].mean() if amp_low["count"] else -1,
                         amp_high["amplitudes"].mean() if amp_high["count"] else -1))

    # length2 增大 -> 平均更多行 -> 幅值/位置应基本稳定（降噪不改变真值）
    l2a = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 0.0, threshold=5.0)
    l2b = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 15.0, threshold=5.0)
    fails += _report("length2 改变不影响边缘位置(容差0.2px)",
                     l2a["count"] == l2b["count"] and
                     np.allclose(l2a["cols"], l2b["cols"], atol=0.2),
                     "L2=0:%.3f L2=15:%.3f" % (l2a["cols"][0], l2b["cols"][0]))

    thr_even = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0,
                           threshold=5.0, interpolation="bilinear")
    thr_near = measure_pos(img, 100.0, 130.0, 0.0, 40.0, 3.0,
                           threshold=5.0, interpolation="nearest_neighbor")
    fails += _report("interpolation 切换后结果仍收敛(容差0.6px)",
                     thr_even["count"] == thr_near["count"] and
                     np.allclose(thr_even["cols"], thr_near["cols"], atol=0.6),
                     "bilinear=%.3f nearest=%.3f" % (thr_even["cols"][0], thr_near["cols"][0]))
    return fails


def test_l3_accuracy():
    print("[L3] 精度与鲁棒")
    fails = 0

    # 1) 轴对齐直边, 真值列 150.0, 卡尺中心偏 10px
    img = render_half_plane(200, 300, 100.0, 150.0, 0.0)
    r = measure_pos(img, 100.0, 140.0, 0.0, 30.0, 5.0, threshold=5.0)
    err = abs(r["cols"][0] - 150.0) if r["count"] else 99.0
    fails += _report("轴对齐直边亚像素误差 < 0.05px", r["count"] == 1 and err < 0.05,
                     "measured=%.4f truth=150.0 err=%.4f" % (r["cols"][0] if r["count"] else -1, err))

    # 2) 亚像素真值 150.37
    img2 = render_half_plane(200, 300, 100.0, 150.37, 0.0)
    r2 = measure_pos(img2, 100.0, 140.0, 0.0, 30.0, 5.0, threshold=5.0)
    err2 = abs(r2["cols"][0] - 150.37) if r2["count"] else 99.0
    fails += _report("亚像素真值 150.37 误差 < 0.05px", r2["count"] == 1 and err2 < 0.05,
                     "measured=%.4f err=%.4f" % (r2["cols"][0] if r2["count"] else -1, err2))

    # 3) 旋转 30° 直边
    phi = math.radians(30.0)
    r0, c0 = 100.0, 150.0
    img3 = render_half_plane(300, 300, r0, c0, phi)
    cr, cc0 = r0 + 12.0 * math.sin(phi), c0 + 12.0 * math.cos(phi)
    r3 = measure_pos(img3, cr, cc0, phi, 25.0, 6.0, threshold=5.0)
    if r3["count"]:
        truth_r = r0 + 0.0
        truth_c = c0 + 0.0
        err3 = math.hypot(r3["rows"][0] - truth_r, r3["cols"][0] - truth_c)
    else:
        err3 = 99.0
    fails += _report("旋转 30° 直边误差 < 0.08px", r3["count"] == 1 and err3 < 0.08,
                     "measured=(%.3f,%.3f) truth=(%.3f,%.3f) err=%.4f"
                     % (r3["rows"][0] if r3["count"] else -1, r3["cols"][0] if r3["count"] else -1,
                        r0, c0, err3))

    # 4) 亮条宽度测量
    img4 = render_bar(200, 300, 100.0, 150.0, 0.0, 15.0)
    p = measure_pairs(img4, 100.0, 130.0, 0.0, 40.0, 3.0, threshold=5.0, transition="positive")
    werr = abs(p["widths"][0] - 30.0) if p["count"] else 99.0
    fails += _report("边缘对宽度 30px 误差 < 0.12px", p["count"] == 1 and werr < 0.12,
                     "measured=%.4f truth=30.0 err=%.4f"
                     % (p["widths"][0] if p["count"] else -1, werr))

    # 5) 噪声鲁棒：加高斯噪声后误差仍可控
    rng = np.random.default_rng(7)
    noisy = np.clip(img.astype(np.float64) + rng.normal(0, 3.0, img.shape), 0, 255).astype(np.uint8)
    r5 = measure_pos(noisy, 100.0, 140.0, 0.0, 30.0, 10.0, sigma=2.0, threshold=5.0)
    err5 = abs(r5["cols"][0] - 150.0) if r5["count"] else 99.0
    fails += _report("噪声(sigma=3)下误差 < 0.15px", r5["count"] == 1 and err5 < 0.15,
                     "measured=%.4f err=%.4f" % (r5["cols"][0] if r5["count"] else -1, err5))

    # 6) 极小 ROI / 全黑图
    black = np.zeros((200, 300), np.uint8)
    rb = measure_pos(black, 100.0, 150.0, 0.0, 20.0, 3.0, threshold=5.0)
    fails += _report("全黑图返回 0 条边而不报错", rb["count"] == 0, "count=%d" % rb["count"])

    white = np.full((200, 300), 255, np.uint8)
    rw = measure_pos(white, 100.0, 150.0, 0.0, 20.0, 3.0, threshold=5.0)
    fails += _report("全白图返回 0 条边而不报错", rw["count"] == 0, "count=%d" % rw["count"])
    return fails


# ============================== 性能基准 ==============================
def bench(runs=10, warmup=2):
    img = render_half_plane(1080, 1920, 540.0, 960.0, math.radians(20.0))
    args = (img, 540.0, 960.0, math.radians(20.0), 60.0, 8.0)
    kw = dict(sigma=1.0, threshold=5.0)

    for _ in range(warmup):
        measure_pos(*args, **kw)

    times = []
    for _ in range(runs):
        t0 = perf_counter()
        measure_pos(*args, **kw)
        times.append((perf_counter() - t0) * 1000.0)
    times = np.asarray(times)
    return {"min": float(times.min()), "avg": float(times.mean()),
            "max": float(times.max()), "runs": runs}


from time import perf_counter  # noqa: E402  (放在末尾避免影响可读性)


def main(argv):
    if cv2 is not None:
        print("环境: python %s / numpy %s / cv2 %s"
              % (sys.version.split()[0], np.__version__, cv2.__version__))
    else:
        print("环境: python %s / numpy %s / cv2 未安装" % (sys.version.split()[0], np.__version__))

    mode = argv[1] if len(argv) > 1 else "all"

    if mode == "demo":
        img = render_bar(240, 400, 120.0, 200.0, math.radians(15.0), 18.0)
        r = measure_pos(img, 120.0, 160.0, math.radians(15.0), 60.0, 6.0, threshold=5.0)
        print("检测到 %d 条边:" % r["count"])
        for i in range(r["count"]):
            print("  #%d (%.3f, %.3f) amp=%.1f polar=%+d"
                  % (i, r["rows"][i], r["cols"][i], r["amplitudes"][i], r["polarity"][i]))
        p = measure_pairs(img, 120.0, 160.0, math.radians(15.0), 60.0, 6.0,
                          threshold=5.0, transition="positive")
        if p["count"]:
            print("边缘对宽度: %.4f px (真值 36.0)" % p["widths"][0])
        return 0

    fails = 0
    if mode in ("all", "test"):
        print("=== 卡尺亚像素边缘测量 | 三层测试 ===")
        fails += test_l1_smoke()
        fails += test_l2_params()
        fails += test_l3_accuracy()
        print("测试结果: %s" % ("全部通过" if fails == 0 else "%d 项失败" % fails))

    if mode in ("all", "bench"):
        print("\n=== 性能基准 ===")
        print("条件: 1080P 灰度 / 测量区域 120x16 px / phi=20° / sigma=1.0 / threshold=5.0")
        print("方法: 预热 2 次 + 连续 10 次")
        b = bench()
        print("结果: min=%.3f ms  avg=%.3f ms  max=%.3f ms"
              % (b["min"], b["avg"], b["max"]))

    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
