#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
blob_analysis_open.py — Blob 分析

对标算子
  Halcon      : threshold + connection + select_shape + area_center + smallest_rectangle1
  Cognex      : Blob Analysis 工具（阈值 → 连通域 → 面积/尺寸筛选 → 质心与包围盒）

参考路线：Halcon 路线

公开原理
  1. 阈值分割得到区域（支持亮目标/暗目标两种极性）
  2. 连通域标记（4 邻域或 8 邻域）
  3. 按面积上下限筛选（等价 select_shape 的 area 条件）
  4. 输出每个目标的面积、质心、最小外接正矩形

可调参数（全部外部传入）
  min_gray, max_gray  灰度阈值区间          (0 ~ 255, 默认 100/255)
  polarity            目标极性 light/dark   (默认 light)
  min_area, max_area  面积筛选区间(像素)     (默认 0 / 1e18)
  connectivity        邻域 4 或 8            (默认 8)
  min_width/min_height 包围盒最小边长        (默认 0)

用法
  python blob_analysis_open.py           # 三层测试 + 性能基准
  python blob_analysis_open.py bench     # 只跑性能
  python blob_analysis_open.py demo      # 一个可视化例子
"""

import sys
import math
import numpy as np
from time import perf_counter

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

POLARITIES = ("light", "dark")
CONNECTIVITIES = (4, 8)


class BlobError(ValueError):
    """参数或输入非法。"""


def _validate(image, min_gray, max_gray, polarity, min_area, max_area,
              connectivity, min_width, min_height):
    if image is None:
        raise BlobError("图像为空 (None)")
    if not isinstance(image, np.ndarray):
        raise BlobError("图像必须是 numpy 数组")
    if image.ndim != 2:
        raise BlobError("仅支持单通道灰度图, 当前维度=%d" % image.ndim)
    if image.size == 0:
        raise BlobError("图像尺寸为 0")
    if not (0 <= min_gray <= 255 and 0 <= max_gray <= 255):
        raise BlobError("灰度阈值必须在 [0,255]")
    if min_gray > max_gray:
        raise BlobError("min_gray(%s) 不能大于 max_gray(%s)" % (min_gray, max_gray))
    if polarity not in POLARITIES:
        raise BlobError("polarity 非法: %s, 可选 %s" % (polarity, POLARITIES))
    if connectivity not in CONNECTIVITIES:
        raise BlobError("connectivity 只能是 4 或 8, 当前=%s" % connectivity)
    if min_area < 0:
        raise BlobError("min_area 不能为负")
    if max_area < min_area:
        raise BlobError("max_area 不能小于 min_area")
    if min_width < 0 or min_height < 0:
        raise BlobError("min_width/min_height 不能为负")


def blob_analysis(image, min_gray=100.0, max_gray=255.0, polarity="light",
                  min_area=0.0, max_area=1e18, connectivity=8,
                  min_width=0.0, min_height=0.0):
    """
    Blob 分析主函数。

    返回 dict
      count     目标数量
      areas     每个目标面积（像素）
      rows      每个目标质心行
      cols      每个目标质心列
      row1/col1/row2/col2  每个目标最小外接正矩形（含端点）
      widths/heights       包围盒尺寸
      ok        是否至少命中 min_expected（本函数用于 NG/OK 判定的原始布尔）
      elapsed_ms 本次耗时
    """
    _validate(image, min_gray, max_gray, polarity, min_area, max_area,
              connectivity, min_width, min_height)

    if cv2 is None:
        raise BlobError("需要 opencv(cv2) 才能运行 Blob 分析")

    t0 = perf_counter()

    # 1) 阈值分割: 用 cv2.inRange (SIMD 实现), 比 numpy 布尔运算+astype 快数倍
    mask = cv2.inRange(image, float(min_gray), float(max_gray))
    if polarity == "dark":
        mask = cv2.bitwise_not(mask)

    # 2) 连通域标记
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=int(connectivity), ltype=cv2.CV_32S)

    areas, rows, cols = [], [], []
    r1, c1, r2, c2, ws, hs = [], [], [], [], [], []

    # 3) 面积与包围盒筛选（跳过 label 0 背景）
    for i in range(1, num):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        left = float(stats[i, cv2.CC_STAT_LEFT])
        top = float(stats[i, cv2.CC_STAT_TOP])
        width = float(stats[i, cv2.CC_STAT_WIDTH])
        height = float(stats[i, cv2.CC_STAT_HEIGHT])
        if width < min_width or height < min_height:
            continue

        areas.append(area)
        rows.append(float(centroids[i][1]))
        cols.append(float(centroids[i][0]))
        r1.append(top)
        c1.append(left)
        r2.append(top + height - 1.0)
        c2.append(left + width - 1.0)
        ws.append(width)
        hs.append(height)

    elapsed = (perf_counter() - t0) * 1000.0

    # 按面积降序，工业上通常先看最大的目标
    order = np.argsort(areas)[::-1] if areas else np.array([], dtype=int)
    pick = lambda seq: [seq[i] for i in order]

    return {
        "count": len(areas),
        "areas": np.asarray(pick(areas), dtype=np.float64),
        "rows": np.asarray(pick(rows), dtype=np.float64),
        "cols": np.asarray(pick(cols), dtype=np.float64),
        "row1": np.asarray(pick(r1), dtype=np.float64),
        "col1": np.asarray(pick(c1), dtype=np.float64),
        "row2": np.asarray(pick(r2), dtype=np.float64),
        "col2": np.asarray(pick(c2), dtype=np.float64),
        "widths": np.asarray(pick(ws), dtype=np.float64),
        "heights": np.asarray(pick(hs), dtype=np.float64),
        "ok": len(areas) > 0,
        "elapsed_ms": elapsed,
    }


# ============================== 合成真值图 ==============================
def render_blobs(h, w, blobs):
    """
    blobs: [(top, left, height, width, gray), ...]
    抗锯齿矩形（覆盖率渲染），便于验证面积/质心真值。
    """
    img = np.zeros((h, w), np.uint8)
    rr, cc = np.mgrid[0:h, 0:w].astype(np.float64)
    for (top, left, height, width, gray) in blobs:
        cov = (np.clip(rr - top + 0.5, 0, 1) * np.clip(top + height - rr - 0.5, 0, 1)
               * np.clip(cc - left + 0.5, 0, 1) * np.clip(left + width - cc - 0.5, 0, 1))
        img = np.maximum(img, (gray * cov).astype(np.uint8))
    return img


# ============================== 三层测试 ==============================
def _report(name, ok, detail=""):
    print(("  [PASS] " if ok else "  [FAIL] ") + name + (("  " + detail) if detail else ""))
    return 0 if ok else 1


def test_l1_smoke():
    print("[L1] 接口冒烟")
    fails = 0
    img = render_blobs(200, 300, [(50, 60, 40, 40, 255)])

    r = blob_analysis(img)
    fails += _report("正常调用命中 1 个目标", r["count"] == 1, "count=%d" % r["count"])
    fails += _report("返回字段长度一致",
                     all(len(r[k]) == r["count"] for k in
                         ("areas", "rows", "cols", "row1", "col1", "row2", "col2", "widths", "heights")))

    r2 = blob_analysis(img, polarity="dark")
    fails += _report("polarity=dark 可运行", isinstance(r2["count"], int), "count=%d" % r2["count"])

    for conn in (4, 8):
        rc = blob_analysis(img, connectivity=conn)
        fails += _report("connectivity=%d 可运行" % conn, rc["count"] >= 1, "count=%d" % rc["count"])

    for bad in (None, np.zeros((0, 0), np.uint8), np.zeros((10, 10, 3), np.uint8)):
        try:
            blob_analysis(bad)
            fails += _report("非法图像应抛异常", False)
        except BlobError:
            fails += _report("非法图像抛 BlobError", True)

    for kw in ({"min_gray": -1}, {"max_gray": 300}, {"min_gray": 200, "max_gray": 100},
               {"polarity": "bright"}, {"connectivity": 6}, {"min_area": -1},
               {"min_area": 100, "max_area": 10}, {"min_width": -2}):
        try:
            blob_analysis(img, **kw)
            fails += _report("非法参数 %s 应抛异常" % kw, False)
        except BlobError:
            fails += _report("非法参数 %s 抛异常" % kw, True)
    return fails


def test_l2_params():
    print("[L2] 参数生效")
    fails = 0

    img = render_blobs(240, 400, [
        (30, 40, 30, 30, 255),     # 900
        (120, 100, 40, 40, 255),   # 1600
        (120, 300, 50, 50, 255),   # 2500
    ])

    all_r = blob_analysis(img)
    fails += _report("阈值默认命中 3 个", all_r["count"] == 3, "count=%d" % all_r["count"])
    fails += _report("按面积降序输出",
                     all_r["count"] == 3 and all(all_r["areas"][i] >= all_r["areas"][i + 1]
                                                 for i in range(2)),
                     "areas=%s" % np.round(all_r["areas"], 1))

    # min_area 生效
    r_min = blob_analysis(img, min_area=1000)
    fails += _report("min_area=1000 过滤掉 900 的小目标", r_min["count"] == 2,
                     "count=%d areas=%s" % (r_min["count"], np.round(r_min["areas"], 1)))

    # max_area 生效
    r_max = blob_analysis(img, max_area=2000)
    fails += _report("max_area=2000 只留 2 个", r_max["count"] == 2,
                     "count=%d" % r_max["count"])

    # 灰度阈值生效
    r_thr = blob_analysis(img, min_gray=250)
    fails += _report("min_gray=250 仍命中(目标全 255)", r_thr["count"] == 3, "count=%d" % r_thr["count"])

    img_dark = render_blobs(240, 400, [(30, 40, 30, 30, 255)])
    img_inv = 255 - img_dark
    r_dark = blob_analysis(img_inv, polarity="dark")
    fails += _report("polarity=dark 命中暗目标", r_dark["count"] == 1, "count=%d" % r_dark["count"])

    # connectivity: 对角相连的两块
    diag = np.zeros((60, 60), np.uint8)
    diag[10:20, 10:20] = 255
    diag[20:30, 20:30] = 255
    c8 = blob_analysis(diag, connectivity=8)
    c4 = blob_analysis(diag, connectivity=4)
    fails += _report("对角块: 8 邻域合并为 1", c8["count"] == 1, "count=%d" % c8["count"])
    fails += _report("对角块: 4 邻域分成 2", c4["count"] == 2, "count=%d" % c4["count"])

    # 包围盒尺寸筛选
    r_w = blob_analysis(img, min_width=45)
    fails += _report("min_width=45 只留 50x50 目标", r_w["count"] == 1,
                     "count=%d widths=%s" % (r_w["count"], np.round(r_w["widths"], 1)))
    return fails


def test_l3_accuracy():
    print("[L3] 精度与鲁棒")
    fails = 0

    # 已知真值：三个矩形，抗锯齿渲染，面积/质心/包围盒可精确断言
    specs = [(30, 40, 30, 30, 255), (120, 100, 40, 40, 255), (120, 300, 50, 50, 255)]
    img = render_blobs(240, 400, specs)
    r = blob_analysis(img)

    truths = sorted([(h_ * w_, top + h_ / 2.0 - 0.5, left + w_ / 2.0 - 0.5, top, left,
                      top + h_ - 1, left + w_ - 1)
                     for (top, left, h_, w_, _g) in specs], key=lambda t: -t[0])

    ok_area = True
    ok_center = True
    ok_box = True
    for i, (a, cy, cx, t, l, b, rr_) in enumerate(truths):
        if abs(r["areas"][i] - a) > a * 0.02:
            ok_area = False
        if abs(r["rows"][i] - cy) > 0.6 or abs(r["cols"][i] - cx) > 0.6:
            ok_center = False
        if (abs(r["row1"][i] - t) > 1 or abs(r["col1"][i] - l) > 1
                or abs(r["row2"][i] - b) > 1 or abs(r["col2"][i] - rr_) > 1):
            ok_box = False

    fails += _report("面积误差 < 2%", ok_area, "measured=%s truth=%s"
                     % (np.round(r["areas"], 1), [t[0] for t in truths]))
    fails += _report("质心误差 < 0.6px", ok_center,
                     "measured=%s" % [("%.2f" % r["rows"][i], "%.2f" % r["cols"][i])
                                      for i in range(r["count"])])
    fails += _report("包围盒误差 <= 1px", ok_box,
                     "row1=%s row2=%s" % (np.round(r["row1"], 1), np.round(r["row2"], 1)))

    # 无目标图
    blank = np.zeros((120, 120), np.uint8)
    rb = blob_analysis(blank)
    fails += _report("全黑图 0 个目标且 ok=False", rb["count"] == 0 and rb["ok"] is False,
                     "count=%d" % rb["count"])

    # 单像素噪声点应被 min_area 过滤
    noisy = img.copy()
    noisy[10, 10] = 255
    rn = blob_analysis(noisy, min_area=50)
    fails += _report("噪点被 min_area 过滤", rn["count"] == 3, "count=%d" % rn["count"])

    # 贴边目标（部分出界）不应崩溃
    edge_img = render_blobs(60, 60, [(0, 0, 20, 20, 255)])
    re = blob_analysis(edge_img)
    fails += _report("贴边目标可检出", re["count"] == 1, "count=%d" % re["count"])
    return fails


# ============================== 性能基准 ==============================
def bench(runs=10, warmup=2):
    rng = np.random.default_rng(3)
    img = np.zeros((1080, 1920), np.uint8)
    for _ in range(40):
        t = int(rng.integers(0, 1000))
        l = int(rng.integers(0, 1800))
        img[t:t + int(rng.integers(20, 70)), l:l + int(rng.integers(20, 70))] = 255
    img = cv2.GaussianBlur(img, (3, 3), 0)

    for _ in range(warmup):
        blob_analysis(img)
    times = []
    for _ in range(runs):
        t0 = perf_counter()
        blob_analysis(img)
        times.append((perf_counter() - t0) * 1000.0)
    times = np.asarray(times)
    return {"min": float(times.min()), "avg": float(times.mean()),
            "max": float(times.max()), "runs": runs,
            "count": blob_analysis(img)["count"]}


def main(argv):
    if cv2 is not None:
        print("环境: python %s / numpy %s / cv2 %s"
              % (sys.version.split()[0], np.__version__, cv2.__version__))
    else:
        print("环境: python %s / numpy %s / cv2 未安装" % (sys.version.split()[0], np.__version__))

    mode = argv[1] if len(argv) > 1 else "all"

    if mode == "demo":
        img = render_blobs(240, 400, [(30, 40, 30, 30, 255), (120, 100, 40, 40, 255)])
        r = blob_analysis(img)
        print("命中 %d 个目标:" % r["count"])
        for i in range(r["count"]):
            print("  #%d 面积=%.0f 质心=(%.2f, %.2f) 包围盒=(%.0f,%.0f)-(%.0f,%.0f)"
                  % (i, r["areas"][i], r["rows"][i], r["cols"][i],
                     r["row1"][i], r["col1"][i], r["row2"][i], r["col2"][i]))
        return 0

    fails = 0
    if mode in ("all", "test"):
        print("=== Blob 分析 | 三层测试 ===")
        fails += test_l1_smoke()
        fails += test_l2_params()
        fails += test_l3_accuracy()
        print("测试结果: %s" % ("全部通过" if fails == 0 else "%d 项失败" % fails))

    if mode in ("all", "bench"):
        print("\n=== 性能基准 ===")
        print("条件: 1080P 灰度 / 40 个 20~70px 目标 / 3x3 高斯 / 阈值 100-255 / 8 邻域")
        print("方法: 预热 2 次 + 连续 10 次")
        b = bench()
        print("结果: min=%.3f ms  avg=%.3f ms  max=%.3f ms  (命中 %d 个)"
              % (b["min"], b["avg"], b["max"], b["count"]))

    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
