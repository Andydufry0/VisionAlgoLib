# -*- coding: utf-8 -*-
"""形状模板匹配全量验证：L1/L2/L3 + fuzz(3000) + 内存(1万次) + 稳定性(180s) + bench。

覆盖: crt_shape_model / find_shape_model / free_shape_model
运行: python3 tests/test_shape_model.py [all|test|fuzz|mem|bench|soak]
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_common as H  # noqa: E402

NAMES = ["visionai_crt_shape_model", "visionai_find_shape_model", "visionai_free_shape_model"]

check = H.check
expect_ve = H.expect_ve
mk_img = H.mk_img
mk_item = H.mk_item
mk_region = H.mk_region
run_fuzz = H.run_fuzz
mem_check = H.mem_check
bench = H.bench


# ---------------- 合成素材 ----------------
def make_template(w=64, h=64):
    """非对称二值形状: 竖条 + 横脚 + 右上块 + 中横条 + 缺口 (方向唯一)。"""
    tm = np.zeros((h, w), dtype=np.uint8)
    tm[10:54, 14:24] = 255
    tm[44:54, 14:50] = 255
    tm[12:26, 34:48] = 255
    tm[30:38, 38:50] = 255
    tm[20:30, 14:24] = 0
    return tm


def make_small_template():
    tm = np.zeros((16, 16), dtype=np.uint8)
    tm[3:13, 3:6] = 255
    tm[10:13, 3:11] = 255
    tm[3:7, 9:12] = 255
    return tm


def make_dense_template(w=64, h=64):
    tm = np.zeros((h, w), dtype=np.uint8)
    tm[::8, :] = 255
    tm[:, ::8] = 255
    tm[2::16, 2::16] = 255
    return tm


def rotate_place(tmpl, canvas_h, canvas_w, center_r, center_c, angle):
    """逆映射最近邻采样, 将 tmpl 旋转 angle(弧度, 与算子同约定) 后置于连续坐标 (center_r,center_c)。"""
    th, tw = tmpl.shape
    img = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cy = (th - 1) * 0.5
    cx = (tw - 1) * 0.5
    ca, sa = math.cos(angle), math.sin(angle)
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float64)
    rel_y = yy - center_r
    rel_x = xx - center_c
    sy = ca * rel_y + sa * rel_x + cy
    sx = -sa * rel_y + ca * rel_x + cx
    iy = np.rint(sy).astype(np.int64)
    ix = np.rint(sx).astype(np.int64)
    valid = (iy >= 0) & (iy < th) & (ix >= 0) & (ix < tw)
    img[valid] = tmpl[iy[valid], ix[valid]]
    return img


def crt(op, tmpl, control=None, roi=None):
    bus = {"tmpl": tmpl if isinstance(tmpl, dict) else mk_img(tmpl)}
    if roi is not None:
        bus["roi"] = roi
    return op(bus, control)


def find(op, img, model, control=None, roi=None):
    bus = {"image": img if isinstance(img, dict) else mk_img(img), "model": model}
    if roi is not None:
        bus["roi"] = roi
    return op(bus, control)


# ---------------- L1/L2/L3 ----------------
def test_crt_shape_model(mods):
    print("[visionai_crt_shape_model]")
    op = mods["visionai_crt_shape_model"].visionai_crt_shape_model
    tm = make_template()
    out = crt(op, tm)
    m = out["iconic_out"]["model"]
    c = out["control_out"]
    check("L1 建模成功/句柄 schema", m["schema"] == "visionai.shape_model/1" and
          c["num_levels"] == len(m["levels"]) == 4 and c["tmpl_width"] == 64 and c["tmpl_height"] == 64)
    check("L1 各层点数递减且最细层点数=控制输出", all(
        m["levels"][i]["dy"].size >= m["levels"][i + 1]["dy"].size for i in range(len(m["levels"]) - 1)) and
        c["num_points"] == m["levels"][0]["dy"].size)
    check("L1 默认角度参数", abs(m["angle_start"] + math.pi) < 1e-12 and
          abs(m["angle_extent"] - 2 * math.pi) < 1e-12 and abs(m["angle_step_deg"] - 1.0) < 1e-9)
    check("L1 每度预生成旋转模板", isinstance(m.get("templates"), dict) and
          len(m["templates"]["angles"]) == 361 and
          all(len(tl["iy"]) == 361 for tl in m["templates"]["levels"]))
    check("L1 模板中心坐标", abs(m["center_row"] - 31.5) < 1e-12 and abs(m["center_col"] - 31.5) < 1e-12)
    check("L1 缺 tmpl 抛异常", expect_ve(lambda: op({})))
    check("L1 空图抛异常", expect_ve(lambda: crt(op, np.empty((0, 0), np.uint8))))
    check("L1 uint2 模板抛异常", expect_ve(lambda: crt(op, {"schema": "visionai.image/1", "width": 16, "height": 16,
                                                          "channels": 1, "dtype": "uint2", "data": np.zeros((16, 16), np.uint16)})))
    check("L1 2 通道模板抛异常", expect_ve(lambda: crt(op, {"schema": "visionai.image/1", "width": 16, "height": 16,
                                                          "channels": 2, "dtype": "byte", "data": np.zeros((16, 16, 2), np.uint8)})))
    check("L1 num_levels<0 抛异常", expect_ve(lambda: crt(op, tm, {"num_levels": -1})))
    check("L1 angle_extent<0 抛异常", expect_ve(lambda: crt(op, tm, {"angle_extent": -0.1})))
    check("L1 angle_step<0 抛异常", expect_ve(lambda: crt(op, tm, {"angle_step": -0.1})))
    check("L1 metric 非 use_polarity 抛异常", expect_ve(lambda: crt(op, tm, {"metric": "ignore_polarity"})))
    check("L1 optimization 非法抛异常", expect_ve(lambda: crt(op, tm, {"optimization": "bad"})))
    check("L1 min_contrast 非整数抛异常", expect_ve(lambda: crt(op, tm, {"min_contrast": 1.5})))
    check("L1 min_contrast 越界抛异常", expect_ve(lambda: crt(op, tm, {"min_contrast": 300})))
    check("L1 ROI 为空抛异常", expect_ve(lambda: crt(op, tm, roi=mk_region([]))))
    check("L1 ROI 全零掩码抛异常", expect_ve(lambda: crt(op, tm, roi=mk_region([mk_item(0, 0, np.zeros((20, 20), np.uint8))]))))
    check("L1 ROI 过小(<8x8) 抛异常", expect_ve(lambda: crt(op, tm, roi=mk_region([mk_item(0, 0, np.full((6, 6), 255, np.uint8))]))))
    check("L1 无边缘模板抛异常", expect_ve(lambda: crt(op, np.full((32, 32), 128, np.uint8))))
    # L2 参数
    dense = make_dense_template()
    p_none = crt(op, dense, {"optimization": "none"})["control_out"]["num_points"]
    p_auto = crt(op, dense, {"optimization": "auto"})["control_out"]["num_points"]
    p_low = crt(op, dense, {"optimization": "point_reduction_low"})["control_out"]["num_points"]
    p_med = crt(op, dense, {"optimization": "point_reduction_medium"})["control_out"]["num_points"]
    p_hi = crt(op, dense, {"optimization": "point_reduction_high"})["control_out"]["num_points"]
    check("L2 optimization 控制边缘点上限", p_none > p_auto == p_low > p_med > p_hi,
          "none=%d auto=%d low=%d med=%d high=%d" % (p_none, p_auto, p_low, p_med, p_hi))
    lowc = np.full((32, 32), 100, np.uint8)
    lowc[8:24, 8:24] = 140
    p_lo_thr = crt(op, lowc, {"min_contrast": 20})["control_out"]["num_points"]
    check("L2 min_contrast 门限生效", p_lo_thr > 0 and expect_ve(lambda: crt(op, lowc, {"min_contrast": 200})))
    m_0 = crt(op, tm, {"min_contrast": 0})["iconic_out"]["model"]
    check("L2 min_contrast<=0 回退默认 40", m_0["min_contrast"] == 40)
    m_s1 = crt(op, tm, {"angle_step": 1e-6})["iconic_out"]["model"]
    m_s2 = crt(op, tm, {"angle_step": 1.0})["iconic_out"]["model"]
    m_s3 = crt(op, tm, {"angle_step": math.radians(3.0)})["iconic_out"]["model"]
    check("L2 angle_step 截断到 [0.1°,30°] 且生效",
          abs(m_s1["angle_step_deg"] - 0.1) < 1e-9 and abs(m_s2["angle_step_deg"] - 30.0) < 1e-9 and
          abs(m_s3["angle_step_deg"] - 3.0) < 1e-9)
    m_a = crt(op, tm, {"angle_start": float("nan"), "angle_extent": 0.0})["iconic_out"]["model"]
    check("L2 NaN 起始角/0 范围回退默认", abs(m_a["angle_start"] + math.pi) < 1e-12 and
          abs(m_a["angle_extent"] - 2 * math.pi) < 1e-12)
    m_a2 = crt(op, tm, {"angle_start": 0.25, "angle_extent": 0.5})["iconic_out"]["model"]
    check("L2 angle_start/angle_extent 记录", abs(m_a2["angle_start"] - 0.25) < 1e-12 and
          abs(m_a2["angle_extent"] - 0.5) < 1e-12)
    m_lv = crt(op, tm, {"num_levels": 2})["iconic_out"]["model"]
    check("L2 num_levels 控制金字塔层数", m_lv["num_levels"] == 2 and len(m_lv["levels"]) == 2)
    # L3 颜色模板一致
    col = np.stack([tm, tm, tm], axis=-1)
    m_col = crt(op, col)["iconic_out"]["model"]
    check("L3 BGR 彩色模板与灰度模板点数一致",
          m_col["levels"][0]["dy"].size == m["levels"][0]["dy"].size)
    # L3 ROI 建模
    big = np.zeros((140, 140), np.uint8)
    big[30:94, 20:84] = tm
    big[100:136, 100:136] = 255
    roi = mk_region([mk_item(30, 20, np.full((64, 64), 255, np.uint8))])
    m_roi = crt(op, big, roi=roi)
    check("L3 ROI 建模尺寸=ROI 包围盒", m_roi["control_out"]["tmpl_width"] == 64 and
          m_roi["control_out"]["tmpl_height"] == 64 and
          abs(m_roi["iconic_out"]["model"]["center_row"] - 61.5) < 1e-12 and
          abs(m_roi["iconic_out"]["model"]["center_col"] - 51.5) < 1e-12)
    tm0 = tm.copy()
    crt(op, tm)
    check("L3 输入模板未被修改", np.array_equal(tm, tm0))
    return m


def test_find_shape_model(mods, model):
    print("[visionai_find_shape_model]")
    op = mods["visionai_find_shape_model"].visionai_find_shape_model
    tm = make_template()
    # L1 校验
    img0 = rotate_place(tm, 220, 260, 111.5, 131.5, 0.0)
    check("L1 缺 image 抛异常", expect_ve(lambda: op({"model": model})))
    check("L1 缺 model 抛异常", expect_ve(lambda: op({"image": mk_img(img0)})))
    check("L1 model 句柄非法抛异常", expect_ve(lambda: find(op, img0, {"schema": "bad"})))
    check("L1 model.levels 为空抛异常", expect_ve(lambda: find(op, img0, {"schema": "visionai.shape_model/1", "levels": []})))
    check("L1 空图抛异常", expect_ve(lambda: find(op, np.empty((0, 0), np.uint8), model)))
    check("L1 uint2 图像抛异常", expect_ve(lambda: find(op, {"schema": "visionai.image/1", "width": 32, "height": 32,
                                                           "channels": 1, "dtype": "uint2", "data": np.zeros((32, 32), np.uint16)}, model)))
    check("L1 min_score<0 抛异常", expect_ve(lambda: find(op, img0, model, {"min_score": -0.1})))
    check("L1 min_score>1 抛异常", expect_ve(lambda: find(op, img0, model, {"min_score": 1.1})))
    check("L1 min_score=nan 抛异常", expect_ve(lambda: find(op, img0, model, {"min_score": float("nan")})))
    check("L1 num_matches=0 抛异常", expect_ve(lambda: find(op, img0, model, {"num_matches": 0})))
    check("L1 max_overlap=1 抛异常", expect_ve(lambda: find(op, img0, model, {"max_overlap": 1.0})))
    check("L1 max_overlap<0 抛异常", expect_ve(lambda: find(op, img0, model, {"max_overlap": -0.1})))
    check("L1 greediness>1 抛异常", expect_ve(lambda: find(op, img0, model, {"greediness": 1.1})))
    check("L1 greediness<0 抛异常", expect_ve(lambda: find(op, img0, model, {"greediness": -0.1})))
    check("L1 num_levels<0 抛异常", expect_ve(lambda: find(op, img0, model, {"num_levels": -1})))
    check("L1 sub_pixel 非法抛异常", expect_ve(lambda: find(op, img0, model, {"sub_pixel": "bad"})))
    check("L1 angle_extent<0 抛异常", expect_ve(lambda: find(op, img0, model, {"angle_extent": -0.1})))
    check("L1 angle_start 非数值抛异常", expect_ve(lambda: find(op, img0, model, {"angle_start": "x"})))
    check("L1 roi schema 非法抛异常", expect_ve(lambda: find(op, img0, model, roi={"schema": "bad"})))
    check("L1 空白图 0 匹配", find(op, np.zeros((120, 120), np.uint8), model)["control_out"]["count"] == 0)
    check("L1 均匀图 0 匹配", find(op, np.full((120, 120), 128, np.uint8), model)["control_out"]["count"] == 0)
    check("L1 空 ROI 0 匹配", find(op, img0, model, roi=mk_region([]))["control_out"]["count"] == 0)
    check("L1 全零 ROI 掩码 0 匹配",
          find(op, img0, model, roi=mk_region([mk_item(0, 0, np.zeros((10, 10), np.uint8))]))["control_out"]["count"] == 0)

    # L2 参数
    img_rot = rotate_place(tm, 240, 240, 121.5, 121.5, math.radians(10.0))
    o_lo = find(op, img_rot, model, {"min_score": 0.5})["control_out"]
    o_hi = find(op, img_rot, model, {"min_score": 0.999})["control_out"]
    check("L2 min_score 生效", o_lo["count"] == 1 and o_hi["count"] == 0,
          "lo=%d hi=%d" % (o_lo["count"], o_hi["count"]))
    # 两个目标 (40px 间距, 墨迹不重叠) 测 num_matches / max_overlap
    two = np.maximum(rotate_place(tm, 220, 280, 111.5, 91.5, 0.0),
                     rotate_place(tm, 220, 280, 111.5, 131.5, 0.0))
    ctl2 = {"angle_start": math.radians(-10), "angle_extent": math.radians(20),
            "min_score": 0.5, "max_overlap": 0.5}
    o_m1 = find(op, two, model, dict(ctl2, num_matches=1))["control_out"]
    o_m2 = find(op, two, model, dict(ctl2, num_matches=2))["control_out"]
    check("L2 num_matches 生效", o_m1["count"] == 1 and o_m2["count"] == 2,
          "m1=%d m2=%d" % (o_m1["count"], o_m2["count"]))
    o_ov1 = find(op, two, model, dict(ctl2, num_matches=2, max_overlap=0.3))["control_out"]
    o_ov2 = find(op, two, model, dict(ctl2, num_matches=2, max_overlap=0.5))["control_out"]
    check("L2 max_overlap 生效（0.3 去重/0.5 保留）", o_ov1["count"] == 1 and o_ov2["count"] == 2,
          "ov0.3=%d ov0.5=%d" % (o_ov1["count"], o_ov2["count"]))
    img12 = rotate_place(tm, 240, 240, 121.5, 121.5, math.radians(12.0))
    # 像素级输出: sub_pixel 三个取值兼容保留且结果一致（不做亚像素拟合）, 位置落在半像素网格
    o_sp0 = find(op, img12, model, {"sub_pixel": "none"})["control_out"]
    o_sp1 = find(op, img12, model, {"sub_pixel": "interpolation"})["control_out"]
    o_sp2 = find(op, img12, model, {"sub_pixel": "least_squares"})["control_out"]
    on_grid = all(abs(x * 2.0 - round(x * 2.0)) < 1e-9 for x in o_sp0["rows"] + o_sp0["cols"])
    near = (abs(o_sp0["rows"][0] - 121.5) <= 0.5 and abs(o_sp0["cols"][0] - 121.5) <= 0.5 and
            abs(math.degrees(o_sp0["angles"][0]) - 12.0) <= 1.0) if o_sp0["count"] else False
    check("L2 sub_pixel 三取值兼容一致+像素级输出(半像素网格, 误差≤0.5px)",
          o_sp0["count"] == 1 and o_sp0 == o_sp1 == o_sp2 and on_grid and near,
          "out=%r" % (o_sp0,))
    o_lv1 = find(op, img12, model, {"num_levels": 1})["control_out"]
    check("L2 num_levels 生效（1 层可匹配且与多层不同）", o_lv1["count"] == 1 and
          abs(o_lv1["scores"][0] - o_sp1["scores"][0]) > 1e-9,
          "s1=%.6f s0=%.6f" % (o_lv1["scores"][0], o_sp1["scores"][0]))
    img20 = rotate_place(tm, 240, 240, 121.5, 121.5, math.radians(20.0))
    o_rng0 = find(op, img20, model, {"angle_start": math.radians(-10), "angle_extent": math.radians(20)})["control_out"]
    o_rng1 = find(op, img20, model, {"angle_start": math.radians(10), "angle_extent": math.radians(20)})["control_out"]
    check("L2 angle_start/angle_extent 生效", o_rng0["count"] == 0 and o_rng1["count"] == 1 and
          abs(math.degrees(o_rng1["angles"][0]) - 20.0) < 2.0,
          "rng0=%d rng1=%d" % (o_rng0["count"], o_rng1["count"]))
    check("L2 angle_start/extent NaN 回退建模参数",
          find(op, img20, model, {"angle_start": float("nan"), "angle_extent": float("nan")})["control_out"]["count"] == 1)
    # ROI
    big = np.full((340, 420), 0, np.uint8)
    big[60:60 + 220, 140:140 + 260] = img0
    roi = mk_region([mk_item(60 + 60, 140 + 60, np.full((120, 140), 255, np.uint8))])
    o_roi = find(op, big, model, roi=roi)["control_out"]
    check("L2 ROI 限定搜索域且坐标映射回原图",
          o_roi["count"] == 1 and abs(o_roi["rows"][0] - (111.5 + 60)) < 0.5 and
          abs(o_roi["cols"][0] - (131.5 + 140)) < 0.5,
          "rows=%r cols=%r" % (o_roi["rows"], o_roi["cols"]))
    o_g0 = find(op, img_rot, model, {"greediness": 0.0})["control_out"]
    o_g1 = find(op, img_rot, model, {"greediness": 1.0})["control_out"]
    check("L2 greediness 边界 0/1 均可工作", o_g0["count"] == 1 and o_g1["count"] == 1)

    # L3 旋转精度
    all_ok = True
    for ang_deg in (-30, -15, 0, 10, 25, 45, 90, 180):
        img = rotate_place(tm, 260, 260, 131.5, 131.5, math.radians(ang_deg))
        o = find(op, img, model, {"angle_start": math.radians(-180), "angle_extent": math.radians(360),
                                  "min_score": 0.5})["control_out"]
        if o["count"] != 1:
            all_ok = False
            print("    rot %d no match" % ang_deg)
            continue
        er = abs(o["rows"][0] - 131.5)
        ec = abs(o["cols"][0] - 131.5)
        ea = abs(math.degrees(o["angles"][0]) - ang_deg)
        ea = min(ea, abs(ea - 360.0))
        if er > 0.4 or ec > 0.4 or ea > 2.0 or o["scores"][0] < 0.8:
            all_ok = False
            print("    rot %d fail: err=(%.3f,%.3f,%.3f) score=%.3f" % (ang_deg, er, ec, ea, o["scores"][0]))
    check("L3 8 组旋转位置≤0.4px/角度≤2°/分数≥0.8", all_ok)

    # L3 多目标
    a = rotate_place(tm, 240, 420, 100.5, 90.5, 0.0)
    b = rotate_place(tm, 240, 420, 130.5, 300.5, math.radians(20.0))
    multi = np.maximum(a, b)
    o_m = find(op, multi, model, {"angle_start": math.radians(-45), "angle_extent": math.radians(90),
                                  "min_score": 0.5, "num_matches": 2})["control_out"]
    ok_m = o_m["count"] == 2 and o_m["scores"][0] >= o_m["scores"][1]
    if ok_m:
        pts = sorted(zip(o_m["rows"], o_m["cols"], o_m["angles"]))
        ok_m = (abs(pts[0][0] - 100.5) < 0.4 and abs(pts[0][1] - 90.5) < 0.4 and
                abs(pts[1][0] - 130.5) < 0.4 and abs(pts[1][1] - 300.5) < 0.4 and
                abs(math.degrees(pts[1][2]) - 20.0) < 2.0)
    check("L3 双目标多匹配+按分数降序+位置/角度精度", ok_m, "out=%r" % (o_m,))

    # L3 BGR 彩色图
    img_c = rotate_place(tm, 220, 260, 111.5, 131.5, 0.0)
    col = np.stack([img_c, img_c, img_c], axis=-1)
    o_c = find(op, col, model)["control_out"]
    check("L3 3 通道 BGR 图像匹配", o_c["count"] == 1 and abs(o_c["rows"][0] - 111.5) < 0.4)

    # L3 局部遮挡
    occ = img0.copy()
    occ[100:118, 100:118] = 0
    o_occ = find(op, occ, model, {"min_score": 0.5})["control_out"]
    check("L3 局部遮挡仍匹配且位置稳定", o_occ["count"] == 1 and abs(o_occ["rows"][0] - 111.5) < 1.0 and
          abs(o_occ["cols"][0] - 131.5) < 1.0 and o_occ["scores"][0] > 0.5)

    # L3 ROI 建模模板用于搜索
    big_t = np.zeros((140, 140), np.uint8)
    big_t[30:94, 20:84] = tm
    big_t[100:136, 100:136] = 255
    roi_t = mk_region([mk_item(30, 20, np.full((64, 64), 255, np.uint8))])
    m_roi = mods["visionai_crt_shape_model"].visionai_crt_shape_model(
        {"tmpl": mk_img(big_t), "roi": roi_t})["iconic_out"]["model"]
    o_roi_m = find(op, img0, m_roi)["control_out"]
    check("L3 ROI 建模模板可正常匹配", o_roi_m["count"] == 1 and
          abs(o_roi_m["rows"][0] - 111.5) < 0.4 and abs(o_roi_m["cols"][0] - 131.5) < 0.4)

    # L3 输入不被修改
    img0c = img0.copy()
    find(op, img0, model)
    check("L3 输入图像未被修改", np.array_equal(img0, img0c))


def test_free_shape_model(mods, model):
    print("[visionai_free_shape_model]")
    op = mods["visionai_free_shape_model"].visionai_free_shape_model
    check("L1 无参释放", op()["control_out"] == {"released": 1})
    check("L1 空 dict 释放", op({})["control_out"] == {"released": 1})
    check("L1 model=None 幂等", op({"model": None})["control_out"] == {"released": 1})
    check("L1 传句柄释放", op({"model": model})["control_out"] == {"released": 1})
    check("L1 非法句柄 schema 抛异常", expect_ve(lambda: op({"model": {"schema": "bad"}})))
    check("L1 非法 levels 字段抛异常", expect_ve(lambda: op({"model": {"schema": "visionai.shape_model/1", "levels": "x"}})))
    check("L1 iconic_in 非 dict 抛异常", expect_ve(lambda: op("bad")))
    check("L1 control_in 非 dict 抛异常", expect_ve(lambda: op({}, "bad")))


# ---------------- fuzz ----------------
def fuzz_crt(mods):
    op = mods["visionai_crt_shape_model"].visionai_crt_shape_model

    def gen(rng):
        h = int(rng.integers(4, 41))
        w = int(rng.integers(4, 41))
        d = rng.integers(0, 256, (h, w), dtype=np.uint8)
        if rng.integers(0, 3) == 0:
            d = np.full((h, w), int(rng.integers(0, 256)), np.uint8)
        elif rng.integers(0, 2) == 0:
            r0 = int(rng.integers(0, h))
            c0 = int(rng.integers(0, w))
            d[r0:, c0:] = int(rng.integers(0, 256))
        if rng.integers(0, 4) == 0:
            d = np.stack([d, d, d], axis=-1)
        bus = {"tmpl": mk_img(d)}
        if rng.integers(0, 4) == 0:
            rr = int(rng.integers(0, 6))
            if rr == 0:
                bus["roi"] = {"schema": "bad"}
            elif rr == 1:
                bus["roi"] = mk_region([])
            else:
                mh = int(rng.integers(1, max(2, h + 1)))
                mw = int(rng.integers(1, max(2, w + 1)))
                mask = np.zeros((mh, mw), np.uint8)
                mask[:] = 255
                if rr == 2:
                    mask[:] = 0
                bus["roi"] = mk_region([mk_item(int(rng.integers(-4, 8)), int(rng.integers(-4, 8)), mask)])
        ctl = {}
        if rng.integers(0, 3) == 0:
            ctl["num_levels"] = int(rng.choice([-1, 0, 1, 2, 3, 4, 8]))
        if rng.integers(0, 3) == 0:
            ctl["angle_start"] = float(rng.choice([float("nan"), -math.pi, 0.0, 1.5, -10.0]))
        if rng.integers(0, 3) == 0:
            ctl["angle_extent"] = float(rng.choice([-0.5, 0.0, 0.5, 2 * math.pi, float("nan")]))
        if rng.integers(0, 3) == 0:
            ctl["angle_step"] = float(rng.choice([-0.1, 0.0, 0.01, 0.5, 3.0]))
        if rng.integers(0, 3) == 0:
            ctl["optimization"] = str(rng.choice(["auto", "none", "point_reduction_low",
                                                  "point_reduction_medium", "point_reduction_high", "bad"]))
        if rng.integers(0, 4) == 0:
            ctl["metric"] = str(rng.choice(["use_polarity", "ignore_polarity", ""]))
        if rng.integers(0, 3) == 0:
            ctl["min_contrast"] = int(rng.choice([-5, 0, 10, 40, 120, 300]))
        return op(bus, ctl)

    return gen


def fuzz_find(mods, model_narrow, model_full, tm_small):
    op = mods["visionai_find_shape_model"].visionai_find_shape_model

    def gen(rng):
        k = int(rng.integers(0, 10))
        if k < 3:
            d = rotate_place(tm_small, 32, 32, 15.5, 15.5, float(rng.uniform(-0.2, 0.2)))
            if rng.integers(0, 3) == 0:
                d = np.stack([d, d, d], axis=-1)
        else:
            h = int(rng.integers(4, 49))
            w = int(rng.integers(4, 49))
            d = rng.integers(0, 256, (h, w), dtype=np.uint8)
            if rng.integers(0, 4) == 0:
                d = np.full((h, w), int(rng.integers(0, 256)), np.uint8)
            if rng.integers(0, 4) == 0:
                d = np.stack([d, d, d], axis=-1)
        r = int(rng.integers(0, 12))
        if r == 0:
            model = None
        elif r == 1:
            model = {"schema": "bad"}
        elif r == 2:
            model = {"schema": "visionai.shape_model/1", "levels": []}
        elif r < 4:
            model = model_full
        else:
            model = model_narrow
        bus = {"image": mk_img(d), "model": model}
        if rng.integers(0, 5) == 0:
            rr = int(rng.integers(0, 6))
            if rr == 0:
                bus["roi"] = {"schema": "bad"}
            elif rr == 1:
                bus["roi"] = mk_region([])
            else:
                hh, ww = d.shape[:2]
                mh = int(rng.integers(1, max(2, hh + 1)))
                mw = int(rng.integers(1, max(2, ww + 1)))
                mask = np.zeros((mh, mw), np.uint8)
                mask[:] = 255
                if rr == 2:
                    mask[:] = 0
                bus["roi"] = mk_region([mk_item(int(rng.integers(-4, 8)), int(rng.integers(-4, 8)), mask)])
        ctl = {}
        if rng.integers(0, 3) == 0:
            ctl["angle_start"] = float(rng.choice([float("nan"), 0.0, -0.5, 3.0, -10.0]))
        if rng.integers(0, 3) == 0:
            ctl["angle_extent"] = float(rng.choice([-0.1, 0.0, 0.2, 1.0, float("nan")]))
        if rng.integers(0, 3) == 0:
            ctl["min_score"] = float(rng.choice([-0.1, 0.0, 0.3, 0.6, 1.0, 1.2, float("nan")]))
        if rng.integers(0, 3) == 0:
            ctl["num_matches"] = int(rng.choice([0, 1, 2, 4, 70]))
        if rng.integers(0, 3) == 0:
            ctl["max_overlap"] = float(rng.choice([-0.1, 0.0, 0.5, 0.9, 1.0]))
        if rng.integers(0, 3) == 0:
            ctl["sub_pixel"] = str(rng.choice(["none", "interpolation", "least_squares", "bad"]))
        if rng.integers(0, 3) == 0:
            ctl["num_levels"] = int(rng.choice([-1, 0, 1, 2, 3]))
        if rng.integers(0, 3) == 0:
            ctl["greediness"] = float(rng.choice([-0.1, 0.0, 0.5, 0.9, 1.0, 1.2]))
        return op(bus, ctl)

    return gen


def fuzz_free(mods, model):
    op = mods["visionai_free_shape_model"].visionai_free_shape_model

    def gen(rng):
        k = int(rng.integers(0, 6))
        if k == 0:
            return op()
        if k == 1:
            return op({})
        if k == 2:
            return op({"model": model})
        if k == 3:
            return op({"model": None})
        if k == 4:
            return op({"model": {"schema": "bad"}})
        return op({"model": {"schema": "visionai.shape_model/1", "levels": 5}})

    return gen


# ---------------- bench / mem / soak ----------------
def run_bench(mods, model, tm):
    print("\n=== 性能基准（本地环境：无 cv2，纯 numpy 路径）===")
    img = rotate_place(tm, 220, 260, 111.5, 131.5, 0.0)
    tm_small = make_small_template()
    m_small = mods["visionai_crt_shape_model"].visionai_crt_shape_model(
        {"tmpl": mk_img(tm_small)}, {"angle_start": 0.0, "angle_extent": 0.0001})["iconic_out"]["model"]
    img_small = rotate_place(tm_small, 48, 48, 21.5, 21.5, 0.0)
    suite = [
        ("crt_shape_model", "64x64 模板 (auto 4层)", lambda: mods["visionai_crt_shape_model"].visionai_crt_shape_model(
            {"tmpl": mk_img(tm)}), 15),
        ("find_shape_model", "220x260 模板360°(61角)", lambda: mods["visionai_find_shape_model"].visionai_find_shape_model(
            {"image": mk_img(img), "model": model}), 8),
        ("find_shape_model", "220x260 ±30°(11角)", lambda: mods["visionai_find_shape_model"].visionai_find_shape_model(
            {"image": mk_img(img), "model": model}, {"angle_start": -math.pi / 6, "angle_extent": math.pi / 3}), 10),
        ("find_shape_model", "48x48 16x16模板(2角)", lambda: mods["visionai_find_shape_model"].visionai_find_shape_model(
            {"image": mk_img(img_small), "model": m_small}), 15),
        ("free_shape_model", "幂等释放", lambda: mods["visionai_free_shape_model"].visionai_free_shape_model(
            {"model": model}), 15),
    ]
    for name, cond, fn, n in suite:
        mn, med, mx = bench(fn, warm=3, n=n)
        print("  %-18s %-24s min=%.3f median=%.3f max=%.3f ms (n=%d)" % (name, cond, mn, med, mx, n))


def run_mem(mods, model, tm):
    print("\n=== 内存增长（tracemalloc，预热 2000 + 10000 次）===")
    tm_small = make_small_template()
    m_small = mods["visionai_crt_shape_model"].visionai_crt_shape_model(
        {"tmpl": mk_img(tm_small)}, {"angle_start": 0.0, "angle_extent": 0.0001})["iconic_out"]["model"]
    img_small = rotate_place(tm_small, 32, 32, 13.5, 13.5, 0.0)
    bus_find = {"image": mk_img(img_small), "model": m_small}
    cases = [
        ("crt_shape_model", lambda: mods["visionai_crt_shape_model"].visionai_crt_shape_model({"tmpl": mk_img(tm_small)})),
        ("find_shape_model", lambda: mods["visionai_find_shape_model"].visionai_find_shape_model(bus_find)),
        ("free_shape_model", lambda: mods["visionai_free_shape_model"].visionai_free_shape_model({"model": model})),
    ]
    for name, fn in cases:
        print(" ", name)
        mem_check(name, fn, iters=10000, warm=2000)


def run_soak(mods, model, tm):
    print("\n=== 稳定性快检 180 秒（3 个算子交替，输出零漂移判定）===")
    tm_small = make_small_template()
    m_small = mods["visionai_crt_shape_model"].visionai_crt_shape_model(
        {"tmpl": mk_img(tm_small)}, {"angle_start": 0.0, "angle_extent": 0.0001})["iconic_out"]["model"]
    img_small = rotate_place(tm_small, 48, 48, 21.5, 21.5, 0.0)
    bus_find = {"image": mk_img(img_small), "model": m_small}
    calls = [
        ("crt_shape_model", lambda: mods["visionai_crt_shape_model"].visionai_crt_shape_model({"tmpl": mk_img(tm)})),
        ("find_shape_model", lambda: mods["visionai_find_shape_model"].visionai_find_shape_model(bus_find)),
        ("free_shape_model", lambda: mods["visionai_free_shape_model"].visionai_free_shape_model({"model": model})),
    ]
    base = {}
    for name, fn in calls:
        base[name] = fn()
    counts = {name: 0 for name, _ in calls}
    drift = {name: 0 for name, _ in calls}
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 180.0:
        for name, fn in calls:
            res = fn()
            counts[name] += 1
            if H._fingerprint(res) != H._fingerprint(base[name]):
                drift[name] += 1
    el = time.perf_counter() - t0
    total = sum(counts.values())
    print("  运行 %.1f s，总调用 %d 次，%.0f 次/秒" % (el, total, total / max(el, 1e-9)))
    for name, _ in calls:
        check("soak %s 零漂移" % name, drift[name] == 0, "calls=%d drift=%d" % (counts[name], drift[name]))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    mods = {n: H.load_op(n) for n in NAMES}
    tm = make_template()
    model = mods["visionai_crt_shape_model"].visionai_crt_shape_model(
        {"tmpl": mk_img(tm)})["iconic_out"]["model"]
    tm_small = make_small_template()
    model_narrow = mods["visionai_crt_shape_model"].visionai_crt_shape_model(
        {"tmpl": mk_img(tm_small)}, {"angle_start": 0.0, "angle_extent": 0.0001})["iconic_out"]["model"]
    model_full = mods["visionai_crt_shape_model"].visionai_crt_shape_model(
        {"tmpl": mk_img(tm_small)})["iconic_out"]["model"]
    print("环境: python %s | numpy %s | 纯 Python/numpy 路径（无 cv2 依赖）" % (
        sys.version.split()[0], np.__version__))
    if mode in ("all", "test"):
        test_crt_shape_model(mods)
        test_find_shape_model(mods, model)
        test_free_shape_model(mods, model)
        print("\n--- L1/L2/L3 汇总: PASS=%d FAIL=%d ---" % (H.PASS, H.FAIL))
    if mode in ("all", "fuzz"):
        print("\n=== 暴力测试 fuzz（每算子 3000 组，固定 seed）===")
        for name, gen in [
            ("crt_shape_model", fuzz_crt(mods)),
            ("find_shape_model", fuzz_find(mods, model_narrow, model_full, tm_small)),
            ("free_shape_model", fuzz_free(mods, model)),
        ]:
            print(" ", name)
            run_fuzz(name, gen, n=3000, seed=20241223)
    if mode in ("all", "mem"):
        run_mem(mods, model, tm)
    if mode in ("all", "bench"):
        run_bench(mods, model, tm)
    if mode in ("all", "soak"):
        run_soak(mods, model, tm)
    print("\n=== 总计: PASS=%d FAIL=%d ===" % (H.PASS, H.FAIL))
    return 0 if H.FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
