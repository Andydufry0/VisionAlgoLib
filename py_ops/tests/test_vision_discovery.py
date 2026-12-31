# -*- coding: utf-8 -*-
"""VisionDiscovery_2d 自研算子组验证（Python 沙箱配置：numpy + opencv-python）。

覆盖:
  visionai_find_circle_cal / visionai_find_fan_points / visionai_crt_midline /
  visionai_traj_ext_edge / visionai_shape_combine / visionai_geo_* (7 个)
运行: python3 tests/test_vision_discovery.py [all|test|fuzz|mem|bench|soak]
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

NAMES = [
    "visionai_find_circle_cal", "visionai_find_fan_points", "visionai_crt_midline",
    "visionai_traj_ext_edge", "visionai_shape_combine",
    "visionai_geo_dist_pp", "visionai_geo_dist_pl", "visionai_geo_dist_pc",
    "visionai_geo_angle_ll", "visionai_geo_line_intersect",
    "visionai_geo_points_stats", "visionai_geo_points_line_dist",
]
check = H.check
expect_ve = H.expect_ve
mk_img = H.mk_img
run_fuzz = H.run_fuzz
mem_check = H.mem_check
bench = H.bench


def img_bus(data):
    return {"image": mk_img(data)}


def contour_bus(rows, cols):
    return {"schema": "visionai.contour/1",
            "contours": [{"row": np.asarray(rows, dtype=np.float64), "col": np.asarray(cols, dtype=np.float64)}]}


def soft_disk(h, w, cr, cc, radius, edge=1.5):
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(yy - cr, xx - cc) - radius
    return np.clip(128.0 - 120.0 * np.tanh(d / edge), 0, 255).astype(np.uint8)


def soft_annulus(h, w, cr, cc, r_in, r_out, edge=1.5):
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - cr, xx - cc)
    v = np.minimum(r - r_in, r_out - r)
    return np.clip(128.0 + 120.0 * np.tanh(v / edge), 0, 255).astype(np.uint8)


def soft_bar(h, w, center, half, edge=1.5):
    yy, xx = np.mgrid[0:h, 0:w]
    v = half - np.abs(yy - center)
    return np.clip(128.0 + 120.0 * np.tanh(v / edge), 0, 255).astype(np.uint8)


# ---------------- L1/L2/L3 ----------------
def test_circle(mods):
    m = mods["visionai_find_circle_cal"]
    print("[visionai_find_circle_cal]")
    bus = img_bus(soft_disk(256, 256, 128.3, 127.7, 80.0, 1.2))
    r = m.visionai_find_circle_cal(bus, {"center_row": 128, "center_col": 128, "radius": 80, "caliper_length": 20, "caliper_num": 72, "sigma": 1.0, "threshold": 10})
    c = r["control_out"]
    check("圆 找到", c["found"] == 1 and c["point_count"] == 72, str(c["point_count"]))
    check("圆 圆心行精度 ≤0.1px", abs(c["row"] - 128.3) <= 0.1, "err=%.4f" % abs(c["row"] - 128.3))
    check("圆 圆心列精度 ≤0.1px", abs(c["col"] - 127.7) <= 0.1, "err=%.4f" % abs(c["col"] - 127.7))
    check("圆 半径精度 ≤0.1px", abs(c["radius"] - 80.0) <= 0.1, "err=%.4f" % abs(c["radius"] - 80.0))
    check("圆 残差RMS 小", c["residual_rms"] <= 0.15, "%.4f" % c["residual_rms"])
    # threshold 模式
    r2 = m.visionai_find_circle_cal(bus, {"center_row": 128, "center_col": 128, "radius": 80, "caliper_length": 20, "edge_mode": "threshold", "gray_threshold": 128, "polarity": "negative"})
    c2 = r2["control_out"]
    check("圆 threshold 模式精度 ≤0.5px", c2["found"] == 1 and abs(c2["radius"] - 80.0) <= 0.5 and abs(c2["row"] - 128.3) <= 0.5, "r=%.3f row=%.3f" % (c2["radius"], c2["row"]))
    # L2 参数生效
    bus_big = img_bus(soft_disk(256, 256, 128.0, 128.0, 60.0, 1.2))
    r3 = m.visionai_find_circle_cal(bus_big, {"center_row": 128, "center_col": 128, "radius": 60, "caliper_length": 16})
    check("圆 改半径/图后结果变化", abs(r3["control_out"]["radius"] - 60.0) <= 0.1, "%.3f" % r3["control_out"]["radius"])
    # fit methods
    for fm in ("min_enclosing", "fit_ellipse"):
        rf = m.visionai_find_circle_cal(bus, {"center_row": 128, "center_col": 128, "radius": 80, "caliper_length": 20, "fit_method": fm})
        check("圆 fit_method=%s 可用" % fm, rf["control_out"]["found"] == 1 and abs(rf["control_out"]["radius"] - 80.0) <= 0.8, "%.3f" % rf["control_out"]["radius"])
    # 无边缘 -> found=0
    r0 = m.visionai_find_circle_cal(img_bus(np.zeros((128, 128), np.uint8)), {"center_row": 64, "center_col": 64, "radius": 30, "caliper_length": 10, "threshold": 5})
    check("圆 无边缘返回 found=0 且无 nan", r0["control_out"]["found"] == 0 and H.valid_result(r0), "")
    # L1 异常
    check("圆 非 uint8 抛 ValueError", expect_ve(lambda: m.visionai_find_circle_cal(img_bus(np.zeros((32, 32), np.float32)), {"center_row": 16, "center_col": 16, "radius": 5, "caliper_length": 4})))
    check("圆 越界抛 ValueError", expect_ve(lambda: m.visionai_find_circle_cal(img_bus(np.zeros((64, 64), np.uint8)), {"center_row": 10, "center_col": 10, "radius": 20, "caliper_length": 10})))
    check("圆 caliper_num 越界抛 ValueError", expect_ve(lambda: m.visionai_find_circle_cal(bus, {"caliper_num": 2})))
    check("圆 非法 fit_method 抛 ValueError", expect_ve(lambda: m.visionai_find_circle_cal(bus, {"fit_method": "bad"})))
    # BGR 输入
    bgr = np.repeat(soft_disk(128, 128, 64.0, 64.0, 30.0, 1.2)[:, :, None], 3, axis=2)
    rb = m.visionai_find_circle_cal(img_bus(bgr), {"center_row": 64, "center_col": 64, "radius": 30, "caliper_length": 12})
    check("圆 3 通道 BGR 支持", rb["control_out"]["found"] == 1 and abs(rb["control_out"]["radius"] - 30.0) <= 0.2, "%.3f" % rb["control_out"]["radius"])


def test_fan(mods):
    m = mods["visionai_find_fan_points"]
    print("[visionai_find_fan_points]")
    bus = img_bus(soft_disk(256, 256, 128.2, 127.8, 100.0, 1.0))
    r = m.visionai_find_fan_points(bus, {"center_row": 128.2, "center_col": 127.8, "inner_radius": 80, "outer_radius": 120, "start_angle": 0.0, "end_angle": 2 * math.pi, "caliper_num": 36, "threshold": 128, "polarity": "white_to_black"})
    c = r["control_out"]
    check("扇形 点数=36", c["count"] == 36, str(c["count"]))
    rad = np.asarray(c["radii"])
    check("扇形 半径精度 ≤0.3px", float(np.max(np.abs(rad - 100.0))) <= 0.3, "maxerr=%.4f" % float(np.max(np.abs(rad - 100.0))))
    check("扇形 角度数量一致", len(c["angles"]) == 36 and abs(c["angles"][1] - 2 * math.pi / 36) < 1e-9, "")
    # 反向极性：外黑内白时 black_to_white 也找到同一圆边
    r2 = m.visionai_find_fan_points(bus, {"center_row": 128.2, "center_col": 127.8, "inner_radius": 80, "outer_radius": 120, "start_angle": 0.0, "end_angle": 2 * math.pi, "caliper_num": 24, "threshold": 128, "polarity": "black_to_white", "scan_direction": "outer_to_inner"})
    check("扇形 反向扫描/极性", r2["control_out"]["count"] == 24 and abs(float(np.mean(r2["control_out"]["radii"])) - 100.0) <= 0.3, "mean=%.3f" % float(np.mean(r2["control_out"]["radii"])))
    # 局部扇形角度范围
    r3 = m.visionai_find_fan_points(bus, {"center_row": 128.2, "center_col": 127.8, "inner_radius": 80, "outer_radius": 120, "start_angle": 0.0, "end_angle": math.pi / 2, "caliper_num": 10})
    check("扇形 局部角度范围", r3["control_out"]["count"] == 10 and max(r3["control_out"]["angles"]) < math.pi / 2, "")
    # 无交叉 -> count=0
    r0 = m.visionai_find_fan_points(img_bus(np.zeros((128, 128), np.uint8)), {"center_row": 64, "center_col": 64, "inner_radius": 20, "outer_radius": 40, "caliper_num": 8, "threshold": 128, "polarity": "white_to_black"})
    check("扇形 无边缘返回 count=0", r0["control_out"]["count"] == 0 and H.valid_result(r0), "")
    # L1
    check("扇形 非法半径抛 ValueError", expect_ve(lambda: m.visionai_find_fan_points(bus, {"inner_radius": 120, "outer_radius": 80})))
    check("扇形 起止角相同抛 ValueError", expect_ve(lambda: m.visionai_find_fan_points(bus, {"start_angle": 0, "end_angle": 0})))
    check("扇形 越界抛 ValueError", expect_ve(lambda: m.visionai_find_fan_points(img_bus(np.zeros((64, 64), np.uint8)), {"center_row": 5, "center_col": 5, "inner_radius": 10, "outer_radius": 20, "caliper_num": 4})))
    check("扇形 非法极性抛 ValueError", expect_ve(lambda: m.visionai_find_fan_points(bus, {"polarity": "x"})))


def test_midline(mods):
    m = mods["visionai_crt_midline"]
    print("[visionai_crt_midline]")
    img = np.zeros((120, 160), np.uint8)
    img[50:60, 20:140] = 255
    r = m.visionai_crt_midline(img_bus(img), {"min_points": 10})
    c = r["control_out"]
    cs = r["iconic_out"]["contour"]["contours"]
    check("中线 直线骨架数量/点数", c["contour_count"] == 1 and c["point_count"] >= 80 and c["closed"] == 0, str(c))
    rows = cs[0]["row"]
    check("中线 直线骨架行位置", float(np.max(np.abs(rows - 54.5))) <= 1.0, "row=%s" % np.unique(rows)[:5])
    # 圆环 -> 闭合骨架
    yy, xx = np.mgrid[0:200, 0:200]
    rr = np.hypot(yy - 100, xx - 100)
    img2 = np.where((rr >= 40) & (rr <= 50), 255, 0).astype(np.uint8)
    r2 = m.visionai_crt_midline(img_bus(img2), {"min_points": 5})
    c2 = r2["control_out"]
    cs2 = r2["iconic_out"]["contour"]["contours"]
    check("中线 圆环骨架闭合", c2["contour_count"] == 1 and c2["closed"] == 1 and len(cs2[0]["row"]) > 150, str(c2))
    rad_mean = float(np.mean(np.hypot(cs2[0]["row"] - 100, cs2[0]["col"] - 100)))
    check("中线 圆环骨架半径≈45", abs(rad_mean - 45.0) <= 1.5, "mean=%.3f" % rad_mean)
    # ROI 限制
    roi = {"schema": "visionai.region/1", "items": [{"r0": 0, "c0": 0, "mask": np.zeros((120, 40), np.uint8)}]}
    r3 = m.visionai_crt_midline({"image": mk_img(img), "roi": roi}, {"min_points": 5})
    check("中线 ROI 裁剪后为空", r3["control_out"]["contour_count"] == 0 and r3["control_out"]["point_count"] == 0, str(r3["control_out"]))
    # 暗前景模式
    r4 = m.visionai_crt_midline(img_bus(255 - img), {"mode": "dark", "min_points": 10})
    check("中线 暗前景模式", r4["control_out"]["contour_count"] == 1 and r4["control_out"]["point_count"] >= 80, str(r4["control_out"]))
    # L1
    check("中线 非 uint8 抛 ValueError", expect_ve(lambda: m.visionai_crt_midline(img_bus(np.zeros((16, 16), np.float32)), {})))
    check("中线 非法 mode 抛 ValueError", expect_ve(lambda: m.visionai_crt_midline(img_bus(img), {"mode": "x"})))
    check("中线 min_points 越界抛 ValueError", expect_ve(lambda: m.visionai_crt_midline(img_bus(img), {"min_points": 1})))
    check("中线 ROI 越界抛 ValueError", expect_ve(lambda: m.visionai_crt_midline({"image": mk_img(img), "roi": {"schema": "visionai.region/1", "items": [{"r0": 110, "c0": 0, "mask": np.ones((20, 10), np.uint8)}]}}, {})))


def test_traj(mods):
    m = mods["visionai_traj_ext_edge"]
    print("[visionai_traj_ext_edge]")
    # 水平亮条，中心 row=100，半宽 5 -> 边缘在 95 / 105
    bus = img_bus(soft_bar(200, 200, 100.0, 5.0, 1.2))
    rows = np.full(120, 100.0)
    cols = np.arange(30, 150, dtype=np.float64)
    bus["midline"] = contour_bus(rows, cols)
    r = m.visionai_traj_ext_edge(bus, {"step": 10, "caliper_length": 15, "sigma": 1.0, "threshold": 10})
    c = r["control_out"]
    d = np.asarray(c["distances"])
    check("轨迹 直线条带找到边缘对", c["count"] >= 10, str(c["count"]))
    check("轨迹 直线条带宽度≈10", float(np.max(np.abs(d - 10.0))) <= 0.15, "maxerr=%.4f" % float(np.max(np.abs(d - 10.0))))
    check("轨迹 中点行≈100", float(np.max(np.abs(np.asarray(c["mid_rows"]) - 100.0))) <= 0.15, "maxerr=%.4f" % float(np.max(np.abs(np.asarray(c["mid_rows"]) - 100.0))))
    # min/max 距离过滤
    r2 = m.visionai_traj_ext_edge(bus, {"step": 10, "caliper_length": 15, "min_dist": 12, "max_dist": 20})
    check("轨迹 距离过滤生效", r2["control_out"]["count"] == 0, str(r2["control_out"]["count"]))
    # 圆环轨迹（闭合）
    img2 = soft_annulus(200, 200, 100.0, 100.0, 40.0, 50.0, 1.2)
    ang = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    mr = 100.0 + 45.0 * np.sin(ang)
    mc = 100.0 + 45.0 * np.cos(ang)
    bus2 = {"image": mk_img(img2), "midline": contour_bus(mr, mc)}
    r3 = m.visionai_traj_ext_edge(bus2, {"step": 3, "caliper_length": 12, "closed": True, "sigma": 1.0, "threshold": 10})
    c3 = r3["control_out"]
    check("轨迹 圆环闭合找到边缘对", c3["count"] >= 40, str(c3["count"]))
    d3 = np.asarray(c3["distances"])
    check("轨迹 圆环宽度≈10", float(np.mean(np.abs(d3 - 10.0))) <= 0.25, "meanerr=%.4f" % float(np.mean(np.abs(d3 - 10.0))))
    mid_r = np.asarray(c3["mid_rows"])
    mid_c = np.asarray(c3["mid_cols"])
    check("轨迹 圆环中点半径≈45", abs(float(np.mean(np.hypot(mid_r - 100, mid_c - 100))) - 45.0) <= 0.5, "%.3f" % float(np.mean(np.hypot(mid_r - 100, mid_c - 100))))
    # threshold 模式
    r4 = m.visionai_traj_ext_edge(bus, {"step": 10, "caliper_length": 15, "edge_mode": "threshold", "gray_threshold": 128, "polarity": "all"})
    d4 = np.asarray(r4["control_out"]["distances"])
    check("轨迹 threshold 模式宽度≈10", d4.size > 0 and float(np.max(np.abs(d4 - 10.0))) <= 0.6, "maxerr=%.4f" % (float(np.max(np.abs(d4 - 10.0))) if d4.size else 999))
    # 空轮廓
    r0 = m.visionai_traj_ext_edge({"image": mk_img(soft_bar(64, 64, 32.0, 4.0)), "midline": {"schema": "visionai.contour/1", "contours": []}}, {})
    check("轨迹 空轮廓 count=0", r0["control_out"]["count"] == 0 and H.valid_result(r0), "")
    # L1
    check("轨迹 非法 step 抛 ValueError", expect_ve(lambda: m.visionai_traj_ext_edge(bus, {"step": 0})))
    check("轨迹 非法 max_dist 抛 ValueError", expect_ve(lambda: m.visionai_traj_ext_edge(bus, {"min_dist": 10, "max_dist": 5})))
    check("轨迹 非法 midline 抛 ValueError", expect_ve(lambda: m.visionai_traj_ext_edge({"image": mk_img(np.zeros((32, 32), np.uint8)), "midline": {"schema": "x"}}, {})))


def test_combine_geo(mods):
    print("[shape_combine + geo_*]")
    m = mods["visionai_shape_combine"]
    c1 = contour_bus([1.0, 2.0], [3.0, 4.0])
    c2 = {"schema": "visionai.contour/1", "contours": [{"row": np.array([5.0]), "col": np.array([6.0])}, {"row": np.array([7.0]), "col": np.array([8.0])}]}
    r1_before = c1["contours"][0]["row"].copy()
    r = m.visionai_shape_combine({"contours1": c1, "contours2": c2})
    check("轮廓合并 数量/顺序", r["control_out"] == {"count": 3, "points1": 2, "points2": 2} and np.array_equal(r["iconic_out"]["contour"]["contours"][2]["row"], np.array([7.0])), str(r["control_out"]))
    check("轮廓合并 不修改输入", np.array_equal(c1["contours"][0]["row"], r1_before), "")
    r2 = m.visionai_shape_combine({"contours1": {"schema": "visionai.contour/1", "contours": []}, "contours2": {"schema": "visionai.contour/1", "contours": []}})
    check("轮廓合并 空输入", r2["control_out"]["count"] == 0, "")
    check("轮廓合并 非法输入抛 ValueError", expect_ve(lambda: m.visionai_shape_combine({"contours1": {"schema": "x"}, "contours2": c2})))

    pp = mods["visionai_geo_dist_pp"]
    r = pp.visionai_geo_dist_pp({}, {"row1": 0, "col1": 0, "row2": 3, "col2": 4})["control_out"]
    check("点点距离 (3,4)=5 且角度正确", abs(r["distance"] - 5.0) < 1e-12 and abs(r["angle"] - math.atan2(3, 4)) < 1e-12, str(r))
    check("点点距离 重合点 angle=0", pp.visionai_geo_dist_pp({}, {"row1": 2, "col1": 2, "row2": 2, "col2": 2})["control_out"]["angle"] == 0.0, "")
    check("点点距离 非有限抛 ValueError", expect_ve(lambda: pp.visionai_geo_dist_pp({}, {"row1": float("nan")})))

    pl = mods["visionai_geo_dist_pl"]
    r = pl.visionai_geo_dist_pl({}, {"row": 5, "col": 0, "line_row1": 0, "line_col1": 0, "line_row2": 0, "line_col2": 10})["control_out"]
    check("点线距离=5 且垂足正确", abs(r["distance"] - 5.0) < 1e-12 and abs(r["foot_row"]) < 1e-12 and abs(r["foot_col"]) < 1e-12, str(r))
    check("点线距离 退化线抛 ValueError", expect_ve(lambda: pl.visionai_geo_dist_pl({}, {"line_row1": 1, "line_col1": 1, "line_row2": 1, "line_col2": 1})))

    pc = mods["visionai_geo_dist_pc"]
    r = pc.visionai_geo_dist_pc({}, {"row": 0, "col": 100, "circle_row": 0, "circle_col": 0, "circle_radius": 60})["control_out"]
    check("点圆距离/圆周距离", abs(r["distance"] - 100) < 1e-12 and abs(r["edge_distance"] - 40) < 1e-12 and abs(r["angle"]) < 1e-12, str(r))
    check("点圆距离 负半径抛 ValueError", expect_ve(lambda: pc.visionai_geo_dist_pc({}, {"circle_radius": -1})))

    al = mods["visionai_geo_angle_ll"]
    r = al.visionai_geo_angle_ll({}, {})["control_out"]
    check("两线夹角 垂直=π/2", abs(r["angle"] - math.pi / 2) < 1e-12 and abs(r["angle_abs"] - math.pi / 2) < 1e-12, str(r))
    r = al.visionai_geo_angle_ll({}, {"line1_row1": 0, "line1_col1": 0, "line1_row2": 0, "line1_col2": 1, "line2_row1": 0, "line2_col1": 0, "line2_row2": 1, "line2_col2": 0})["control_out"]
    check("两线夹角 有向角 π/2", abs(r["angle"] - math.pi / 2) < 1e-12, str(r))
    check("两线夹角 退化线抛 ValueError", expect_ve(lambda: al.visionai_geo_angle_ll({}, {"line1_row2": 0, "line1_col2": 0})))

    li = mods["visionai_geo_line_intersect"]
    r = li.visionai_geo_line_intersect({}, {"line1_row1": 0, "line1_col1": 0, "line1_row2": 0, "line1_col2": 10, "line2_row1": 0, "line2_col1": 5, "line2_row2": 10, "line2_col2": 5})["control_out"]
    check("两线交点 (0,5)", abs(r["row"]) < 1e-12 and abs(r["col"] - 5.0) < 1e-12, str(r))
    check("两线交点 平行抛 ValueError", expect_ve(lambda: li.visionai_geo_line_intersect({}, {"line1_row1": 0, "line1_col1": 0, "line1_row2": 0, "line1_col2": 1, "line2_row1": 2, "line2_col1": 0, "line2_row2": 2, "line2_col2": 1})))

    ps = mods["visionai_geo_points_stats"]
    cbus = {"points": contour_bus([1.0, 2.0, 3.0], [4.0, 0.0, 8.0])}
    r = ps.visionai_geo_points_stats(cbus, {"mode": "average"})["control_out"]
    check("点集均值", abs(r["row"] - 2.0) < 1e-12 and abs(r["col"] - 4.0) < 1e-12 and r["index"] == -1, str(r))
    exp = {"far_left": (2.0, 0.0), "far_right": (3.0, 8.0), "far_top": (1.0, 4.0), "far_bottom": (3.0, 8.0)}
    for mode, (er, ec) in exp.items():
        r = ps.visionai_geo_points_stats(cbus, {"mode": mode})["control_out"]
        check("点集 %s" % mode, abs(r["row"] - er) < 1e-12 and abs(r["col"] - ec) < 1e-12, str(r))
    check("点集 空输入抛 ValueError", expect_ve(lambda: ps.visionai_geo_points_stats({"points": {"schema": "visionai.contour/1", "contours": []}}, {})))

    pld = mods["visionai_geo_points_line_dist"]
    cbus2 = {"points": contour_bus([0.0, 5.0, -3.0], [1.0, 2.0, 4.0])}
    r = pld.visionai_geo_points_line_dist(cbus2, {})["control_out"]
    check("多点线距离", r["count"] == 3 and np.allclose(r["distances"], [0.0, 5.0, 3.0]) and abs(r["mean_distance"] - 8.0 / 3.0) < 1e-12, str(r))
    check("多点线距离 空点集", pld.visionai_geo_points_line_dist({"points": {"schema": "visionai.contour/1", "contours": []}}, {})["control_out"]["count"] == 0, "")
    check("多点线距离 退化线抛 ValueError", expect_ve(lambda: pld.visionai_geo_points_line_dist(cbus2, {"line_row1": 0, "line_col1": 0, "line_row2": 0, "line_col2": 0})))


# ---------------- fuzz ----------------
def _rand_small_img(rng, h=24, w=24):
    return rng.integers(0, 256, size=(h, w), dtype=np.uint8)


def fuzz_circle(m):
    def gen(rng):
        img = _rand_small_img(rng, 40, 40)
        rad = float(rng.uniform(4, 12))
        cal = float(rng.uniform(2, 8))
        cr = float(rng.uniform(rad + cal / 2, 39 - rad - cal / 2))
        cc = float(rng.uniform(rad + cal / 2, 39 - rad - cal / 2))
        return m.visionai_find_circle_cal(img_bus(img), {
            "center_row": cr, "center_col": cc, "radius": rad, "caliper_length": cal,
            "caliper_num": int(rng.integers(4, 40)), "sigma": float(rng.uniform(0, 2)),
            "threshold": float(rng.uniform(0, 60)), "edge_mode": str(rng.choice(["gradient", "threshold"])),
            "gray_threshold": float(rng.uniform(0, 255)), "polarity": str(rng.choice(["all", "positive", "negative"])),
            "select": str(rng.choice(["nearest", "strongest", "first", "last"])),
            "fit_method": str(rng.choice(["least_squares", "min_enclosing", "fit_ellipse"])),
        })
    return gen


def fuzz_fan(m):
    def gen(rng):
        img = _rand_small_img(rng, 48, 48)
        r_in = float(rng.uniform(0, 10))
        r_out = float(rng.uniform(r_in + 1, 14))
        cr = cc = 24.0
        a0 = float(rng.uniform(-math.pi, math.pi))
        a1 = a0 + float(rng.uniform(0.1, 2 * math.pi)) * (1 if rng.random() < 0.5 else -1)
        return m.visionai_find_fan_points(img_bus(img), {
            "center_row": cr, "center_col": cc, "inner_radius": r_in, "outer_radius": r_out,
            "start_angle": a0, "end_angle": a1, "caliper_num": int(rng.integers(1, 40)),
            "threshold": float(rng.uniform(0, 255)), "polarity": str(rng.choice(["white_to_black", "black_to_white"])),
            "scan_direction": str(rng.choice(["inner_to_outer", "outer_to_inner"])),
        })
    return gen


def fuzz_midline(m):
    def gen(rng):
        img = _rand_small_img(rng, 20, 20)
        return m.visionai_crt_midline(img_bus(img), {
            "threshold": float(rng.uniform(0, 255)), "mode": str(rng.choice(["bright", "dark"])),
            "min_points": int(rng.integers(2, 10)), "max_iters": int(rng.integers(1, 30)),
        })
    return gen


def fuzz_traj(m):
    def gen(rng):
        img = _rand_small_img(rng, 32, 32)
        n = int(rng.integers(2, 12))
        rows = rng.uniform(2, 29, size=n)
        cols = rng.uniform(2, 29, size=n)
        bus = {"image": mk_img(img), "midline": contour_bus(rows, cols)}
        return m.visionai_traj_ext_edge(bus, {
            "step": int(rng.integers(1, 5)), "dir_size": int(rng.integers(1, 4)),
            "caliper_length": float(rng.uniform(1, 10)), "min_dist": float(rng.uniform(0, 3)),
            "max_dist": float(rng.choice([0.0, rng.uniform(5, 30)])), "closed": bool(rng.integers(0, 2)),
            "sigma": float(rng.uniform(0, 1.5)), "threshold": float(rng.uniform(0, 60)),
            "edge_mode": str(rng.choice(["gradient", "threshold"])), "gray_threshold": float(rng.uniform(0, 255)),
            "polarity": str(rng.choice(["all", "positive", "negative"])),
        })
    return gen


def fuzz_combine(m):
    def gen(rng):
        def cs():
            n = int(rng.integers(0, 4))
            return {"schema": "visionai.contour/1", "contours": [
                {"row": rng.uniform(-100, 100, size=int(rng.integers(0, 6))), "col": rng.uniform(-100, 100, size=int(rng.integers(0, 6)))}
                for _ in range(n)]}
        # 保证 row/col 长度一致
        def cs2():
            n = int(rng.integers(0, 4))
            out = []
            for _ in range(n):
                k = int(rng.integers(0, 6))
                out.append({"row": rng.uniform(-100, 100, size=k), "col": rng.uniform(-100, 100, size=k)})
            return {"schema": "visionai.contour/1", "contours": out}
        return m.visionai_shape_combine({"contours1": cs2(), "contours2": cs2()})
    return gen


def fuzz_geo(m, name):
    def gen(rng):
        if name == "visionai_geo_points_stats":
            k = int(rng.integers(0, 8))
            return m.visionai_geo_points_stats({"points": contour_bus(rng.uniform(-100, 100, size=k), rng.uniform(-100, 100, size=k))},
                                               {"mode": str(rng.choice(["average", "far_left", "far_right", "far_top", "far_bottom"]))})
        if name == "visionai_geo_points_line_dist":
            k = int(rng.integers(0, 8))
            return m.visionai_geo_points_line_dist({"points": contour_bus(rng.uniform(-100, 100, size=k), rng.uniform(-100, 100, size=k))},
                                                   {"line_row1": float(rng.uniform(-10, 10)), "line_col1": float(rng.uniform(-10, 10)),
                                                    "line_row2": float(rng.uniform(-10, 10)), "line_col2": float(rng.uniform(-10, 10))})
        vals = [float(rng.uniform(-100, 100)) for _ in range(8)]
        if name == "visionai_geo_dist_pp":
            return m.visionai_geo_dist_pp({}, {"row1": vals[0], "col1": vals[1], "row2": vals[2], "col2": vals[3]})
        if name == "visionai_geo_dist_pl":
            return m.visionai_geo_dist_pl({}, {"row": vals[0], "col": vals[1], "line_row1": vals[2], "line_col1": vals[3], "line_row2": vals[4], "line_col2": vals[5]})
        if name == "visionai_geo_dist_pc":
            return m.visionai_geo_dist_pc({}, {"row": vals[0], "col": vals[1], "circle_row": vals[2], "circle_col": vals[3], "circle_radius": abs(vals[4])})
        if name == "visionai_geo_angle_ll":
            return m.visionai_geo_angle_ll({}, {"line1_row1": vals[0], "line1_col1": vals[1], "line1_row2": vals[2], "line1_col2": vals[3],
                                                 "line2_row1": vals[4], "line2_col1": vals[5], "line2_row2": vals[6], "line2_col2": vals[7]})
        if name == "visionai_geo_line_intersect":
            return m.visionai_geo_line_intersect({}, {"line1_row1": vals[0], "line1_col1": vals[1], "line1_row2": vals[2], "line1_col2": vals[3],
                                                      "line2_row1": vals[4], "line2_col1": vals[5], "line2_row2": vals[6], "line2_col2": vals[7]})
        raise ValueError("unknown")
    return gen


def run_all_fuzz(mods):
    print("\n=== fuzz 3000 组/算子 ===")
    gens = {
        "visionai_find_circle_cal": fuzz_circle(mods["visionai_find_circle_cal"]),
        "visionai_find_fan_points": fuzz_fan(mods["visionai_find_fan_points"]),
        "visionai_crt_midline": fuzz_midline(mods["visionai_crt_midline"]),
        "visionai_traj_ext_edge": fuzz_traj(mods["visionai_traj_ext_edge"]),
        "visionai_shape_combine": fuzz_combine(mods["visionai_shape_combine"]),
    }
    for n in ("visionai_geo_dist_pp", "visionai_geo_dist_pl", "visionai_geo_dist_pc", "visionai_geo_angle_ll",
              "visionai_geo_line_intersect", "visionai_geo_points_stats", "visionai_geo_points_line_dist"):
        gens[n] = fuzz_geo(mods[n], n)
    for n in NAMES:
        print(" ", n)
        run_fuzz(n, gens[n], n=3000, seed=20261230)


def run_mem(mods):
    print("\n=== 内存增长（预热 2000 + 10000 次）===")
    img = np.zeros((40, 40), np.uint8)
    img[15:25, 8:32] = 255
    bus = img_bus(img)
    small = img_bus(soft_disk(40, 40, 20.0, 20.0, 10.0, 1.2))
    mid = contour_bus(np.full(12, 20.0), np.linspace(8, 32, 12))
    bus_mid = {"image": mk_img(soft_bar(40, 40, 20.0, 3.0)), "midline": mid}
    cbus = {"points": contour_bus([1.0, 2.0, 3.0], [4.0, 0.0, 8.0])}
    calls = {
        "visionai_find_circle_cal": lambda: mods["visionai_find_circle_cal"].visionai_find_circle_cal(small, {"center_row": 20, "center_col": 20, "radius": 10, "caliper_length": 6, "caliper_num": 16}),
        "visionai_find_fan_points": lambda: mods["visionai_find_fan_points"].visionai_find_fan_points(small, {"center_row": 20, "center_col": 20, "inner_radius": 5, "outer_radius": 15, "caliper_num": 12}),
        "visionai_crt_midline": lambda: mods["visionai_crt_midline"].visionai_crt_midline(bus, {"min_points": 2, "max_iters": 20}),
        "visionai_traj_ext_edge": lambda: mods["visionai_traj_ext_edge"].visionai_traj_ext_edge(bus_mid, {"step": 3, "caliper_length": 8}),
        "visionai_shape_combine": lambda: mods["visionai_shape_combine"].visionai_shape_combine({"contours1": contour_bus([1.0], [2.0]), "contours2": contour_bus([3.0], [4.0])}),
        "visionai_geo_dist_pp": lambda: mods["visionai_geo_dist_pp"].visionai_geo_dist_pp({}, {"row1": 0, "col1": 0, "row2": 3, "col2": 4}),
        "visionai_geo_dist_pl": lambda: mods["visionai_geo_dist_pl"].visionai_geo_dist_pl({}, {"row": 5, "col": 0}),
        "visionai_geo_dist_pc": lambda: mods["visionai_geo_dist_pc"].visionai_geo_dist_pc({}, {"row": 0, "col": 100}),
        "visionai_geo_angle_ll": lambda: mods["visionai_geo_angle_ll"].visionai_geo_angle_ll({}, {}),
        "visionai_geo_line_intersect": lambda: mods["visionai_geo_line_intersect"].visionai_geo_line_intersect({}, {}),
        "visionai_geo_points_stats": lambda: mods["visionai_geo_points_stats"].visionai_geo_points_stats(cbus, {"mode": "average"}),
        "visionai_geo_points_line_dist": lambda: mods["visionai_geo_points_line_dist"].visionai_geo_points_line_dist(cbus, {}),
    }
    for n in NAMES:
        print(" ", n)
        mem_check(n, calls[n], iters=10000, warm=2000)


def run_bench(mods):
    print("\n=== 性能基准（本机）===")
    img = soft_annulus(512, 512, 256.0, 256.0, 180.0, 200.0, 1.2)
    bus = img_bus(img)
    ang = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    mid = contour_bus(256.0 + 190.0 * np.sin(ang), 256.0 + 190.0 * np.cos(ang))
    bus_mid = {"image": mk_img(img), "midline": mid}
    cases = [
        ("visionai_find_circle_cal", "512²/72卡尺", lambda: mods["visionai_find_circle_cal"].visionai_find_circle_cal(bus, {"center_row": 256, "center_col": 256, "radius": 190, "caliper_length": 30, "caliper_num": 72})),
        ("visionai_find_fan_points", "512²/72卡尺", lambda: mods["visionai_find_fan_points"].visionai_find_fan_points(bus, {"center_row": 256, "center_col": 256, "inner_radius": 160, "outer_radius": 220, "caliper_num": 72})),
        ("visionai_crt_midline", "512² 圆环", lambda: mods["visionai_crt_midline"].visionai_crt_midline(bus, {"min_points": 5})),
        ("visionai_traj_ext_edge", "512²/120点", lambda: mods["visionai_traj_ext_edge"].visionai_traj_ext_edge(bus_mid, {"step": 3, "caliper_length": 30, "closed": True})),
        ("visionai_shape_combine", "10轮廓", lambda: mods["visionai_shape_combine"].visionai_shape_combine({"contours1": contour_bus([1.0], [2.0]), "contours2": contour_bus([3.0], [4.0])})),
        ("visionai_geo_dist_pp", "-", lambda: mods["visionai_geo_dist_pp"].visionai_geo_dist_pp({}, {"row1": 0, "col1": 0, "row2": 3, "col2": 4})),
    ]
    for n, cond, fn in cases:
        mn, med, mx = bench(fn, warm=3, n=15)
        print("  %-30s %-14s min=%.3f median=%.3f max=%.3f ms" % (n, cond, mn, med, mx))


def run_soak(mods, seconds=180.0):
    print("\n=== 稳定性 %.0f 秒（全部新算子交替，零漂移）===" % seconds)
    img = np.zeros((32, 32), np.uint8)
    img[12:20, 6:26] = 255
    bus = img_bus(img)
    soft = img_bus(soft_disk(40, 40, 20.0, 20.0, 10.0, 1.2))
    mid = contour_bus(np.full(12, 16.0), np.linspace(6, 26, 12))
    bus_mid = {"image": mk_img(soft_bar(40, 40, 16.0, 3.0)), "midline": mid}
    cbus = {"points": contour_bus([1.0, 2.0, 3.0], [4.0, 0.0, 8.0])}
    calls = [
        ("visionai_find_circle_cal", lambda: mods["visionai_find_circle_cal"].visionai_find_circle_cal(soft, {"center_row": 20, "center_col": 20, "radius": 10, "caliper_length": 6, "caliper_num": 16})),
        ("visionai_find_fan_points", lambda: mods["visionai_find_fan_points"].visionai_find_fan_points(soft, {"center_row": 20, "center_col": 20, "inner_radius": 5, "outer_radius": 15, "caliper_num": 12})),
        ("visionai_crt_midline", lambda: mods["visionai_crt_midline"].visionai_crt_midline(bus, {"min_points": 2, "max_iters": 20})),
        ("visionai_traj_ext_edge", lambda: mods["visionai_traj_ext_edge"].visionai_traj_ext_edge(bus_mid, {"step": 3, "caliper_length": 8})),
        ("visionai_shape_combine", lambda: mods["visionai_shape_combine"].visionai_shape_combine({"contours1": contour_bus([1.0], [2.0]), "contours2": contour_bus([3.0], [4.0])})),
        ("visionai_geo_dist_pp", lambda: mods["visionai_geo_dist_pp"].visionai_geo_dist_pp({}, {"row1": 0, "col1": 0, "row2": 3, "col2": 4})),
        ("visionai_geo_dist_pl", lambda: mods["visionai_geo_dist_pl"].visionai_geo_dist_pl({}, {"row": 5, "col": 0})),
        ("visionai_geo_dist_pc", lambda: mods["visionai_geo_dist_pc"].visionai_geo_dist_pc({}, {"row": 0, "col": 100})),
        ("visionai_geo_angle_ll", lambda: mods["visionai_geo_angle_ll"].visionai_geo_angle_ll({}, {})),
        ("visionai_geo_line_intersect", lambda: mods["visionai_geo_line_intersect"].visionai_geo_line_intersect({}, {})),
        ("visionai_geo_points_stats", lambda: mods["visionai_geo_points_stats"].visionai_geo_points_stats(cbus, {"mode": "average"})),
        ("visionai_geo_points_line_dist", lambda: mods["visionai_geo_points_line_dist"].visionai_geo_points_line_dist(cbus, {})),
    ]
    base = {n: fn() for n, fn in calls}
    drift = {n: 0 for n, _ in calls}
    counts = {n: 0 for n, _ in calls}
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for n, fn in calls:
            res = fn()
            counts[n] += 1
            if H._fingerprint(res) != H._fingerprint(base[n]):
                drift[n] += 1
    el = time.perf_counter() - t0
    total = sum(counts.values())
    print("  运行 %.1f s，总调用 %d 次，%.0f 次/秒" % (el, total, total / max(el, 1e-9)))
    for n, _ in calls:
        check("soak %s 零漂移" % n, drift[n] == 0, "calls=%d drift=%d" % (counts[n], drift[n]))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    mods = {n: H.load_op(n) for n in NAMES}
    print("环境: python %s | numpy %s" % (sys.version.split()[0], np.__version__))
    if mode in ("all", "test"):
        test_circle(mods)
        test_fan(mods)
        test_midline(mods)
        test_traj(mods)
        test_combine_geo(mods)
        print("\n--- L1/L2/L3 汇总: PASS=%d FAIL=%d ---" % (H.PASS, H.FAIL))
    if mode in ("all", "fuzz"):
        run_all_fuzz(mods)
    if mode in ("all", "mem"):
        run_mem(mods)
    if mode in ("all", "bench"):
        run_bench(mods)
    if mode in ("all", "soak"):
        run_soak(mods, seconds=180.0)
    print("\n=== 总计: PASS=%d FAIL=%d ===" % (H.PASS, H.FAIL))
    return 0 if H.FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
