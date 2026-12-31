# -*- coding: utf-8 -*-
"""visionai_geo_dist_pc — 点与圆距离/方位角（对标 VisionDiscovery_2d PointCircleDistance / PointCircleAngle）。

控制参数: row, col（点）; circle_row, circle_col, circle_radius（圆心/半径）
输出: distance（点到圆心距离，与项目语义一致）, edge_distance（|distance-radius|）, angle（点相对圆心方位角）
异常: 参数非有限 / radius<0 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_dist_pc",
    "name_zh": "点圆距离",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "row", "label": "点行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "col", "label": "点列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "circle_row", "label": "圆心行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "circle_col", "label": "圆心列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "circle_radius", "label": "圆半径", "type": "float", "min": 0, "max": 1e7, "step": 1, "default": 50.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "distance", "label": "点到圆心距离", "type": "float", "unit": "px"},
        {"name": "edge_distance", "label": "点到圆周距离", "type": "float", "unit": "px"},
        {"name": "angle", "label": "相对圆心方位角", "type": "float", "unit": "rad"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_dist_pc(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r = _num(control_in.get("row", 0.0), "row")
    c = _num(control_in.get("col", 0.0), "col")
    cr = _num(control_in.get("circle_row", 0.0), "circle_row")
    cc = _num(control_in.get("circle_col", 0.0), "circle_col")
    rad = _num(control_in.get("circle_radius", 50.0), "circle_radius")
    if rad < 0.0:
        raise ValueError("circle_radius 必须 >= 0")
    dr = r - cr
    dc = c - cc
    dist = math.hypot(dr, dc)
    ang = math.atan2(dr, dc) if dist > 0.0 else 0.0
    return {
        "iconic_out": {},
        "control_out": {"distance": dist, "edge_distance": abs(dist - rad), "angle": ang},
    }


if __name__ == "__main__":
    print(visionai_geo_dist_pc({}, {"row": 0, "col": 100, "circle_row": 0, "circle_col": 0, "circle_radius": 60})["control_out"])
