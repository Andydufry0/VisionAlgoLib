# -*- coding: utf-8 -*-
"""visionai_geo_dist_pp — 点点距离与方位角（对标 VisionDiscovery_2d PointPointDistance / PointPointAngle）。

控制参数: row1, col1, row2, col2（像素坐标）
输出: distance（欧氏距离）, dr, dc, angle（atan2(dr, dc)，范围 (-π, π]，重合点返回 0）
异常: 参数非有限数值 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_dist_pp",
    "name_zh": "点点距离",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "row1", "label": "点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "col1", "label": "点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "row2", "label": "点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "col2", "label": "点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "distance", "label": "距离", "type": "float", "unit": "px"},
        {"name": "dr", "label": "行差", "type": "float", "unit": "px"},
        {"name": "dc", "label": "列差", "type": "float", "unit": "px"},
        {"name": "angle", "label": "方位角", "type": "float", "unit": "rad"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_dist_pp(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r1 = _num(control_in.get("row1", 0.0), "row1")
    c1 = _num(control_in.get("col1", 0.0), "col1")
    r2 = _num(control_in.get("row2", 0.0), "row2")
    c2 = _num(control_in.get("col2", 0.0), "col2")
    dr = r2 - r1
    dc = c2 - c1
    dist = math.hypot(dr, dc)
    ang = math.atan2(dr, dc) if dist > 0.0 else 0.0
    return {
        "iconic_out": {},
        "control_out": {"distance": dist, "dr": dr, "dc": dc, "angle": ang},
    }


if __name__ == "__main__":
    print(visionai_geo_dist_pp({}, {"row1": 0, "col1": 0, "row2": 3, "col2": 4})["control_out"])
