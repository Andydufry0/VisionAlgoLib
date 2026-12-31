# -*- coding: utf-8 -*-
"""visionai_geo_dist_pl — 点到直线距离与垂足（对标 VisionDiscovery_2d PointLineDistance）。

控制参数: row, col（点）; line_row1, line_col1, line_row2, line_col2（直线两点）
输出: distance, foot_row, foot_col
异常: 参数非有限 / 直线两点重合 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_dist_pl",
    "name_zh": "点线距离",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "row", "label": "点行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "col", "label": "点列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_row1", "label": "直线点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_col1", "label": "直线点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_row2", "label": "直线点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_col2", "label": "直线点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 1.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "distance", "label": "点到直线距离", "type": "float", "unit": "px"},
        {"name": "foot_row", "label": "垂足行", "type": "float", "unit": "px"},
        {"name": "foot_col", "label": "垂足列", "type": "float", "unit": "px"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_dist_pl(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r = _num(control_in.get("row", 0.0), "row")
    c = _num(control_in.get("col", 0.0), "col")
    r1 = _num(control_in.get("line_row1", 0.0), "line_row1")
    c1 = _num(control_in.get("line_col1", 0.0), "line_col1")
    r2 = _num(control_in.get("line_row2", 0.0), "line_row2")
    c2 = _num(control_in.get("line_col2", 1.0), "line_col2")
    dr = r2 - r1
    dc = c2 - c1
    len2 = dr * dr + dc * dc
    if len2 <= 1e-24:
        raise ValueError("直线两点重合，无法计算点线距离")
    t = ((r - r1) * dr + (c - c1) * dc) / len2
    fr = r1 + t * dr
    fc = c1 + t * dc
    dist = math.hypot(r - fr, c - fc)
    return {
        "iconic_out": {},
        "control_out": {"distance": dist, "foot_row": fr, "foot_col": fc},
    }


if __name__ == "__main__":
    print(visionai_geo_dist_pl({}, {"row": 5, "col": 0, "line_row1": 0, "line_col1": 0, "line_row2": 0, "line_col2": 10})["control_out"])
