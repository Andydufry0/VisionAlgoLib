# -*- coding: utf-8 -*-
"""visionai_geo_line_intersect — 两直线交点（对标 VisionDiscovery_2d LineLineIntersection）。

控制参数: line1_row1/col1/row2/col2, line2_row1/col1/row2/col2
输出: row, col（交点）
异常: 参数非有限 / 任一直线退化为点 / 两直线平行或重合 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_line_intersect",
    "name_zh": "两线交点",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "line1_row1", "label": "线1点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_col1", "label": "线1点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_row2", "label": "线1点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_col2", "label": "线1点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 10.0, "unit": "px"},
        {"name": "line2_row1", "label": "线2点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line2_col1", "label": "线2点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line2_row2", "label": "线2点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 10.0, "unit": "px"},
        {"name": "line2_col2", "label": "线2点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "row", "label": "交点行", "type": "float", "unit": "px"},
        {"name": "col", "label": "交点列", "type": "float", "unit": "px"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_line_intersect(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r1 = _num(control_in.get("line1_row1", 0.0), "line1_row1")
    c1 = _num(control_in.get("line1_col1", 0.0), "line1_col1")
    r2 = _num(control_in.get("line1_row2", 0.0), "line1_row2")
    c2 = _num(control_in.get("line1_col2", 10.0), "line1_col2")
    r3 = _num(control_in.get("line2_row1", 0.0), "line2_row1")
    c3 = _num(control_in.get("line2_col1", 0.0), "line2_col1")
    r4 = _num(control_in.get("line2_row2", 10.0), "line2_row2")
    c4 = _num(control_in.get("line2_col2", 0.0), "line2_col2")
    dr1 = r2 - r1
    dc1 = c2 - c1
    dr2 = r4 - r3
    dc2 = c4 - c3
    if math.hypot(dr1, dc1) <= 1e-12:
        raise ValueError("线1两点重合")
    if math.hypot(dr2, dc2) <= 1e-12:
        raise ValueError("线2两点重合")
    det = dc1 * dr2 - dr1 * dc2
    if abs(det) <= 1e-12:
        raise ValueError("两直线平行或重合")
    t = ((c3 - c1) * dr2 - (r3 - r1) * dc2) / det
    row = r1 + t * dr1
    col = c1 + t * dc1
    if not (math.isfinite(row) and math.isfinite(col)):
        raise ValueError("交点数值溢出")
    return {"iconic_out": {}, "control_out": {"row": row, "col": col}}


if __name__ == "__main__":
    print(visionai_geo_line_intersect({}, {})["control_out"])
