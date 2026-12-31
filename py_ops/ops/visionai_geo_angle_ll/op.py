# -*- coding: utf-8 -*-
"""visionai_geo_angle_ll — 两直线夹角（旧版 geo_angle_ll 能力补齐）。

控制参数: line1_row1/col1/row2/col2, line2_row1/col1/row2/col2
输出: angle（a2-a1 归一化到 (-π, π]）, angle_abs（两直线最小夹角 [0, π/2]）
异常: 参数非有限 / 任一直线两点重合 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_angle_ll",
    "name_zh": "两线夹角",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "line1_row1", "label": "线1点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_col1", "label": "线1点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_row2", "label": "线1点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_col2", "label": "线1点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 1.0, "unit": "px"},
        {"name": "line2_row1", "label": "线2点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line2_col1", "label": "线2点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line2_row2", "label": "线2点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 1.0, "unit": "px"},
        {"name": "line2_col2", "label": "线2点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "angle", "label": "有向夹角", "type": "float", "unit": "rad"},
        {"name": "angle_abs", "label": "最小夹角", "type": "float", "unit": "rad"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_angle_ll(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r1 = _num(control_in.get("line1_row1", 0.0), "line1_row1")
    c1 = _num(control_in.get("line1_col1", 0.0), "line1_col1")
    r2 = _num(control_in.get("line1_row2", 0.0), "line1_row2")
    c2 = _num(control_in.get("line1_col2", 1.0), "line1_col2")
    r3 = _num(control_in.get("line2_row1", 0.0), "line2_row1")
    c3 = _num(control_in.get("line2_col1", 0.0), "line2_col1")
    r4 = _num(control_in.get("line2_row2", 1.0), "line2_row2")
    c4 = _num(control_in.get("line2_col2", 0.0), "line2_col2")
    if math.hypot(r2 - r1, c2 - c1) <= 1e-12:
        raise ValueError("线1两点重合")
    if math.hypot(r4 - r3, c4 - c3) <= 1e-12:
        raise ValueError("线2两点重合")
    a1 = math.atan2(r2 - r1, c2 - c1)
    a2 = math.atan2(r4 - r3, c4 - c3)
    ang = a2 - a1
    while ang <= -math.pi:
        ang += 2.0 * math.pi
    while ang > math.pi:
        ang -= 2.0 * math.pi
    a_abs = abs(ang)
    if a_abs > math.pi / 2.0:
        a_abs = math.pi - a_abs
    return {
        "iconic_out": {},
        "control_out": {"angle": ang, "angle_abs": a_abs},
    }


if __name__ == "__main__":
    print(visionai_geo_angle_ll({}, {})["control_out"])
