# -*- coding: utf-8 -*-
"""visionai_geo_points_line_dist — 多点集到直线距离（对标 VisionDiscovery_2d PointsLineDistance，输出统计）。

输入: points (visionai.contour/1，取第一条轮廓点集)
控制参数: line_row1, line_col1, line_row2, line_col2
输出: count, distances（逐点距离列表）, min_distance, max_distance, mean_distance
异常: 输入非法 / 直线两点重合 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_points_line_dist",
    "name_zh": "多点线距离",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [{"name": "points", "type": "Contour", "required": True}],
    "iconic_out": [],
    "control_in": [
        {"name": "line_row1", "label": "直线点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_col1", "label": "直线点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_row2", "label": "直线点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_col2", "label": "直线点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 10.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "count", "label": "点数", "type": "int", "unit": "个"},
        {"name": "distances", "label": "逐点距离", "type": "float_list", "unit": "px"},
        {"name": "min_distance", "label": "最小距离", "type": "float", "unit": "px"},
        {"name": "max_distance", "label": "最大距离", "type": "float", "unit": "px"},
        {"name": "mean_distance", "label": "平均距离", "type": "float", "unit": "px"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def _get_points(iconic_in):
    if not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    c = iconic_in.get("points")
    if not isinstance(c, dict) or c.get("schema") != "visionai.contour/1":
        raise ValueError("points 必须为 visionai.contour/1")
    cs = c.get("contours")
    if not isinstance(cs, list):
        raise ValueError("points.contours 必须为列表")
    if len(cs) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    c0 = cs[0]
    if not isinstance(c0, dict):
        raise ValueError("points contour 项非法")
    rows = c0.get("row")
    cols = c0.get("col")
    if not isinstance(rows, np.ndarray) or not isinstance(cols, np.ndarray):
        raise ValueError("points row/col 必须为 ndarray")
    rows = np.asarray(rows, dtype=np.float64).ravel()
    cols = np.asarray(cols, dtype=np.float64).ravel()
    if rows.size != cols.size:
        raise ValueError("points 行列长度不一致")
    if not (np.isfinite(rows).all() and np.isfinite(cols).all()):
        raise ValueError("points 含非有限值")
    return rows, cols


def visionai_geo_points_line_dist(iconic_in, control_in=None):
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r1 = _num(control_in.get("line_row1", 0.0), "line_row1")
    c1 = _num(control_in.get("line_col1", 0.0), "line_col1")
    r2 = _num(control_in.get("line_row2", 0.0), "line_row2")
    c2 = _num(control_in.get("line_col2", 10.0), "line_col2")
    dr = r2 - r1
    dc = c2 - c1
    length = math.hypot(dr, dc)
    if length <= 1e-12:
        raise ValueError("直线两点重合")
    rows, cols = _get_points(iconic_in)
    if rows.size == 0:
        return {"iconic_out": {}, "control_out": {
            "count": 0, "distances": [], "min_distance": 0.0, "max_distance": 0.0, "mean_distance": 0.0}}
    dist = np.abs((cols - c1) * dr - (rows - r1) * dc) / length
    return {"iconic_out": {}, "control_out": {
        "count": int(dist.size),
        "distances": [float(v) for v in dist],
        "min_distance": float(dist.min()),
        "max_distance": float(dist.max()),
        "mean_distance": float(dist.mean()),
    }}


if __name__ == "__main__":
    c = {"schema": "visionai.contour/1", "contours": [{"row": np.array([0.0, 5.0, -3.0]), "col": np.array([1.0, 2.0, 4.0])}]}
    print(visionai_geo_points_line_dist({"points": c}, {})["control_out"])
