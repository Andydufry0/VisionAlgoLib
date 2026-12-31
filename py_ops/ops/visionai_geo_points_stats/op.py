# -*- coding: utf-8 -*-
"""visionai_geo_points_stats — 点集统计（均值/最左/最右/最上/最下，对标 AveragePoint / GetFarPoint）。

输入: points (visionai.contour/1，取第一条轮廓的点集)
参数: mode ∈ {average, far_left, far_right, far_top, far_bottom}
输出: row, col, index（average 时 index=-1）, count
异常: points 非法 / 为空 / 非有限 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_points_stats",
    "name_zh": "点集统计",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [{"name": "points", "type": "Contour", "required": True}],
    "iconic_out": [],
    "control_in": [
        {"name": "mode", "label": "统计方式", "type": "enum",
         "values": ["average", "far_left", "far_right", "far_top", "far_bottom"], "default": "average"},
    ],
    "control_out": [
        {"name": "row", "label": "结果行", "type": "float", "unit": "px"},
        {"name": "col", "label": "结果列", "type": "float", "unit": "px"},
        {"name": "index", "label": "点索引", "type": "int"},
        {"name": "count", "label": "点数", "type": "int", "unit": "个"},
    ],
}


def _get_points(iconic_in):
    if not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    c = iconic_in.get("points")
    if not isinstance(c, dict) or c.get("schema") != "visionai.contour/1":
        raise ValueError("points 必须为 visionai.contour/1")
    cs = c.get("contours")
    if not isinstance(cs, list) or len(cs) == 0:
        raise ValueError("points 为空")
    c0 = cs[0]
    if not isinstance(c0, dict):
        raise ValueError("points contour 项非法")
    rows = c0.get("row")
    cols = c0.get("col")
    if not isinstance(rows, np.ndarray) or not isinstance(cols, np.ndarray):
        raise ValueError("points row/col 必须为 ndarray")
    rows = np.asarray(rows, dtype=np.float64).ravel()
    cols = np.asarray(cols, dtype=np.float64).ravel()
    if rows.size == 0 or rows.size != cols.size:
        raise ValueError("points 为空或行列长度不一致")
    if not (np.isfinite(rows).all() and np.isfinite(cols).all()):
        raise ValueError("points 含非有限值")
    return rows, cols


def visionai_geo_points_stats(iconic_in, control_in=None):
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    mode = control_in.get("mode", "average")
    if mode not in ("average", "far_left", "far_right", "far_top", "far_bottom"):
        raise ValueError("mode 非法")
    rows, cols = _get_points(iconic_in)
    n = rows.size
    if mode == "average":
        return {"iconic_out": {}, "control_out": {
            "row": float(rows.mean()), "col": float(cols.mean()), "index": -1, "count": int(n)}}
    if mode == "far_left":
        i = int(np.argmin(cols))
    elif mode == "far_right":
        i = int(np.argmax(cols))
    elif mode == "far_top":
        i = int(np.argmin(rows))
    else:
        i = int(np.argmax(rows))
    return {"iconic_out": {}, "control_out": {
        "row": float(rows[i]), "col": float(cols[i]), "index": i, "count": int(n)}}


if __name__ == "__main__":
    c = {"schema": "visionai.contour/1", "contours": [{"row": np.array([1.0, 2.0, 3.0]), "col": np.array([4.0, 0.0, 8.0])}]}
    print(visionai_geo_points_stats({"points": c}, {"mode": "far_left"})["control_out"])
