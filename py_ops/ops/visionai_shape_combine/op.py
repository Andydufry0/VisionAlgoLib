# -*- coding: utf-8 -*-
"""visionai_shape_combine — 轮廓合并（对标 VisionDiscovery_2d ShapeCombine）。

数据契约:
  输入: contours1 / contours2 均为 visionai.contour/1;
  参数: 无;
  输出:
    iconic_out.contour: 合并后的 visionai.contour/1（contours1 在前、contours2 在后，返回新数组不修改输入）;
    control_out: count（总轮廓数）, points1, points2（输入点数）
  异常: 输入 schema 非法 / 行列长度不一致 / 含非有限值 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_shape_combine",
    "name_zh": "轮廓合并",
    "category": "轮廓处理",
    "tier": "purejs",
    "iconic_in": [
        {"name": "contours1", "type": "Contour", "required": True},
        {"name": "contours2", "type": "Contour", "required": True},
    ],
    "iconic_out": [{"name": "contour", "type": "Contour"}],
    "control_in": [],
    "control_out": [
        {"name": "count", "label": "轮廓总数", "type": "int", "unit": "条"},
        {"name": "points1", "label": "输入1点数", "type": "int", "unit": "个"},
        {"name": "points2", "label": "输入2点数", "type": "int", "unit": "个"},
    ],
}


def _read_contours(iconic_in, key):
    c = iconic_in.get(key)
    if not isinstance(c, dict) or c.get("schema") != "visionai.contour/1":
        raise ValueError("%s 必须为 visionai.contour/1" % key)
    cs = c.get("contours")
    if not isinstance(cs, list):
        raise ValueError("%s.contours 必须为列表" % key)
    out = []
    total = 0
    for item in cs:
        if not isinstance(item, dict):
            raise ValueError("%s contour 项非法" % key)
        rows = item.get("row")
        cols = item.get("col")
        if not isinstance(rows, np.ndarray) or not isinstance(cols, np.ndarray):
            raise ValueError("%s row/col 必须为 ndarray" % key)
        rows = np.asarray(rows, dtype=np.float64).ravel()
        cols = np.asarray(cols, dtype=np.float64).ravel()
        if rows.size != cols.size:
            raise ValueError("%s row/col 长度不一致" % key)
        if not (np.isfinite(rows).all() and np.isfinite(cols).all()):
            raise ValueError("%s 含非有限值" % key)
        out.append((rows.copy(), cols.copy()))
        total += int(rows.size)
    return out, total


def visionai_shape_combine(iconic_in, control_in=None):
    if not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is not None and not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    c1, n1 = _read_contours(iconic_in, "contours1")
    c2, n2 = _read_contours(iconic_in, "contours2")
    merged = []
    for rows, cols in c1 + c2:
        merged.append({"row": rows.astype(np.float64, copy=True), "col": cols.astype(np.float64, copy=True)})
    return {
        "iconic_out": {"contour": {"schema": "visionai.contour/1", "contours": merged}},
        "control_out": {"count": len(merged), "points1": n1, "points2": n2},
    }


if __name__ == "__main__":
    c1 = {"schema": "visionai.contour/1", "contours": [{"row": np.array([1.0, 2.0]), "col": np.array([3.0, 4.0])}]}
    c2 = {"schema": "visionai.contour/1", "contours": []}
    r = visionai_shape_combine({"contours1": c1, "contours2": c2})
    print(r["control_out"])
