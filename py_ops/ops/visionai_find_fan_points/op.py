# -*- coding: utf-8 -*-
"""visionai_find_fan_points — 扇形/环带卡尺找点（对标 VisionDiscovery_2d FindFanshapedPoints，升级为双线性+线性插值亚像素）。

数据契约:
  输入: image (visionai.image/1, uint8 灰度或 3 通道 BGR)
  参数:
    center_row/center_col 圆心（row 向下、col 向右）;
    inner_radius/outer_radius 环带内/外半径（outer > inner >= 0）;
    start_angle/end_angle 起止角度（弧度，0=+col 方向，顺时针为正；end 可小于 start 表示反向）;
    caliper_num 角度等分数量 (1~720，按 [start + i*(end-start)/N] 采样);
    threshold 灰度阈值 (0~255);
    polarity: white_to_black（由亮到暗，沿扫描方向首次 <= threshold）/
              black_to_white（由暗到亮，首次 >= threshold）;
    scan_direction: inner_to_outer / outer_to_inner（从环带哪一侧开始扫描）。
  输出:
    iconic_out {}; control_out: count, rows, cols, angles, radii
  异常: 图像/参数非法、采样范围超出图像 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_find_fan_points",
    "name_zh": "扇形卡尺找点",
    "category": "卡尺测量",
    "tier": "purejs",
    "iconic_in": [{"name": "image", "type": "Image", "required": True}],
    "iconic_out": [],
    "control_in": [
        {"name": "center_row", "label": "圆心行", "type": "float", "min": 0, "max": 8192, "step": 1, "default": 256.0, "unit": "px"},
        {"name": "center_col", "label": "圆心列", "type": "float", "min": 0, "max": 8192, "step": 1, "default": 256.0, "unit": "px"},
        {"name": "inner_radius", "label": "内半径", "type": "float", "min": 0, "max": 8192, "step": 1, "default": 80.0, "unit": "px"},
        {"name": "outer_radius", "label": "外半径", "type": "float", "min": 0.1, "max": 8192, "step": 1, "default": 120.0, "unit": "px"},
        {"name": "start_angle", "label": "起始角度", "type": "float", "min": -12.5663706, "max": 12.5663706, "step": 0.0174533, "default": 0.0, "unit": "rad"},
        {"name": "end_angle", "label": "结束角度", "type": "float", "min": -12.5663706, "max": 12.5663706, "step": 0.0174533, "default": 6.2831853, "unit": "rad"},
        {"name": "caliper_num", "label": "卡尺数量", "type": "int", "min": 1, "max": 720, "step": 1, "default": 36},
        {"name": "threshold", "label": "灰度阈值", "type": "float", "min": 0, "max": 255, "step": 1, "default": 128.0},
        {"name": "polarity", "label": "极性", "type": "enum", "values": ["white_to_black", "black_to_white"], "default": "white_to_black"},
        {"name": "scan_direction", "label": "扫描方向", "type": "enum", "values": ["inner_to_outer", "outer_to_inner"], "default": "inner_to_outer"},
    ],
    "control_out": [
        {"name": "count", "label": "找到点数", "type": "int", "unit": "个"},
        {"name": "rows", "label": "点行坐标", "type": "float_list", "unit": "px"},
        {"name": "cols", "label": "点列坐标", "type": "float_list", "unit": "px"},
        {"name": "angles", "label": "点角度", "type": "float_list", "unit": "rad"},
        {"name": "radii", "label": "点半径", "type": "float_list", "unit": "px"},
    ],
}

_MAX_SIDE = 8192
_MAX_PIXELS = 32_000_000


def _merge_control(control_in, defaults):
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    out = {}
    for k, dv in defaults.items():
        v = control_in.get(k, dv)
        out[k] = dv if v is None else v
    return out


def _as_float(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def _as_int(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise ValueError("%s 必须为整数" % name)
    return int(v)


def _get_gray(iconic_in):
    if not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    img = iconic_in.get("image")
    if not isinstance(img, dict) or img.get("schema") != "visionai.image/1":
        raise ValueError("image 必须为 visionai.image/1")
    data = img.get("data")
    if not isinstance(data, np.ndarray) or data.dtype != np.uint8:
        raise ValueError("image.data 必须为 uint8 ndarray")
    if data.ndim == 3:
        if data.shape[2] == 1:
            data = data[:, :, 0]
        elif data.shape[2] == 3:
            b = data[:, :, 0].astype(np.float32)
            g = data[:, :, 1].astype(np.float32)
            r = data[:, :, 2].astype(np.float32)
            data = 0.114 * b + 0.587 * g + 0.299 * r
        else:
            raise ValueError("仅支持 1/3 通道图像")
    elif data.ndim != 2:
        raise ValueError("图像维度非法")
    h, w = data.shape
    if h < 1 or w < 1 or h > _MAX_SIDE or w > _MAX_SIDE or h * w > _MAX_PIXELS:
        raise ValueError("图像尺寸非法")
    return np.ascontiguousarray(data, dtype=np.float32)


def _bilinear(img, rows, cols):
    h, w = img.shape
    r = np.clip(rows, 0, h - 1)
    c = np.clip(cols, 0, w - 1)
    r0 = np.floor(r).astype(np.int64)
    c0 = np.floor(c).astype(np.int64)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    dr = (r - r0).astype(np.float32)
    dc = (c - c0).astype(np.float32)
    v00 = img[r0, c0]
    v01 = img[r0, c1]
    v10 = img[r1, c0]
    v11 = img[r1, c1]
    return v00 * (1 - dr) * (1 - dc) + v01 * (1 - dr) * dc + v10 * dr * (1 - dc) + v11 * dr * dc


def visionai_find_fan_points(iconic_in, control_in=None):
    defaults = {c["name"]: c.get("default") for c in OP_SPEC["control_in"]}
    p = _merge_control(control_in, defaults)
    img = _get_gray(iconic_in)
    h, w = img.shape

    cr = _as_float(p["center_row"], "center_row")
    cc = _as_float(p["center_col"], "center_col")
    r_in = _as_float(p["inner_radius"], "inner_radius")
    r_out = _as_float(p["outer_radius"], "outer_radius")
    a0 = _as_float(p["start_angle"], "start_angle")
    a1 = _as_float(p["end_angle"], "end_angle")
    num = _as_int(p["caliper_num"], "caliper_num")
    thr = _as_float(p["threshold"], "threshold")
    polarity = p["polarity"]
    scan_dir = p["scan_direction"]

    if r_in < 0.0 or r_out <= r_in:
        raise ValueError("要求 0 <= inner_radius < outer_radius")
    if not (1 <= num <= 720):
        raise ValueError("caliper_num 必须在 1~720 之间")
    if not (0.0 <= thr <= 255.0):
        raise ValueError("threshold 必须在 0~255 之间")
    if polarity not in ("white_to_black", "black_to_white"):
        raise ValueError("polarity 非法")
    if scan_dir not in ("inner_to_outer", "outer_to_inner"):
        raise ValueError("scan_direction 非法")
    if abs(a1 - a0) < 1e-12:
        raise ValueError("start_angle 与 end_angle 不能相同")
    r_max = r_out
    if cr - r_max < 0.0 or cr + r_max > h - 1 or cc - r_max < 0.0 or cc + r_max > w - 1:
        raise ValueError("扇形卡尺采样范围超出图像")

    angles = a0 + (a1 - a0) * np.arange(num, dtype=np.float64) / num
    r_start = r_in if scan_dir == "inner_to_outer" else r_out
    r_end = r_out if scan_dir == "inner_to_outer" else r_in
    span = abs(r_end - r_start)
    M = max(2, int(math.floor(span)) + 1)
    spacing = (r_end - r_start) / (M - 1)
    rvals = r_start + np.arange(M, dtype=np.float64) * spacing
    rows_s = cr + np.sin(angles)[:, None] * rvals[None, :]
    cols_s = cc + np.cos(angles)[:, None] * rvals[None, :]
    prof = _bilinear(img, rows_s, cols_s).astype(np.float64)

    if polarity == "white_to_black":
        cross = (prof[:, 1:] <= thr) & (prof[:, :-1] > thr)
    else:
        cross = (prof[:, 1:] >= thr) & (prof[:, :-1] < thr)
    valid = cross.any(axis=1)
    j = np.argmax(cross, axis=1)
    j = np.where(valid, j, 0)
    p0 = prof[np.arange(num), j]
    p1 = prof[np.arange(num), j + 1]
    denom = p1 - p0
    t = np.zeros(num, dtype=np.float64)
    nz = np.abs(denom) > 1e-12
    t[nz] = np.clip((thr - p0[nz]) / denom[nz], 0.0, 1.0)
    r_found = r_start + (j.astype(np.float64) + t) * spacing
    rows_f = cr + np.sin(angles) * r_found
    cols_f = cc + np.cos(angles) * r_found

    rows_out = rows_f[valid]
    cols_out = cols_f[valid]
    ang_out = angles[valid]
    rad_out = r_found[valid]
    return {
        "iconic_out": {},
        "control_out": {
            "count": int(rows_out.size),
            "rows": [float(v) for v in rows_out],
            "cols": [float(v) for v in cols_out],
            "angles": [float(v) for v in ang_out],
            "radii": [float(v) for v in rad_out],
        },
    }


if __name__ == "__main__":
    yy, xx = np.mgrid[0:256, 0:256]
    rr = np.hypot(yy - 128.0, xx - 128.0)
    img = np.where(rr <= 100.0, 255, 0).astype(np.uint8)
    bus = {"image": {"schema": "visionai.image/1", "width": 256, "height": 256, "channels": 1, "dtype": "byte", "data": img}}
    r = visionai_find_fan_points(bus, {"center_row": 128, "center_col": 128, "inner_radius": 80, "outer_radius": 120, "caliper_num": 16})
    print(r["control_out"]["count"], r["control_out"]["radii"][:4])
