# -*- coding: utf-8 -*-
"""visionai_find_circle_cal — 径向卡尺找圆（对标 VisionDiscovery_2d FindCircle 并升级为亚像素）。

数据契约:
  输入: image (visionai.image/1, uint8 灰度或 3 通道 BGR)
  参数:
    center_row/center_col 初始圆心（像素，row 向下、col 向右）;
    radius 初始半径; caliper_length 径向卡尺总长度（沿半径方向搜索 [radius-L/2, radius+L/2]）;
    caliper_num 圆周等分卡尺数量 (4~720);
    sigma 高斯平滑标准差（<=0 不平滑）; threshold 梯度阈值;
    edge_mode: gradient（一阶导数局部极值 + 抛物线亚像素）或 threshold（灰度阈值穿越 + 线性插值亚像素）;
    gray_threshold threshold 模式的灰度阈值 (0~255);
    polarity: all / positive（暗→亮或正梯度）/ negative（亮→暗或负梯度）;
    select: nearest（离初始半径最近）/ strongest（梯度最强）/ first / last（gradient 模式）;
    fit_method: least_squares（Kasa+高斯牛顿+稳健剔除）/ min_enclosing（cv2 最小外接圆）/ fit_ellipse（cv2 椭圆拟合，取长短轴均值）。
  输出:
    iconic_out.contour: 找到的亚像素边缘点集（visionai.contour/1）
    control_out: found(0/1), row, col（圆心行/列）, radius, residual_rms, point_count,
                 inlier_count, rows, cols, angles（弧度，0=+col 方向，顺时针为正）
  异常: 图像/参数非法、采样范围超出图像 -> ValueError
"""
import math
import numpy as np

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None

OP_SPEC = {
    "id": "visionai_find_circle_cal",
    "name_zh": "卡尺找圆",
    "category": "卡尺测量",
    "tier": "purejs",
    "iconic_in": [{"name": "image", "type": "Image", "required": True}],
    "iconic_out": [{"name": "contour", "type": "Contour"}],
    "control_in": [
        {"name": "center_row", "label": "初始圆心行", "type": "float", "min": 0, "max": 8192, "step": 1, "default": 256.0, "unit": "px"},
        {"name": "center_col", "label": "初始圆心列", "type": "float", "min": 0, "max": 8192, "step": 1, "default": 256.0, "unit": "px"},
        {"name": "radius", "label": "初始半径", "type": "float", "min": 0.1, "max": 8192, "step": 1, "default": 100.0, "unit": "px"},
        {"name": "caliper_length", "label": "径向卡尺长度", "type": "float", "min": 1, "max": 1000, "step": 1, "default": 20.0, "unit": "px"},
        {"name": "caliper_num", "label": "卡尺数量", "type": "int", "min": 4, "max": 720, "step": 1, "default": 36},
        {"name": "sigma", "label": "高斯平滑σ", "type": "float", "min": 0, "max": 20, "step": 0.1, "default": 1.0},
        {"name": "threshold", "label": "梯度阈值", "type": "float", "min": 0, "max": 10000, "step": 0.5, "default": 10.0},
        {"name": "edge_mode", "label": "找边模式", "type": "enum", "values": ["gradient", "threshold"], "default": "gradient"},
        {"name": "gray_threshold", "label": "灰度阈值(threshold)", "type": "float", "min": 0, "max": 255, "step": 1, "default": 128.0},
        {"name": "polarity", "label": "极性", "type": "enum", "values": ["all", "positive", "negative"], "default": "all"},
        {"name": "select", "label": "边缘选择", "type": "enum", "values": ["nearest", "strongest", "first", "last"], "default": "nearest"},
        {"name": "fit_method", "label": "拟合方式", "type": "enum", "values": ["least_squares", "min_enclosing", "fit_ellipse"], "default": "least_squares"},
    ],
    "control_out": [
        {"name": "found", "label": "是否找到", "type": "int"},
        {"name": "row", "label": "圆心行", "type": "float", "unit": "px"},
        {"name": "col", "label": "圆心列", "type": "float", "unit": "px"},
        {"name": "radius", "label": "拟合半径", "type": "float", "unit": "px"},
        {"name": "residual_rms", "label": "半径残差RMS", "type": "float", "unit": "px"},
        {"name": "point_count", "label": "边缘点数", "type": "int", "unit": "个"},
        {"name": "inlier_count", "label": "内点数", "type": "int", "unit": "个"},
        {"name": "rows", "label": "边缘点行坐标", "type": "float_list", "unit": "px"},
        {"name": "cols", "label": "边缘点列坐标", "type": "float_list", "unit": "px"},
        {"name": "angles", "label": "卡尺角度", "type": "float_list", "unit": "rad"},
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
    valid = (rows >= 0) & (rows <= h - 1) & (cols >= 0) & (cols <= w - 1)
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


def _smooth(prof, sigma):
    if sigma <= 0.0:
        return prof.astype(np.float64, copy=True)
    rad = int(math.ceil(3.0 * sigma))
    if rad > 500:
        raise ValueError("sigma 过大")
    offs = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-(offs * offs) / (2.0 * sigma * sigma))
    k /= k.sum()
    pad = np.pad(prof.astype(np.float64), ((0, 0), (rad, rad)), mode="edge")
    out = np.zeros_like(prof, dtype=np.float64)
    m = prof.shape[1]
    for i, ki in enumerate(k):
        out += ki * pad[:, i:i + m]
    return out


def _kasa(x, y):
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r2 = float(sol[2]) + cx * cx + cy * cy
    return cx, cy, math.sqrt(max(r2, 0.0))


def _gauss_newton(x, y, cx, cy, r, iters=6):
    for _ in range(iters):
        dx = x - cx
        dy = y - cy
        d = np.maximum(np.hypot(dx, dy), 1e-12)
        res = d - r
        J = np.column_stack([-dx / d, -dy / d, -np.ones_like(d)])
        try:
            delta, *_ = np.linalg.lstsq(J, -res, rcond=None)
        except Exception:
            break
        cx += float(delta[0])
        cy += float(delta[1])
        r += float(delta[2])
        if float(np.max(np.abs(delta))) < 1e-10:
            break
    return cx, cy, max(r, 0.0)


def _fit_circle(x, y, fit_method):
    if fit_method == "min_enclosing" and _cv2 is not None:
        (cx, cy), r = _cv2.minEnclosingCircle(np.column_stack([x, y]).astype(np.float32))
        cx, cy, r = float(cx), float(cy), float(r)
        return cx, cy, r, np.ones(x.size, dtype=bool)
    if fit_method == "fit_ellipse" and _cv2 is not None and x.size >= 5:
        (cx, cy), (d1, d2), _ = _cv2.fitEllipse(np.column_stack([x, y]).astype(np.float32))
        r = (float(d1) + float(d2)) / 4.0
        return float(cx), float(cy), r, np.ones(x.size, dtype=bool)
    cx, cy, r = _kasa(x, y)
    cx, cy, r = _gauss_newton(x, y, cx, cy, r)
    keep = np.ones(x.size, dtype=bool)
    if x.size >= 5:
        resid = np.abs(np.hypot(x - cx, y - cy) - r)
        med = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med))) * 1.4826
        lim = max(3.0 * max(mad, 0.05), 0.5)
        keep2 = resid <= lim
        if 3 <= int(keep2.sum()) < x.size:
            cx, cy, r = _kasa(x[keep2], y[keep2])
            cx, cy, r = _gauss_newton(x[keep2], y[keep2], cx, cy, r)
            keep = keep2
    return cx, cy, max(r, 0.0), keep


def visionai_find_circle_cal(iconic_in, control_in=None):
    defaults = {c["name"]: c.get("default") for c in OP_SPEC["control_in"]}
    p = _merge_control(control_in, defaults)
    img = _get_gray(iconic_in)
    h, w = img.shape

    cr = _as_float(p["center_row"], "center_row")
    cc = _as_float(p["center_col"], "center_col")
    rad = _as_float(p["radius"], "radius")
    cal_len = _as_float(p["caliper_length"], "caliper_length")
    num = _as_int(p["caliper_num"], "caliper_num")
    sigma = _as_float(p["sigma"], "sigma")
    thr = _as_float(p["threshold"], "threshold")
    gray_thr = _as_float(p["gray_threshold"], "gray_threshold")
    edge_mode = p["edge_mode"]
    polarity = p["polarity"]
    select = p["select"]
    fit_method = p["fit_method"]

    if rad <= 0.0:
        raise ValueError("radius 必须 > 0")
    if cal_len < 1.0:
        raise ValueError("caliper_length 必须 >= 1")
    if not (4 <= num <= 720):
        raise ValueError("caliper_num 必须在 4~720 之间")
    if sigma < 0.0:
        raise ValueError("sigma 必须 >= 0")
    if thr < 0.0:
        raise ValueError("threshold 必须 >= 0")
    if not (0.0 <= gray_thr <= 255.0):
        raise ValueError("gray_threshold 必须在 0~255 之间")
    if edge_mode not in ("gradient", "threshold"):
        raise ValueError("edge_mode 非法")
    if polarity not in ("all", "positive", "negative"):
        raise ValueError("polarity 非法")
    if select not in ("nearest", "strongest", "first", "last"):
        raise ValueError("select 非法")
    if fit_method not in ("least_squares", "min_enclosing", "fit_ellipse"):
        raise ValueError("fit_method 非法")

    r_min = rad - cal_len / 2.0
    r_max = rad + cal_len / 2.0
    if r_min < 0.0:
        raise ValueError("radial range exceeds center: radius - caliper_length/2 < 0")
    if cr - r_max < 0.0 or cr + r_max > h - 1 or cc - r_max < 0.0 or cc + r_max > w - 1:
        raise ValueError("圆卡尺采样范围超出图像")

    M = max(3, int(math.ceil(cal_len)) + 1)
    spacing = (r_max - r_min) / (M - 1)
    theta = (2.0 * math.pi) * np.arange(num, dtype=np.float64) / num
    rvals = r_min + np.arange(M, dtype=np.float64) * spacing
    rows_s = cr + np.sin(theta)[:, None] * rvals[None, :]
    cols_s = cc + np.cos(theta)[:, None] * rvals[None, :]
    prof = _bilinear(img, rows_s, cols_s).astype(np.float64)

    if edge_mode == "gradient":
        sm = _smooth(prof, sigma)
        d = np.zeros_like(sm)
        d[:, 1:-1] = (sm[:, 2:] - sm[:, :-2]) * 0.5
        d[:, 0] = sm[:, 1] - sm[:, 0]
        d[:, -1] = sm[:, -1] - sm[:, -2]
        dm = d[:, :-2]
        d0 = d[:, 1:-1]
        dr_ = d[:, 2:]
        if polarity == "positive":
            sign_ok = d0 > 0
        elif polarity == "negative":
            sign_ok = d0 < 0
        else:
            sign_ok = np.ones_like(d0, dtype=bool)
        is_ext = ((d0 > dm) & (d0 >= dr_)) | ((d0 < dm) & (d0 <= dr_))
        cand = np.zeros_like(d, dtype=bool)
        cand[:, 1:-1] = sign_ok & is_ext & (np.abs(d0) > thr)
        valid = cand.any(axis=1)
        idx = np.zeros(num, dtype=np.int64)
        delta = np.zeros(num, dtype=np.float64)
        center_idx = (M - 1) / 2.0
        for i in np.flatnonzero(valid):
            js = np.flatnonzero(cand[i])
            if select == "first":
                j = int(js[0])
            elif select == "last":
                j = int(js[-1])
            elif select == "strongest":
                j = int(js[int(np.argmax(np.abs(d[i, js])))])
            else:
                j = int(js[int(np.argmin(np.abs(js - center_idx)))])
            idx[i] = j
            if 1 <= j <= M - 2:
                denom = d[i, j - 1] - 2.0 * d[i, j] + d[i, j + 1]
                if abs(denom) > 1e-12:
                    delta[i] = float(np.clip(0.5 * (d[i, j - 1] - d[i, j + 1]) / denom, -0.5, 0.5))
        pos_idx = idx.astype(np.float64) + delta
    else:
        if polarity == "positive":
            cross = (prof[:, 1:] >= gray_thr) & (prof[:, :-1] < gray_thr)
        elif polarity == "negative":
            cross = (prof[:, 1:] <= gray_thr) & (prof[:, :-1] > gray_thr)
        else:
            cross = (prof[:, 1:] >= gray_thr) != (prof[:, :-1] >= gray_thr)
        valid = cross.any(axis=1)
        j = np.argmax(cross, axis=1)
        j = np.where(valid, j, 0)
        p0 = prof[np.arange(num), j]
        p1 = prof[np.arange(num), j + 1]
        denom = p1 - p0
        t = np.zeros(num, dtype=np.float64)
        nz = np.abs(denom) > 1e-12
        t[nz] = np.clip((gray_thr - p0[nz]) / denom[nz], 0.0, 1.0)
        pos_idx = j.astype(np.float64) + t

    r_found = r_min + pos_idx * spacing
    rows_f = cr + np.sin(theta) * r_found
    cols_f = cc + np.cos(theta) * r_found

    rows_out = rows_f[valid]
    cols_out = cols_f[valid]
    ang_out = theta[valid]
    if rows_out.size < 3:
        return {
            "iconic_out": {"contour": {"schema": "visionai.contour/1", "contours": []}},
            "control_out": {
                "found": 0, "row": 0.0, "col": 0.0, "radius": 0.0, "residual_rms": 0.0,
                "point_count": int(rows_out.size), "inlier_count": 0,
                "rows": [float(v) for v in rows_out], "cols": [float(v) for v in cols_out],
                "angles": [float(v) for v in ang_out],
            },
        }

    cx, cy, rad_fit, keep = _fit_circle(cols_out, rows_out, fit_method)
    resid = np.hypot(cols_out - cx, rows_out - cy) - rad_fit
    rms = float(np.sqrt(np.mean(resid * resid)))
    return {
        "iconic_out": {
            "contour": {"schema": "visionai.contour/1",
                        "contours": [{"row": rows_out.astype(np.float64), "col": cols_out.astype(np.float64)}]}
        },
        "control_out": {
            "found": 1,
            "row": float(cy),
            "col": float(cx),
            "radius": float(rad_fit),
            "residual_rms": rms,
            "point_count": int(rows_out.size),
            "inlier_count": int(keep.sum()),
            "rows": [float(v) for v in rows_out],
            "cols": [float(v) for v in cols_out],
            "angles": [float(v) for v in ang_out],
        },
    }


if __name__ == "__main__":
    yy, xx = np.mgrid[0:256, 0:256]
    img = np.clip(128.0 + 120.0 * (np.hypot(yy - 128.3, xx - 127.7) - 80.0), 0, 255).astype(np.uint8)
    bus = {"image": {"schema": "visionai.image/1", "width": 256, "height": 256, "channels": 1, "dtype": "byte", "data": img}}
    r = visionai_find_circle_cal(bus, {"center_row": 128, "center_col": 128, "radius": 80, "caliper_length": 20})
    print(r["control_out"]["found"], r["control_out"]["row"], r["control_out"]["col"], r["control_out"]["radius"])
