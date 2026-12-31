# -*- coding: utf-8 -*-
"""visionai_traj_ext_edge — 轨迹中线双侧卡尺找边（对标 VisionDiscovery_2d TrajectoryDetection，亚像素梯度/阈值双模式）。

数据契约:
  输入: image (visionai.image/1, uint8 灰度或 3 通道 BGR);
        midline (visionai.contour/1, 取第一条轮廓作为轨迹中线; 空轮廓 -> count=0)
  参数:
    step 沿中线采样步长（每隔 step 个点采样，>=1）;
    dir_size 计算切线方向的邻域半宽（>=1）;
    caliper_length 法线单侧搜索长度（>=1 px）;
    min_dist/max_dist 双侧边缘距离过滤（max_dist<=0 表示不限）;
    closed 中线是否闭合（闭合时首尾环绕取邻域）;
    sigma 高斯平滑σ（<=0 不平滑）; threshold 梯度阈值;
    edge_mode: gradient / threshold; gray_threshold threshold 模式灰度阈值;
    polarity: all / positive（暗→亮或正梯度）/ negative（亮→暗或负梯度）。
  输出:
    iconic_out {}; control_out: count, rows1, cols1（-法线侧边缘点）, rows2, cols2（+法线侧边缘点）,
    mid_rows, mid_cols（两边缘中点）, distances
  异常: 图像/中线/参数非法 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_traj_ext_edge",
    "name_zh": "轨迹边缘检测",
    "category": "轨迹检测",
    "tier": "purejs",
    "iconic_in": [
        {"name": "image", "type": "Image", "required": True},
        {"name": "midline", "type": "Contour", "required": True},
    ],
    "iconic_out": [],
    "control_in": [
        {"name": "step", "label": "采样步长", "type": "int", "min": 1, "max": 1000, "step": 1, "default": 5},
        {"name": "dir_size", "label": "切线邻域半宽", "type": "int", "min": 1, "max": 100, "step": 1, "default": 3},
        {"name": "caliper_length", "label": "法线卡尺长度", "type": "float", "min": 1, "max": 1000, "step": 1, "default": 20.0, "unit": "px"},
        {"name": "min_dist", "label": "最小边缘距离", "type": "float", "min": 0, "max": 10000, "step": 0.5, "default": 0.0, "unit": "px"},
        {"name": "max_dist", "label": "最大边缘距离(0=不限)", "type": "float", "min": 0, "max": 10000, "step": 0.5, "default": 0.0, "unit": "px"},
        {"name": "closed", "label": "中线闭合", "type": "bool", "default": False},
        {"name": "sigma", "label": "高斯平滑σ", "type": "float", "min": 0, "max": 20, "step": 0.1, "default": 1.0},
        {"name": "threshold", "label": "梯度阈值", "type": "float", "min": 0, "max": 10000, "step": 0.5, "default": 10.0},
        {"name": "edge_mode", "label": "找边模式", "type": "enum", "values": ["gradient", "threshold"], "default": "gradient"},
        {"name": "gray_threshold", "label": "灰度阈值(threshold)", "type": "float", "min": 0, "max": 255, "step": 1, "default": 128.0},
        {"name": "polarity", "label": "极性", "type": "enum", "values": ["all", "positive", "negative"], "default": "all"},
    ],
    "control_out": [
        {"name": "count", "label": "有效边缘对数", "type": "int", "unit": "对"},
        {"name": "rows1", "label": "边缘1行坐标", "type": "float_list", "unit": "px"},
        {"name": "cols1", "label": "边缘1列坐标", "type": "float_list", "unit": "px"},
        {"name": "rows2", "label": "边缘2行坐标", "type": "float_list", "unit": "px"},
        {"name": "cols2", "label": "边缘2列坐标", "type": "float_list", "unit": "px"},
        {"name": "mid_rows", "label": "中点行坐标", "type": "float_list", "unit": "px"},
        {"name": "mid_cols", "label": "中点列坐标", "type": "float_list", "unit": "px"},
        {"name": "distances", "label": "双侧距离", "type": "float_list", "unit": "px"},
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


def _as_bool(v, name):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)) and int(v) in (0, 1):
        return bool(int(v))
    raise ValueError("%s 必须为布尔值" % name)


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


def _get_midline(iconic_in):
    c = iconic_in.get("midline")
    if not isinstance(c, dict) or c.get("schema") != "visionai.contour/1":
        raise ValueError("midline 必须为 visionai.contour/1")
    cs = c.get("contours")
    if not isinstance(cs, list):
        raise ValueError("midline.contours 必须为列表")
    if len(cs) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    c0 = cs[0]
    if not isinstance(c0, dict):
        raise ValueError("midline contour 非法")
    rows = c0.get("row")
    cols = c0.get("col")
    if not isinstance(rows, np.ndarray) or not isinstance(cols, np.ndarray):
        raise ValueError("midline row/col 必须为 ndarray")
    rows = np.asarray(rows, dtype=np.float64).ravel()
    cols = np.asarray(cols, dtype=np.float64).ravel()
    if rows.size != cols.size or rows.size < 2:
        raise ValueError("midline 点数不足或行列长度不一致")
    if not (np.isfinite(rows).all() and np.isfinite(cols).all()):
        raise ValueError("midline 含非有限值")
    return rows, cols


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
    return v00 * (1 - dr) * (1 - dc) + v01 * (1 - dr) * dc + v10 * dr * (1 - dc) + v11 * dr * dc, valid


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


def _first_edge_profiles(prof, spacing, edge_mode, sigma, threshold, gray_thr, polarity):
    """对每条 profile（从中心向外，索引递增）找第一个满足条件的边缘，返回距离与有效掩码。"""
    P, M = prof.shape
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
        cand[:, 1:-1] = sign_ok & is_ext & (np.abs(d0) > threshold)
        # 从中心向外找第一个（索引从 1 开始，跳过 k=0）
        cand[:, 0] = False
        valid = cand.any(axis=1)
        idx = np.argmax(cand, axis=1)
        idx = np.where(valid, idx, 0)
        delta = np.zeros(P, dtype=np.float64)
        good = valid & (idx >= 1) & (idx <= M - 2)
        if good.any():
            ii = idx[good]
            ar = np.arange(P)[good]
            dm_ = d[ar, ii - 1]
            d0_ = d[ar, ii]
            dp_ = d[ar, ii + 1]
            denom = dm_ - 2.0 * d0_ + dp_
            dd = np.zeros_like(d0_)
            nz = np.abs(denom) > 1e-12
            dd[nz] = 0.5 * (dm_[nz] - dp_[nz]) / denom[nz]
            delta[good] = np.clip(dd, -0.5, 0.5)
        return (idx.astype(np.float64) + delta) * spacing, valid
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
        p0 = prof[np.arange(P), j]
        p1 = prof[np.arange(P), j + 1]
        denom = p1 - p0
        t = np.zeros(P, dtype=np.float64)
        nz = np.abs(denom) > 1e-12
        t[nz] = np.clip((gray_thr - p0[nz]) / denom[nz], 0.0, 1.0)
        return (j.astype(np.float64) + t) * spacing, valid


def visionai_traj_ext_edge(iconic_in, control_in=None):
    defaults = {c["name"]: c.get("default") for c in OP_SPEC["control_in"]}
    p = _merge_control(control_in, defaults)
    img = _get_gray(iconic_in)
    h, w = img.shape
    rows, cols = _get_midline(iconic_in)
    step = _as_int(p["step"], "step")
    dir_size = _as_int(p["dir_size"], "dir_size")
    cal_len = _as_float(p["caliper_length"], "caliper_length")
    min_dist = _as_float(p["min_dist"], "min_dist")
    max_dist = _as_float(p["max_dist"], "max_dist")
    closed = _as_bool(p["closed"], "closed")
    sigma = _as_float(p["sigma"], "sigma")
    thr = _as_float(p["threshold"], "threshold")
    edge_mode = p["edge_mode"]
    gray_thr = _as_float(p["gray_threshold"], "gray_threshold")
    polarity = p["polarity"]

    if step < 1:
        raise ValueError("step 必须 >= 1")
    if dir_size < 1:
        raise ValueError("dir_size 必须 >= 1")
    if cal_len < 1.0:
        raise ValueError("caliper_length 必须 >= 1")
    if cal_len > max(h, w) * 2.0:
        raise ValueError("caliper_length 超出图像范围")
    if min_dist < 0.0 or max_dist < 0.0:
        raise ValueError("min_dist/max_dist 不能为负")
    if max_dist > 0.0 and max_dist < min_dist:
        raise ValueError("max_dist 必须 >= min_dist 或为 0")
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

    N = rows.size
    if N == 0:
        return {"iconic_out": {}, "control_out": {
            "count": 0, "rows1": [], "cols1": [], "rows2": [], "cols2": [],
            "mid_rows": [], "mid_cols": [], "distances": []}}
    idx = np.arange(0, N, step, dtype=np.int64)
    if closed:
        iL = (idx - dir_size) % N
        iR = (idx + dir_size) % N
    else:
        iL = np.clip(idx - dir_size, 0, N - 1)
        iR = np.clip(idx + dir_size, 0, N - 1)
    tr = rows[iR] - rows[iL]
    tc = cols[iR] - cols[iL]
    norm = np.hypot(tr, tc)
    ok = norm > 1e-12
    if not ok.any():
        return {"iconic_out": {}, "control_out": {
            "count": 0, "rows1": [], "cols1": [], "rows2": [], "cols2": [],
            "mid_rows": [], "mid_cols": [], "distances": []}}
    nr = np.zeros_like(norm)
    nc = np.zeros_like(norm)
    nr[ok] = -tc[ok] / norm[ok]
    nc[ok] = tr[ok] / norm[ok]
    idx_ok = idx[ok]
    nr = nr[ok]
    nc = nc[ok]
    cr = rows[idx_ok]
    cc = cols[idx_ok]

    M = max(3, int(math.ceil(cal_len)) + 1)
    spacing = cal_len / (M - 1)
    kvals = np.arange(M, dtype=np.float64) * spacing
    # +normal 侧（侧 2）
    r2 = cr[:, None] + nr[:, None] * kvals[None, :]
    c2 = cc[:, None] + nc[:, None] * kvals[None, :]
    prof2, val2 = _bilinear(img, r2, c2)
    prof2 = prof2.astype(np.float64)
    val2_all = val2.all(axis=1)
    d2, v2 = _first_edge_profiles(prof2, spacing, edge_mode, sigma, thr, gray_thr, polarity)
    v2 &= val2_all
    # -normal 侧（侧 1）
    r1 = cr[:, None] - nr[:, None] * kvals[None, :]
    c1 = cc[:, None] - nc[:, None] * kvals[None, :]
    prof1, val1 = _bilinear(img, r1, c1)
    prof1 = prof1.astype(np.float64)
    val1_all = val1.all(axis=1)
    d1, v1 = _first_edge_profiles(prof1, spacing, edge_mode, sigma, thr, gray_thr, polarity)
    v1 &= val1_all

    valid = v1 & v2
    dist = d1 + d2
    if min_dist > 0.0:
        valid &= dist >= min_dist
    if max_dist > 0.0:
        valid &= dist <= max_dist
    if not valid.any():
        return {"iconic_out": {}, "control_out": {
            "count": 0, "rows1": [], "cols1": [], "rows2": [], "cols2": [],
            "mid_rows": [], "mid_cols": [], "distances": []}}

    cr_v = cr[valid]; cc_v = cc[valid]; nr_v = nr[valid]; nc_v = nc[valid]
    d1_v = d1[valid]; d2_v = d2[valid]; dist_v = dist[valid]
    r1_v = cr_v - nr_v * d1_v
    c1_v = cc_v - nc_v * d1_v
    r2_v = cr_v + nr_v * d2_v
    c2_v = cc_v + nc_v * d2_v
    mid_r = (r1_v + r2_v) * 0.5
    mid_c = (c1_v + c2_v) * 0.5
    return {
        "iconic_out": {},
        "control_out": {
            "count": int(dist_v.size),
            "rows1": [float(v) for v in r1_v],
            "cols1": [float(v) for v in c1_v],
            "rows2": [float(v) for v in r2_v],
            "cols2": [float(v) for v in c2_v],
            "mid_rows": [float(v) for v in mid_r],
            "mid_cols": [float(v) for v in mid_c],
            "distances": [float(v) for v in dist_v],
        },
    }


if __name__ == "__main__":
    yy, xx = np.mgrid[0:200, 0:200]
    img = np.where((yy >= 90) & (yy <= 100), 255, 0).astype(np.uint8)
    bus = {"image": {"schema": "visionai.image/1", "width": 200, "height": 200, "channels": 1, "dtype": "byte", "data": img}}
    mid = {"schema": "visionai.contour/1", "contours": [{"row": np.full(100, 95.0), "col": np.arange(20, 120, dtype=np.float64)}]}
    bus["midline"] = mid
    r = visionai_traj_ext_edge(bus, {"step": 5, "caliper_length": 20})
    print(r["control_out"]["count"], r["control_out"]["distances"][:3])
