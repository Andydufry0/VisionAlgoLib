# -*- coding: utf-8 -*-
"""visionai_cal_ext_edge — 卡尺边缘检测（对标 Halcon measure_pos）。

数据契约:
  输入: image (visionai.image/1, 单通道灰度, dtype ∈ byte/uint2/int2/real);
        caliper (visionai.caliper/1, 由 crt_cal_rrect 生成; width/height 须与图像一致)
  参数: sigma 高斯平滑标准差（<=0 等价不平滑）; threshold 一阶导数幅值阈值（可负）;
        transition ∈ {'all','positive','negative'}（positive=沿扫描方向灰度上升）;
        select ∈ {'all','first','last'}
  语义: 沿主轴 (sinφ,cosφ) 以 1px 步长取 profile（长 n1=2*floor(L1)+1）,
        每个采样点取垂直方向 (cosφ,-sinφ) 上 t∈[-floor(L2),floor(L2)] 的灰度均值;
        高斯平滑（边界反射）→ 一阶中心差分 → 带符号导数局部极值（|d|>threshold）;
        抛物线插值求亚像素位置; amplitude=带符号导数极值;
        输出 row_edges/col_edges/amplitude/distance（distance[0]=0，
        distance[i]=pos[i]-pos[i-1]，共 count 个）
  输出: iconic_out {}; control_out {count,row_edges,col_edges,amplitude,distance}
  异常: 图像/卡尺/参数非法、图像尺寸不匹配、矩形越界 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_cal_ext_edge",
    "name_zh": "卡尺边缘检测",
    "category": "卡尺测量",
    "tier": "purejs",
    "iconic_in": [
        {"name": "image", "type": "Image", "required": True},
        {"name": "caliper", "type": "Caliper", "required": True},
    ],
    "iconic_out": [],
    "control_in": [
        {"name": "sigma", "label": "高斯平滑σ", "type": "float", "min": 0, "max": 50,
         "step": 0.1, "default": 1.0},
        {"name": "threshold", "label": "导数阈值", "type": "float", "min": 0, "max": 1e6,
         "step": 1, "default": 10.0},
        {"name": "transition", "label": "边缘极性", "type": "enum",
         "values": ["all", "positive", "negative"], "default": "all"},
        {"name": "select", "label": "选择方式", "type": "enum",
         "values": ["all", "first", "last"], "default": "all"},
    ],
    "control_out": [
        {"name": "count", "label": "边缘数量", "type": "int", "unit": "个"},
        {"name": "row_edges", "label": "边缘行坐标", "type": "float_list", "unit": "px"},
        {"name": "col_edges", "label": "边缘列坐标", "type": "float_list", "unit": "px"},
        {"name": "amplitude", "label": "带符号幅值", "type": "float_list"},
        {"name": "distance", "label": "相邻边缘距离", "type": "float_list", "unit": "px"},
    ],
}

_DTYPE_TO_NP = {"byte": np.uint8, "uint2": np.uint16, "int2": np.int16, "real": np.float32}
_MAX_LEN = 1e7
_MAX_SAMPLES = 4000000


def _as_float(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    f = float(v)
    if not math.isfinite(f):
        raise ValueError("%s 必须为有限数" % name)
    return f


def _as_int(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise ValueError("%s 必须为整数" % name)
    return int(v)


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


def _get_image_gray(iconic_in, key="image"):
    if not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    img = iconic_in.get(key)
    if not isinstance(img, dict):
        raise ValueError("缺少图像输入 %s" % key)
    if img.get("schema") != "visionai.image/1":
        raise ValueError("image schema 必须为 visionai.image/1")
    data = img.get("data")
    if not isinstance(data, np.ndarray):
        raise ValueError("image.data 必须是 numpy.ndarray")
    if img.get("channels") != 1:
        raise ValueError("卡尺仅支持单通道灰度图像")
    if data.ndim != 2:
        raise ValueError("单通道图像 data 必须是 2D")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("图像为空")
    dt_name = img.get("dtype")
    if dt_name not in _DTYPE_TO_NP or data.dtype != _DTYPE_TO_NP[dt_name]:
        raise ValueError("图像 dtype 非法或与 data 不一致")
    h, w = data.shape
    try:
        ok = int(img.get("height")) == h and int(img.get("width")) == w
    except Exception:
        ok = False
    if not ok:
        raise ValueError("图像 width/height 与 data 形状不一致")
    return img, data, dt_name


def _get_caliper(iconic_in, key="caliper"):
    if not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    c = iconic_in.get(key)
    if not isinstance(c, dict) or c.get("schema") != "visionai.caliper/1":
        raise ValueError("缺少或非法 caliper 输入 %s" % key)
    row = _as_float(c.get("row"), "caliper.row")
    col = _as_float(c.get("col"), "caliper.col")
    phi = _as_float(c.get("phi"), "caliper.phi")
    l1 = _as_float(c.get("length1"), "caliper.length1")
    l2 = _as_float(c.get("length2"), "caliper.length2")
    if l1 < 0 or l2 < 0:
        raise ValueError("测量矩形半长/半宽必须 >= 0")
    if l1 > _MAX_LEN or l2 > _MAX_LEN:
        raise ValueError("测量矩形尺寸过大")
    width = _as_int(c.get("width"), "caliper.width")
    height = _as_int(c.get("height"), "caliper.height")
    if width <= 0 or height <= 0:
        raise ValueError("卡尺图像尺寸必须 > 0")
    interp = c.get("interpolation")
    if interp not in ("nearest_neighbor", "bilinear"):
        raise ValueError("caliper.interpolation 非法")
    return row, col, phi, l1, l2, width, height, interp


def _check_rect_in_image(row, col, phi, l1, l2, width, height):
    L1 = int(math.floor(l1))
    L2 = int(math.floor(l2))
    ur = math.sin(phi)
    uc = math.cos(phi)
    vr = math.cos(phi)
    vc = -math.sin(phi)
    for s in (-L1, L1):
        for t in (-L2, L2):
            pr = row + s * ur + t * vr
            pc = col + s * uc + t * vc
            if not (pr >= -0.5 and pr <= height - 0.5 and pc >= -0.5 and pc <= width - 0.5):
                raise ValueError("测量矩形超出图像范围")


def _extract_profile(data, row, col, phi, l1, l2, interp):
    h, w = data.shape
    L1 = int(math.floor(l1))
    L2 = int(math.floor(l2))
    n1 = 2 * L1 + 1
    n2 = 2 * L2 + 1
    if n1 * n2 > _MAX_SAMPLES:
        raise ValueError("测量矩形采样点数过大")
    ur = math.sin(phi)
    uc = math.cos(phi)
    vr = math.cos(phi)
    vc = -math.sin(phi)
    s = np.arange(-L1, L1 + 1, dtype=np.float64)[:, None]
    t = np.arange(-L2, L2 + 1, dtype=np.float64)[None, :]
    pr = row + s * ur + t * vr
    pc = col + s * uc + t * vc
    if interp == "nearest_neighbor":
        ir = np.floor(pr + 0.5).astype(np.int64)
        ic = np.floor(pc + 0.5).astype(np.int64)
        valid = (ir >= 0) & (ir < h) & (ic >= 0) & (ic < w)
        ir_s = np.clip(ir, 0, h - 1)
        ic_s = np.clip(ic, 0, w - 1)
        vals = data[ir_s, ic_s].astype(np.float64)
        cnt = valid.sum(axis=1)
        sums = np.where(valid, vals, 0.0).sum(axis=1)
    else:
        valid = (pr >= -0.5) & (pr <= h - 0.5) & (pc >= -0.5) & (pc <= w - 0.5)
        pr_s = np.where(valid, pr, 0.0)
        pc_s = np.where(valid, pc, 0.0)
        r0 = np.floor(pr_s).astype(np.int64)
        c0 = np.floor(pc_s).astype(np.int64)
        r1 = np.minimum(r0 + 1, h - 1)
        c1 = np.minimum(c0 + 1, w - 1)
        rr = np.maximum(r0, 0)
        cc = np.maximum(c0, 0)
        fr = pr_s - r0
        fc = pc_s - c0
        p00 = data[rr, cc].astype(np.float64)
        p01 = data[rr, c1].astype(np.float64)
        p10 = data[r1, cc].astype(np.float64)
        p11 = data[r1, c1].astype(np.float64)
        v = (p00 * (1.0 - fr) * (1.0 - fc) +
             p01 * (1.0 - fr) * fc +
             p10 * fr * (1.0 - fc) +
             p11 * fr * fc)
        cnt = valid.sum(axis=1)
        sums = np.where(valid, v, 0.0).sum(axis=1)
    return np.where(cnt > 0, sums / np.maximum(cnt, 1), 0.0)


def _smooth_profile(prof, sigma):
    n = prof.size
    if sigma <= 0.0:
        return prof.copy()
    if sigma < 1e-150:
        raise ValueError("sigma 过小")
    rad = int(math.ceil(3.0 * sigma))
    if rad <= 0:
        return prof.copy()
    if rad > 100000:
        raise ValueError("sigma 过大")
    if n == 1:
        return prof.copy()
    offs = np.arange(-rad, rad + 1, dtype=np.float64)
    kernel = np.exp(-(offs * offs) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    p = 2 * n - 2
    idx = np.arange(n, dtype=np.int64)[:, None] + np.arange(-rad, rad + 1, dtype=np.int64)[None, :]
    idx = ((idx % p) + p) % p
    idx = np.where(idx < n, idx, p - idx)
    return prof[idx] @ kernel


def _detect_edges(prof, threshold):
    n = prof.size
    if n < 4:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    d = np.zeros(n, dtype=np.float64)
    d[1:-1] = (prof[2:] - prof[:-2]) * 0.5
    dm = d[1:n - 2]
    dl = d[0:n - 3]
    dr = d[2:n - 1]
    absdm = np.abs(dm)
    is_max = (dm > dl) & (dm >= dr) & (absdm > threshold)
    is_min = (dm < dl) & (dm <= dr) & (absdm > threshold)
    mask = is_max | is_min
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    a = dm[idx]
    l = dl[idx]
    r = dr[idx]
    denom = l - 2.0 * a + r
    ok = np.abs(denom) > 1e-12
    delta = np.zeros(idx.size, dtype=np.float64)
    amp = a.copy()
    if ok.any():
        lo = l[ok]
        ao = a[ok]
        ro = r[ok]
        dlt = 0.5 * (lo - ro) / denom[ok]
        dlt = np.clip(dlt, -1.0, 1.0)
        delta[ok] = dlt
        amp[ok] = ao - 0.25 * (lo - ro) * dlt
    pos = (idx + 1).astype(np.float64) + delta
    return pos, amp


def _filter_select(pos, amp, transition, select):
    if transition == "positive":
        m = amp > 0
    elif transition == "negative":
        m = amp < 0
    else:
        m = None
    if m is not None:
        pos = pos[m]
        amp = amp[m]
    if pos.size > 0:
        if select == "first":
            pos = pos[:1]
            amp = amp[:1]
        elif select == "last":
            pos = pos[-1:]
            amp = amp[-1:]
    return pos, amp


def visionai_cal_ext_edge(iconic_in, control_in=None):
    """卡尺边缘检测（profile → 高斯平滑 → 一阶导极值 + 抛物线亚像素）。"""
    p = _merge_control(control_in, {
        "sigma": 1.0, "threshold": 10.0, "transition": "all", "select": "all",
    })
    sigma = _as_float(p["sigma"], "sigma")
    threshold = _as_float(p["threshold"], "threshold")
    transition = p["transition"]
    select = p["select"]
    if transition not in ("all", "positive", "negative"):
        raise ValueError("transition 仅支持 'all'/'positive'/'negative'")
    if select not in ("all", "first", "last"):
        raise ValueError("select 仅支持 'all'/'first'/'last'")
    _, data, _ = _get_image_gray(iconic_in, "image")
    row, col, phi, l1, l2, width, height, interp = _get_caliper(iconic_in, "caliper")
    h, w = data.shape
    if w != width or h != height:
        raise ValueError("图像尺寸与测量句柄定义不一致")
    _check_rect_in_image(row, col, phi, l1, l2, width, height)
    prof = _extract_profile(data, row, col, phi, l1, l2, interp)
    sm = _smooth_profile(prof, sigma)
    pos, amp = _detect_edges(sm, threshold)
    pos, amp = _filter_select(pos, amp, transition, select)
    n = int(pos.size)
    L1 = int(math.floor(l1))
    ur = math.sin(phi)
    uc = math.cos(phi)
    s = pos - L1
    rows = row + s * ur
    cols = col + s * uc
    dist = np.zeros(n, dtype=np.float64)
    if n > 1:
        dist[1:] = pos[1:] - pos[:-1]
    return {
        "iconic_out": {},
        "control_out": {
            "count": n,
            "row_edges": [float(v) for v in rows],
            "col_edges": [float(v) for v in cols],
            "amplitude": [float(v) for v in amp],
            "distance": [float(v) for v in dist],
        },
    }


if __name__ == "__main__":
    img = np.zeros((100, 100), dtype=np.uint8)
    img[:, 50:] = 255
    bus = {"image": {"schema": "visionai.image/1", "width": 100, "height": 100,
                     "channels": 1, "dtype": "byte", "data": img},
           "caliper": {"schema": "visionai.caliper/1", "row": 50.0, "col": 50.0, "phi": 0.0,
                       "length1": 30.0, "length2": 5.0, "width": 100, "height": 100,
                       "interpolation": "bilinear"}}
    o = visionai_cal_ext_edge(bus, {"sigma": 1.0, "threshold": 10.0})
    assert o["control_out"]["count"] == 1
    assert abs(o["control_out"]["col_edges"][0] - 50.0) < 0.6
    assert o["control_out"]["amplitude"][0] > 0
    print("visionai_cal_ext_edge self-test OK")
