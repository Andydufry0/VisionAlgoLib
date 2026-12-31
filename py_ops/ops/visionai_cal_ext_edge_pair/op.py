# -*- coding: utf-8 -*-
"""visionai_cal_ext_edge_pair — 卡尺成对边缘检测（对标 Halcon measure_pairs）。

数据契约:
  输入: image (visionai.image/1, 单通道灰度); caliper (visionai.caliper/1)
  参数: sigma/threshold/transition/select 同 cal_ext_edge
  语义: 与 cal_ext_edge 相同提取 profile → 高斯平滑 → 一阶导极值;
        按幅值符号交替配对（相邻两条符号相反边缘组成一对，0 视作非正）;
        再按 transition 过滤（positive 保留首边缘上升的对，negative 保留下降）与 select;
        输出每组: row_begin/col_begin/amp_first, row_end/col_end/amp_second,
        pair_width = pos_end - pos_begin,
        pair_size[i] = 第 i+1 对起始位置 - 第 i 对结束位置（最后一对为 0）
  输出: iconic_out {}; control_out {count,row_begin,col_begin,amp_first,row_end,col_end,
        amp_second,pair_width,pair_size}
  异常: 图像/卡尺/参数非法、图像尺寸不匹配、矩形越界 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_cal_ext_edge_pair",
    "name_zh": "卡尺成对边缘检测",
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
        {"name": "count", "label": "边缘对数量", "type": "int", "unit": "对"},
        {"name": "row_begin", "label": "起始边缘行", "type": "float_list", "unit": "px"},
        {"name": "col_begin", "label": "起始边缘列", "type": "float_list", "unit": "px"},
        {"name": "amp_first", "label": "起始边缘幅值", "type": "float_list"},
        {"name": "row_end", "label": "结束边缘行", "type": "float_list", "unit": "px"},
        {"name": "col_end", "label": "结束边缘列", "type": "float_list", "unit": "px"},
        {"name": "amp_second", "label": "结束边缘幅值", "type": "float_list"},
        {"name": "pair_width", "label": "对内宽度", "type": "float_list", "unit": "px"},
        {"name": "pair_size", "label": "对外间距", "type": "float_list", "unit": "px"},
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


def _pair_edges(pos, amp):
    b = []
    e = []
    prev = -1
    for i in range(pos.size):
        if prev < 0:
            prev = i
            continue
        if (amp[prev] > 0) != (amp[i] > 0):
            b.append(prev)
            e.append(i)
            prev = -1
        else:
            prev = i
    return np.asarray(b, dtype=np.int64), np.asarray(e, dtype=np.int64)


def visionai_cal_ext_edge_pair(iconic_in, control_in=None):
    """卡尺成对边缘检测（正负交替配对 + 内宽/外宽）。"""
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
    bi, ei = _pair_edges(pos, amp)
    if transition != "all":
        sign = 1 if transition == "positive" else -1
        keep = (amp[bi] > 0) if sign > 0 else (amp[bi] < 0)
        bi = bi[keep]
        ei = ei[keep]
    if bi.size > 0:
        if select == "first":
            bi = bi[:1]
            ei = ei[:1]
        elif select == "last":
            bi = bi[-1:]
            ei = ei[-1:]
    n = int(bi.size)
    L1 = int(math.floor(l1))
    ur = math.sin(phi)
    uc = math.cos(phi)

    def to_pt(p_arr):
        s = p_arr - L1
        return row + s * ur, col + s * uc

    rb, cb = to_pt(pos[bi]) if n else (np.empty(0), np.empty(0))
    re_, ce = to_pt(pos[ei]) if n else (np.empty(0), np.empty(0))
    af = amp[bi] if n else np.empty(0)
    as_ = amp[ei] if n else np.empty(0)
    pw = (pos[ei] - pos[bi]) if n else np.empty(0)
    ps = np.zeros(n, dtype=np.float64)
    if n > 1:
        ps[:-1] = pos[bi[1:]] - pos[ei[:-1]]
    return {
        "iconic_out": {},
        "control_out": {
            "count": n,
            "row_begin": [float(v) for v in rb],
            "col_begin": [float(v) for v in cb],
            "amp_first": [float(v) for v in af],
            "row_end": [float(v) for v in re_],
            "col_end": [float(v) for v in ce],
            "amp_second": [float(v) for v in as_],
            "pair_width": [float(v) for v in pw],
            "pair_size": [float(v) for v in ps],
        },
    }


if __name__ == "__main__":
    img = np.zeros((100, 100), dtype=np.uint8)
    img[:, 30:70] = 255
    bus = {"image": {"schema": "visionai.image/1", "width": 100, "height": 100,
                     "channels": 1, "dtype": "byte", "data": img},
           "caliper": {"schema": "visionai.caliper/1", "row": 50.0, "col": 50.0, "phi": 0.0,
                       "length1": 40.0, "length2": 5.0, "width": 100, "height": 100,
                       "interpolation": "bilinear"}}
    o = visionai_cal_ext_edge_pair(bus, {"sigma": 1.0, "threshold": 10.0})
    co = o["control_out"]
    assert co["count"] == 1
    assert abs(co["pair_width"][0] - 40.0) < 1.0 and co["pair_size"][0] == 0.0
    print("visionai_cal_ext_edge_pair self-test OK")
