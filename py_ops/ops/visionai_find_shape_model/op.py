# -*- coding: utf-8 -*-
"""visionai_find_shape_model — 形状模板匹配（对标 Halcon find_shape_model / EdgeMatchCpp 封装）。

数据契约:
  输入: image (visionai.image/1, byte 8UC1 灰度 / 8UC3 BGR 彩色);
        model (visionai.shape_model/1, 由 crt_shape_model 生成; 缺失/非法 -> ValueError);
        roi 可选 region（多连通域逐包围盒匹配, 输出坐标映射回原图; 空区域 -> 0 条）
  参数: angle_start/angle_extent 弧度（None/NaN 使用建模参数; extent<=0 为单角度）;
        min_score ∈ [0,1] 最低分数; num_matches >= 1; max_overlap ∈ [0,1);
        sub_pixel ∈ {none, interpolation, least_squares}（兼容保留, 取值校验; 输出为像素级）;
        num_levels >= 0（0=全部）; greediness ∈ [0,1]
  语义: 边缘方向余弦匹配（与 C++ EdgeMatch 内核语义对齐, cv2 原生 Sobel/INTER_AREA/cvtColor）:
        灰度化(uint8) → 2×2 均值金字塔(uint8 INTER_AREA) → 粗层 Sobel 单位梯度 →
        角度分层: 粗层步长 = 模型 angle_step 的整数倍（受粗层模板半径约束, 上限 24°）,
        直接取用 crt_shape_model 预生成的每度旋转模板, 全部粗层角度一次性拼成稀疏核矩阵 K,
        与粗层梯度平铺窗口矩阵 P 做 BLAS 批量相关 K@P 得到各角度得分图 →
        逐角度取局部峰（行最大值 + 行内 argmax, 抑制后只重算受影响行）→
        由粗到精逐层位置/角度坐标下降（每层仅计算候选邻域局部梯度块, 全部候选批量打分;
        最粗精化层做 ±粗步长、步距 angle_step 的局部密集角度扫描; 角度步长逐层减半,
        最细层补充细化至不粗于 min(angle_step, 1°); extent<=0 时固定角度只做位置精化;
        收敛到同一峰的候选合并）→ 像素级输出（位置落在半像素网格, 不做亚像素拟合）→
        按分数降序、旋转外框收缩
        max_overlap 去重 → 按 (score desc, row asc, col asc) 输出 (row,col) 为模板中心原图绝对坐标,
        angle 为弧度。
  输出: iconic_out {}; control_out {"count", "rows" float_list, "cols" float_list,
        "angles" float_list, "scores" float_list}
  异常: 图像/句柄/ROI/参数非法 -> ValueError
"""
import math
import threading
import numpy as np

try:  # Gemini 沙箱预装 opencv-python；无 cv2 时走 numpy 等价路径
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None

OP_SPEC = {
    "id": "visionai_find_shape_model",
    "name_zh": "形状模板匹配",
    "category": "形状匹配",
    "tier": "python_only",
    "iconic_in": [
        {"name": "image", "type": "Image", "required": True},
        {"name": "model", "type": "ShapeModel", "required": True},
        {"name": "roi", "type": "Region", "required": False},
    ],
    "iconic_out": [],
    "control_in": [
        {"name": "angle_start", "label": "起始角度", "type": "float", "min": -6.2831853,
         "max": 6.2831853, "step": 0.0174533, "default": None, "unit": "rad"},
        {"name": "angle_extent", "label": "角度范围", "type": "float", "min": 0.0, "max": 12.5663706,
         "step": 0.0174533, "default": None, "unit": "rad"},
        {"name": "min_score", "label": "最低分数", "type": "float", "min": 0.0, "max": 1.0,
         "step": 0.01, "default": 0.5},
        {"name": "num_matches", "label": "最大匹配数", "type": "int", "min": 1, "max": 64,
         "default": 1},
        {"name": "max_overlap", "label": "最大重叠", "type": "float", "min": 0.0, "max": 0.99,
         "step": 0.01, "default": 0.5},
        {"name": "sub_pixel", "label": "亚像素模式", "type": "enum",
         "values": ["interpolation", "least_squares", "none"], "default": "interpolation"},
        {"name": "num_levels", "label": "使用金字塔层数", "type": "int", "min": 0, "max": 16,
         "default": 0},
        {"name": "greediness", "label": "贪婪度", "type": "float", "min": 0.0, "max": 1.0,
         "step": 0.01, "default": 0.9},
    ],
    "control_out": [
        {"name": "count", "label": "匹配数量", "type": "int", "unit": "个"},
        {"name": "rows", "label": "中心行坐标", "type": "float_list", "unit": "px"},
        {"name": "cols", "label": "中心列坐标", "type": "float_list", "unit": "px"},
        {"name": "angles", "label": "匹配角度", "type": "float_list", "unit": "rad"},
        {"name": "scores", "label": "匹配分数", "type": "float_list"},
    ],
}

_MAX_SIDE = 8192
_MAX_PIXELS = 32_000_000
_MAX_ANGLES = 720
_COARSE_POINTS = 96
_COARSE_MAX_DEG = 16.0          # 粗层角度步长上限（度; 最粗精化层做 ±粗步长 密集角度扫描补偿）
_P_CHUNK_BYTES = 48 * 1024 * 1024  # 粗层平铺窗口矩阵分块字节上限（覆盖 360° 全角度单块直出）
_TLS = threading.local()           # 每线程复用粗层相关临时缓冲（避免大数组反复 mmap/缺页）
_BUF_CACHE_MAX = 64 * 1024 * 1024  # 缓冲缓存上限（字节）


def _tls_buf(name, n_floats):
    """取本线程可复用 float32 缓冲（容量不足时扩容; 超过缓存上限则不缓存）。"""
    buf = getattr(_TLS, name, None)
    if buf is not None and buf.size >= n_floats:
        return buf[:n_floats]
    if n_floats * 4 > _BUF_CACHE_MAX:
        return np.empty(n_floats, dtype=np.float32)
    buf = np.empty(n_floats, dtype=np.float32)
    setattr(_TLS, name, buf)
    return buf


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


def _as_int(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise ValueError("%s 必须为整数" % name)
    return int(v)


def _as_float(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    return float(v)


def _get_image(iconic_in, key):
    if not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    img = iconic_in.get(key)
    if not isinstance(img, dict):
        raise ValueError("缺少图像输入 %s" % key)
    if img.get("schema") != "visionai.image/1":
        raise ValueError("%s schema 必须为 visionai.image/1" % key)
    data = img.get("data")
    if not isinstance(data, np.ndarray):
        raise ValueError("%s.data 必须是 numpy.ndarray" % key)
    if img.get("dtype") != "byte" or data.dtype != np.uint8:
        raise ValueError("模板匹配仅支持 byte 8UC1 灰度 / 8UC3 彩色(BGR) 图像")
    ch = img.get("channels")
    if ch == 1:
        if data.ndim != 2:
            raise ValueError("单通道图像 data 必须是 2D")
    elif ch == 3:
        if data.ndim != 3 or data.shape[2] != 3:
            raise ValueError("3 通道图像 data 必须是 (H,W,3)")
    else:
        raise ValueError("模板匹配仅支持 byte 8UC1 灰度 / 8UC3 彩色(BGR) 图像")
    h, w = data.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("图像为空")
    try:
        ok = int(img.get("height")) == h and int(img.get("width")) == w
    except Exception:
        ok = False
    if not ok:
        raise ValueError("图像 width/height 与 data 形状不一致")
    if h > _MAX_SIDE or w > _MAX_SIDE or h * w > _MAX_PIXELS:
        raise ValueError("图像尺寸过大")
    return img, data


def _get_model(iconic_in):
    if not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    m = iconic_in.get("model")
    if m is None:
        raise ValueError("模板句柄无效或已释放")
    if not isinstance(m, dict) or m.get("schema") != "visionai.shape_model/1":
        raise ValueError("模板句柄无效或已释放")
    levels = m.get("levels")
    if not isinstance(levels, list) or len(levels) == 0:
        raise ValueError("模板句柄无效或已释放")
    for lv in levels:
        if not isinstance(lv, dict):
            raise ValueError("模板句柄层级数据非法")
        n = None
        for k in ("dy", "dx", "gx", "gy"):
            a = lv.get(k)
            if not isinstance(a, np.ndarray) or a.ndim != 1:
                raise ValueError("模板句柄层级数组非法")
            if n is None:
                n = a.size
            elif a.size != n:
                raise ValueError("模板句柄层级数组长度不一致")
        if not isinstance(lv.get("w"), (int, np.integer)) or not isinstance(lv.get("h"), (int, np.integer)):
            raise ValueError("模板句柄层级尺寸非法")
        if lv["w"] <= 0 or lv["h"] <= 0 or n == 0:
            raise ValueError("模板句柄层级为空")
    for k in ("angle_start", "angle_extent", "angle_step", "min_contrast"):
        v = m.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or \
                not math.isfinite(float(v)):
            raise ValueError("模板句柄参数非法: %s" % k)
    return m


def _get_roi(iconic_in, key="roi"):
    reg = iconic_in.get(key)
    if reg is None:
        return None
    if not isinstance(reg, dict) or reg.get("schema") != "visionai.region/1":
        raise ValueError("roi schema 必须为 visionai.region/1")
    items = reg.get("items")
    if not isinstance(items, list):
        raise ValueError("region.items 必须是列表")
    out = []
    for it in items:
        if not isinstance(it, dict):
            raise ValueError("region item 必须是 dict")
        r0 = it.get("r0")
        c0 = it.get("c0")
        if isinstance(r0, bool) or not isinstance(r0, (int, np.integer)) or \
           isinstance(c0, bool) or not isinstance(c0, (int, np.integer)):
            raise ValueError("region item r0/c0 必须为整数")
        m = it.get("mask")
        if not isinstance(m, np.ndarray) or m.ndim != 2 or m.dtype != np.uint8:
            raise ValueError("region mask 必须是 uint8 二维数组")
        out.append((int(r0), int(c0), m))
    return out


def _roi_bboxes(roi_items, h, w):
    res = []
    for r0, c0, m in roi_items:
        if m.size == 0:
            continue
        nz = np.nonzero(m)
        if nz[0].size == 0:
            continue
        r1 = max(0, r0 + int(nz[0].min()))
        c1 = max(0, c0 + int(nz[1].min()))
        r2 = min(h - 1, r0 + int(nz[0].max()))
        c2 = min(w - 1, c0 + int(nz[1].max()))
        if r2 < r1 or c2 < c1:
            continue
        res.append((r1, c1, r2, c2))
    return res


def _to_gray8(data, channels):
    """灰度化到 uint8（单通道零拷贝; 金字塔各级按 uint8 INTER_AREA, 精化层局部块再转 float32）。"""
    if channels == 1:
        return data
    if _cv2 is not None:
        # OpenCV 原生 BGR->Gray
        return _cv2.cvtColor(np.ascontiguousarray(data), _cv2.COLOR_BGR2GRAY)
    d = data.astype(np.float32)
    g = d[..., 0] * 0.114 + d[..., 1] * 0.587 + d[..., 2] * 0.299
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def _sobel(im):
    if _cv2 is not None:
        # OpenCV 原生 Sobel（3x3, 反射101边界, 幅值/4 归一到灰度级）
        gx = _cv2.Sobel(im, _cv2.CV_32F, 1, 0, ksize=3, scale=0.25,
                        borderType=_cv2.BORDER_REFLECT_101)
        gy = _cv2.Sobel(im, _cv2.CV_32F, 0, 1, ksize=3, scale=0.25,
                        borderType=_cv2.BORDER_REFLECT_101)
        return gx, gy
    im = im.astype(np.float32)
    p = np.pad(im, 1, mode="reflect")
    gx = ((p[0:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) -
          (p[0:-2, 0:-2] + 2.0 * p[1:-1, 0:-2] + p[2:, 0:-2])) * 0.25
    gy = ((p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) -
          (p[0:-2, 0:-2] + 2.0 * p[0:-2, 1:-1] + p[0:-2, 2:])) * 0.25
    return gx.astype(np.float32), gy.astype(np.float32)


def _down2(im):
    h, w = im.shape
    h2 = h // 2
    w2 = w // 2
    if _cv2 is not None and h2 >= 1 and w2 >= 1:
        # OpenCV 原生 INTER_AREA（2x2 均值, 先裁到偶数尺寸对齐契约; uint8 输入输出 uint8）
        return _cv2.resize(np.ascontiguousarray(im[:2 * h2, :2 * w2]), (w2, h2),
                           interpolation=_cv2.INTER_AREA)
    a = im[0:2 * h2:2, 0:2 * w2:2]
    b = im[1:2 * h2:2, 0:2 * w2:2]
    c = im[0:2 * h2:2, 1:2 * w2:2]
    d = im[1:2 * h2:2, 1:2 * w2:2]
    if im.dtype == np.uint8:
        # 2x2 均值四舍五入（uint16 中间累加防溢出）
        s = a.astype(np.uint16) + b + c + d
        return ((s + 2) >> 2).astype(np.uint8)
    return ((a + b + c + d) * 0.25).astype(np.float32)


def _unit_grad(im, edge_thr):
    gx, gy = _sobel(im)
    if _cv2 is not None:
        mag = _cv2.magnitude(gx, gy)
    else:
        mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    thr = max(1.0, 0.5 * float(edge_thr))
    inv = np.zeros_like(mag)
    np.divide(np.float32(1.0), mag, out=inv, where=mag >= thr)
    gx *= inv
    gy *= inv
    return gx, gy


def _build_pyr(im, levels):
    out = [im]
    while len(out) < levels:
        if out[-1].shape[0] // 2 < 4 or out[-1].shape[1] // 2 < 4:
            break
        out.append(_down2(out[-1]))
    return out


def _make_angles(a_start, a_extent, step):
    if not math.isfinite(a_extent) or a_extent <= 0.0:
        return [float(a_start)]
    if not math.isfinite(step) or step <= 0.0:
        step = math.radians(6.0)
    n = int(math.floor(a_extent / step)) + 1
    if n > _MAX_ANGLES:
        step = a_extent / float(_MAX_ANGLES - 1)
        n = _MAX_ANGLES
    angles = [a_start + k * step for k in range(n)]
    if angles[-1] < a_start + a_extent - 1e-9:
        angles.append(a_start + a_extent)
    return angles


def _model_angle_step(model):
    step = float(model["angle_step"])
    if not math.isfinite(step) or step <= 0.0:
        step = math.radians(1.0)
    return step


def _coarse_step(model, lc):
    """粗层角度步长: 模型 angle_step 的整数倍, 受粗层模板半径约束（半步步长旋转位移 ≤0.8 粗像素）。"""
    step = _model_angle_step(model)
    lvl = model["levels"][lc]
    R = 0.5 * math.hypot(float(lvl["w"]), float(lvl["h"]))
    max_coarse = min(math.radians(_COARSE_MAX_DEG), 1.6 / max(R, 1.0))
    k = int(math.floor(max_coarse / step + 1e-9))
    if k < 1:
        k = 1
    return step * k


def _coarse_templates(model, lc, angles):
    """取粗层各角度模板: 优先用 crt_shape_model 预生成的每度模板, 未对齐/缺失时解析旋转补齐。"""
    lvl = model["levels"][lc]
    n = lvl["dy"].size
    na = len(angles)
    ang = np.asarray(angles, dtype=np.float64)
    iy = np.empty((na, n), np.int64)
    ix = np.empty((na, n), np.int64)
    gxa = np.empty((na, n), np.float32)
    gya = np.empty((na, n), np.float32)
    done = np.zeros(na, dtype=bool)
    tpl = model.get("templates")
    if isinstance(tpl, dict) and isinstance(tpl.get("angles"), np.ndarray) and \
            isinstance(tpl.get("levels"), list) and lc < len(tpl["levels"]):
        ta = tpl["angles"]
        tl = tpl["levels"][lc]
        if isinstance(tl, dict) and ta.ndim == 1 and ta.size > 0 and \
                all(k in tl and isinstance(tl[k], np.ndarray) and tl[k].shape == (ta.size, n)
                    for k in ("iy", "ix", "gx", "gy")):
            step = _model_angle_step(model)
            idx = np.rint((ang - float(ta[0])) / step).astype(np.int64)
            ok = (idx >= 0) & (idx < ta.size)
            idx_c = np.clip(idx, 0, ta.size - 1)
            ok &= np.abs(ta[idx_c] - ang) < 1e-9
            if ok.any():
                sel = idx_c[ok]
                iy[ok] = tl["iy"][sel].astype(np.int64)
                ix[ok] = tl["ix"][sel].astype(np.int64)
                gxa[ok] = tl["gx"][sel]
                gya[ok] = tl["gy"][sel]
                done = ok
    if not done.all():
        a = ang[~done]
        dy = lvl["dy"].astype(np.float64)
        dx = lvl["dx"].astype(np.float64)
        gy = lvl["gy"].astype(np.float64)
        gx = lvl["gx"].astype(np.float64)
        ca = np.cos(a)[:, None]
        sa = np.sin(a)[:, None]
        dyr = ca * dy[None, :] - sa * dx[None, :]
        dxr = sa * dy[None, :] + ca * dx[None, :]
        gyr = ca * gy[None, :] - sa * gx[None, :]
        gxr = sa * gy[None, :] + ca * gx[None, :]
        iy[~done] = np.floor(dyr + 0.5).astype(np.int64)
        ix[~done] = np.floor(dxr + 0.5).astype(np.int64)
        gxa[~done] = gxr.astype(np.float32)
        gya[~done] = gyr.astype(np.float32)
    return iy, ix, gxa, gya


def _coarse_search(ux, uy, lvl, iy_a, ix_a, gx_a, gy_a, angles, min_score, greediness, max_cand):
    """粗层批量相关: 各角度稀疏核拼成 K, 唯一偏移平铺窗口拼成 P, S = K @ P (BLAS)。"""
    h_img, w_img = ux.shape
    n_total = h_img * w_img
    iy = iy_a.astype(np.int64)
    ix = ix_a.astype(np.int64)
    gxa = gx_a
    gya = gy_a
    n = iy.shape[1]
    if n > _COARSE_POINTS:
        sel = np.linspace(0, n - 1, _COARSE_POINTS).astype(np.int64)
        iy = iy[:, sel]
        ix = ix[:, sel]
        gxa = gxa[:, sel]
        gya = gya[:, sel]
        n = sel.size
    tw = float(lvl["w"])
    th = float(lvl["h"])
    rad = max(2, int(round(0.25 * min(tw, th))))
    thresh = max(0.0, min_score * greediness)
    na = len(angles)
    offs = iy * w_img + ix
    uniq_off, inv = np.unique(offs, return_inverse=True)
    inv = inv.reshape(na, n)
    n_off = uniq_off.size
    inv_n = 1.0 / float(n)
    K = np.zeros((na, 2 * n_off), np.float32)
    rows = np.arange(na, dtype=np.int64)[:, None]
    np.add.at(K, (rows, inv), gxa)
    np.add.at(K, (rows, n_off + inv), gya)
    K *= np.float32(inv_n)
    pad = int(np.abs(uniq_off).max()) + 1
    uxp = np.concatenate([np.zeros(pad, np.float32),
                          np.ascontiguousarray(ux).ravel(),
                          np.zeros(pad, np.float32)])
    uyp = np.concatenate([np.zeros(pad, np.float32),
                          np.ascontiguousarray(uy).ravel(),
                          np.zeros(pad, np.float32)])
    chunk = max(1, int(_P_CHUNK_BYTES // max(1, 8 * n_total)))
    if n_off <= chunk:
        # 单块直出: S = K @ P, 免去累加缓冲的额外读写
        P = _tls_buf("P", 2 * n_off * n_total).reshape(2 * n_off, n_total)
        for j in range(n_off):
            st = pad + int(uniq_off[j])
            P[j] = uxp[st:st + n_total]
            P[n_off + j] = uyp[st:st + n_total]
        S = _tls_buf("S", na * n_total).reshape(na, n_total)
        np.dot(K, P, out=S)
    else:
        S = _tls_buf("S", na * n_total).reshape(na, n_total)
        S.fill(0.0)
        tmp = _tls_buf("T", na * n_total).reshape(na, n_total)
        for s0 in range(0, n_off, chunk):
            e0 = min(n_off, s0 + chunk)
            cnt = e0 - s0
            P = _tls_buf("P", 2 * cnt * n_total).reshape(2 * cnt, n_total)
            for j in range(cnt):
                st = pad + int(uniq_off[s0 + j])
                P[j] = uxp[st:st + n_total]
                P[cnt + j] = uyp[st:st + n_total]
            Kc = np.empty((na, 2 * cnt), np.float32)
            Kc[:, :cnt] = K[:, s0:e0]
            Kc[:, cnt:] = K[:, n_off + s0:n_off + e0]
            np.dot(Kc, P, out=tmp)
            S += tmp
    S2 = S.reshape(na, h_img, w_img)
    cands = []
    for a in range(na):
        r_min = max(0, -int(iy[a].min()))
        r_max = min(h_img - 1, h_img - 1 - int(iy[a].max()))
        c_min = max(0, -int(ix[a].min()))
        c_max = min(w_img - 1, w_img - 1 - int(ix[a].max()))
        if r_max < r_min or c_max < c_min:
            continue
        view = S2[a, r_min:r_max + 1, c_min:c_max + 1]
        hh, ww = view.shape
        # 行最大值 + 行内 argmax 取峰（与整幅 argmax 结果一致, 且抑制后只重算受影响的行）
        rmax = view.max(axis=1)
        ang = float(angles[a])
        for _ in range(3):
            ri = int(np.argmax(rmax))
            if float(rmax[ri]) < thresh:
                break
            row = view[ri]
            ci = int(np.argmax(row))
            val = float(row[ci])
            if val < thresh:
                break
            cands.append((val, float(r_min + ri), float(c_min + ci), ang))
            rr0 = max(0, ri - rad)
            rr1 = min(hh, ri + rad + 1)
            cc0 = max(0, ci - rad)
            cc1 = min(ww, ci + rad + 1)
            view[rr0:rr1, cc0:cc1] = -2.0
            rmax[rr0:rr1] = view[rr0:rr1].max(axis=1)
    cands.sort(key=lambda t: -t[0])
    return cands[:max_cand]


def _grid_offsets(radius):
    vals = [float(k) for k in range(-radius, radius + 1)]
    drs = []
    dcs = []
    for dr in vals:
        for dc in vals:
            drs.append(dr)
            dcs.append(dc)
    return drs, dcs


_OFF2_R, _OFF2_C = _grid_offsets(2)
_OFF1_R, _OFF1_C = _grid_offsets(1)
_OFF2_RA = np.asarray(_OFF2_R, dtype=np.float64)
_OFF2_CA = np.asarray(_OFF2_C, dtype=np.float64)
_OFF1_RA = np.asarray(_OFF1_R, dtype=np.float64)
_OFF1_CA = np.asarray(_OFF1_C, dtype=np.float64)
_OFF0_RA = np.zeros(1, dtype=np.float64)
_OFF0_CA = np.zeros(1, dtype=np.float64)


_SCORE_BLOCK_BYTES = 96 * 1024  # 单块临时数组上限（低于 glibc mmap 阈值, 避免缺页开销）


def _score_vec(uxf, uyf, ph, pw, r0, c0, h_img, w_img, r, c, ang, dyf, dxf, gxf, gyf,
               drf, dcf, bilinear, all_in=None):
    """单块向量化 float32 打分（与逐点公式一致, 与 float64 参考差 <2e-6）。"""
    n_c, m = ang.shape
    n = dyf.size
    ca = np.cos(ang).astype(np.float32)[:, :, None]
    sa = np.sin(ang).astype(np.float32)[:, :, None]
    dyr = ca * dyf[None, None, :] - sa * dxf[None, None, :]
    dxr = sa * dyf[None, None, :] + ca * dxf[None, None, :]
    gyr = ca * gyf[None, None, :] - sa * gxf[None, None, :]
    gxr = sa * gyf[None, None, :] + ca * gxf[None, None, :]
    rf = r.astype(np.float32)
    cf = c.astype(np.float32)
    r0f = r0.astype(np.float32)
    c0f = c0.astype(np.float32)
    y = rf[:, None, None, None] + drf[None, None, :, None] + dyr[:, :, None, :]
    x = cf[:, None, None, None] + dcf[None, None, :, None] + dxr[:, :, None, :]
    yl = y - r0f[:, None, None, None]
    xl = x - c0f[:, None, None, None]
    base = (np.arange(n_c, dtype=np.int64) * (ph * pw))[:, None, None, None]
    if bilinear:
        if all_in is None:
            # 所有采样点均在图内的保守判据（成立时免去越界掩码与索引钳位, 结果一致）
            ext = float(np.max(np.abs(dyf) + np.abs(dxf))) + \
                float(np.max(np.abs(drf) + np.abs(dcf))) + 1.0
            all_in = (float(rf.min()) - ext >= 0.0) and (float(rf.max()) + ext <= h_img - 1.0) and \
                (float(cf.min()) - ext >= 0.0) and (float(cf.max()) + ext <= w_img - 1.0)
        y0f = np.floor(yl)
        x0f = np.floor(xl)
        fy = yl - y0f
        fx = xl - x0f
        y0 = y0f.astype(np.int32)
        x0 = x0f.astype(np.int32)
        if all_in:
            i00 = base + y0 * pw + x0
            i01 = i00 + 1
            i10 = i00 + pw
            i11 = i10 + 1
        else:
            inside = (y >= 0.0) & (y <= h_img - 1.0) & (x >= 0.0) & (x <= w_img - 1.0)
            x0c = np.clip(x0, 0, pw - 1)
            x1c = np.clip(x0 + 1, 0, pw - 1)
            row0 = base + np.clip(y0, 0, ph - 1) * pw
            row1 = base + np.clip(y0 + 1, 0, ph - 1) * pw
            i00 = row0 + x0c
            i01 = row0 + x1c
            i10 = row1 + x0c
            i11 = row1 + x1c
        gfx = np.float32(1.0) - fx
        gfy = np.float32(1.0) - fy
        w00 = gfy * gfx
        w01 = gfy * fx
        w10 = fy * gfx
        w11 = fy * fx
        uxv = uxf.take(i00) * w00
        uxv += uxf.take(i01) * w01
        uxv += uxf.take(i10) * w10
        uxv += uxf.take(i11) * w11
        uyv = uyf.take(i00) * w00
        uyv += uyf.take(i01) * w01
        uyv += uyf.take(i10) * w10
        uyv += uyf.take(i11) * w11
        val = gxr[:, :, None, :] * uxv
        val += gyr[:, :, None, :] * uyv
        if not all_in:
            val *= inside
    else:
        iy = np.floor(y + 0.5).astype(np.int32)
        ix = np.floor(x + 0.5).astype(np.int32)
        inside = (iy >= 0) & (iy < h_img) & (ix >= 0) & (ix < w_img)
        idx = base + np.clip(iy - r0[:, None, None, None], 0, ph - 1) * pw + \
            np.clip(ix - c0[:, None, None, None], 0, pw - 1)
        val = gxr[:, :, None, :] * uxf.take(idx) + gyr[:, :, None, :] * uyf.take(idx)
        val *= inside
    return val.sum(axis=3).astype(np.float64) / float(n)


def _score_batch(uxf, uyf, ph, pw, r0, c0, h_img, w_img, r, c, ang, dy, dx, gx, gy,
                 drs, dcs, bilinear, all_in=None):
    """批量方向余弦打分（float32; 小数组整块向量化, 大数组逐候选分块避免大临时数组缺页）。

    uxf/uyf: (n_c, ph, pw) 展平的 float32 局部单位梯度块;
    r0/c0: (n_c,) 局部块左上角原图坐标; r/c: (n_c,) 候选中心坐标;
    ang: (n_c, m) 每个候选 m 个角度; drs/dcs: (n_off,) 位置偏移网格;
    all_in: 已知所有采样点在图内时传 True（跳过越界掩码, 结果一致）;
    返回 (n_c, m, n_off) float64 得分。
    """
    n_c, m = ang.shape
    n_off = drs.size
    n = dy.size
    dyf = dy.astype(np.float32)
    dxf = dx.astype(np.float32)
    gxf = gx.astype(np.float32)
    gyf = gy.astype(np.float32)
    drf = drs.astype(np.float32)
    dcf = dcs.astype(np.float32)
    if n_c * m * n_off * n * 4 <= _SCORE_BLOCK_BYTES:
        return _score_vec(uxf, uyf, ph, pw, r0, c0, h_img, w_img, r, c, ang,
                          dyf, dxf, gxf, gyf, drf, dcf, bilinear, all_in)
    out = np.empty((n_c, m, n_off), dtype=np.float64)
    pp = ph * pw
    for i in range(n_c):
        out[i:i + 1] = _score_vec(uxf[i * pp:(i + 1) * pp], uyf[i * pp:(i + 1) * pp],
                                  ph, pw, r0[i:i + 1], c0[i:i + 1],
                                  h_img, w_img, r[i:i + 1], c[i:i + 1], ang[i:i + 1],
                                  dyf, dxf, gxf, gyf, drf, dcf, bilinear, all_in)
    return out


def _level_patches(work_pyr, l, r, c, R, edge_thr):
    """为各候选在当前层提取局部图像块并计算单位梯度（块内 Sobel 与原图逐值一致）。"""
    h_l, w_l = work_pyr[l].shape
    n_c = r.size
    r0s = np.empty(n_c, dtype=np.int64)
    c0s = np.empty(n_c, dtype=np.int64)
    boxes = []
    ph = 1
    pw = 1
    for i in range(n_c):
        r0 = max(0, int(math.floor(r[i] - R)))
        r1 = min(h_l, int(math.ceil(r[i] + R)) + 1)
        c0 = max(0, int(math.floor(c[i] - R)))
        c1 = min(w_l, int(math.ceil(c[i] + R)) + 1)
        if r1 <= r0:
            r1 = min(h_l, r0 + 1)
        if c1 <= c0:
            c1 = min(w_l, c0 + 1)
        boxes.append((r0, r1, c0, c1))
        r0s[i] = r0
        c0s[i] = c0
        ph = max(ph, r1 - r0)
        pw = max(pw, c1 - c0)
    src = work_pyr[l]
    stack = np.zeros((n_c, ph, pw), np.float32)
    for i, (r0, r1, c0, c1) in enumerate(boxes):
        stack[i, :r1 - r0, :c1 - c0] = src[r0:r1, c0:c1]
    if _cv2 is not None:
        # 多通道一次 Sobel（块边缘效应位于采样范围之外, 不影响模板点梯度）
        tr = np.ascontiguousarray(stack.transpose(1, 2, 0))
        gx = _cv2.Sobel(tr, _cv2.CV_32F, 1, 0, ksize=3, scale=0.25,
                        borderType=_cv2.BORDER_REFLECT_101)
        gy = _cv2.Sobel(tr, _cv2.CV_32F, 0, 1, ksize=3, scale=0.25,
                        borderType=_cv2.BORDER_REFLECT_101)
        if gx.ndim == 2:
            gx = gx[None]
            gy = gy[None]
        else:
            gx = np.ascontiguousarray(gx.transpose(2, 0, 1))
            gy = np.ascontiguousarray(gy.transpose(2, 0, 1))
    else:
        gx = np.empty_like(stack)
        gy = np.empty_like(stack)
        for i in range(n_c):
            gx[i], gy[i] = _sobel(np.ascontiguousarray(stack[i]))
    mag = np.sqrt(gx * gx + gy * gy)
    thr = max(1.0, 0.5 * float(edge_thr))
    inv = np.where(mag >= thr, 1.0 / np.maximum(mag, 1e-6), 0.0).astype(np.float32)
    return (gx * inv).astype(np.float32).ravel(), (gy * inv).astype(np.float32).ravel(), \
        ph, pw, r0s, c0s


def _merge_converged(scores, r, c, ang, pos_tol, ang_tol):
    """按分数降序贪心合并已收敛到同一峰的候选, 返回保留索引。"""
    order = np.argsort(-scores, kind="stable")
    keep = []
    for i in order:
        dup = False
        for j in keep:
            if abs(r[i] - r[j]) <= pos_tol and abs(c[i] - c[j]) <= pos_tol:
                da = ang[i] - ang[j]
                da = (da + math.pi) % (2.0 * math.pi) - math.pi
                if abs(da) <= ang_tol:
                    dup = True
                    break
        if not dup:
            keep.append(int(i))
    return np.asarray(keep, dtype=np.int64)


def _refine_candidates(work_pyr, model_levels, lc, cands, coarse_step, angle_step,
                       edge_thr, a_lo, a_hi):
    """全部候选由粗到精批量精化（局部梯度块 + 批量打分, 像素级半像素网格输出）; 角度限制在 [a_lo, a_hi]。

    每层: 位置 ±2 网格 → 角度更新（最粗精化层做 ±粗步长 密集扫描, 其余层 ±step）
    → 新角度下位置 ±1 微调; 所有角度候选先钳位到 [a_lo, a_hi] 再打分, 保证分数与最终姿态一致。
    """
    n_c = len(cands)
    if n_c == 0:
        return []
    clamp_ang = (a_hi > a_lo + 1e-12)
    fixed_ang = not clamp_ang
    idx = np.arange(n_c)
    scores = np.array([t[0] for t in cands], dtype=np.float64)
    r = np.array([t[1] for t in cands], dtype=np.float64)
    c = np.array([t[2] for t in cands], dtype=np.float64)
    ang = np.array([t[3] for t in cands], dtype=np.float64)
    if fixed_ang:
        # 单角度: 角度固定为给定值, 只做位置精化
        ang = np.full(n_c, float(a_lo), dtype=np.float64)
    step = float(coarse_step)
    l0_ctx = None
    seq = list(range(lc - 1, -1, -1)) if lc > 0 else [0]
    for l in seq:
        if lc > 0:
            r = 2.0 * r + 0.5
            c = 2.0 * c + 0.5
        lvl = model_levels[l]
        h_l, w_l = work_pyr[l].shape
        dy = lvl["dy"].astype(np.float64)
        dx = lvl["dx"].astype(np.float64)
        gx = lvl["gx"].astype(np.float64)
        gy = lvl["gy"].astype(np.float64)
        # 局部块半径: 模板点最大旋转半径 + 位置网格(±2) + 采样余量
        R = float(np.max(np.hypot(dy, dx))) + 4.0
        uxf, uyf, ph, pw, r0s, c0s = _level_patches(work_pyr, l, r, c, R, edge_thr)
        # 像素级输出: 各层均用最近邻采样（模板点取整到像素网格, 不再双线性插值）
        bil = False
        a_in = None
        if l == 0:
            # 最细层: 上一层已收敛到 ≤1 像素, 位置先走 ±1 网格; 命中边界（可能还在坡上）时
            # 对相应候选补一轮 ±2 网格（结果与直接 ±2 网格一致, 常规情况省一半以上打分量）
            sc = _score_batch(uxf, uyf, ph, pw, r0s, c0s, h_l, w_l, r, c, ang[:, None],
                              dy, dx, gx, gy, _OFF1_RA, _OFF1_CA, bil, a_in)[:, 0, :]
            k = np.argmax(sc, axis=1)
            scores = sc[idx, k]
            r = r + _OFF1_RA[k]
            c = c + _OFF1_CA[k]
            edge = (np.abs(_OFF1_RA[k]) >= 1.0) | (np.abs(_OFF1_CA[k]) >= 1.0)
            if edge.any():
                sel = np.nonzero(edge)[0]
                pp = ph * pw
                uxs = np.concatenate([uxf[i * pp:(i + 1) * pp] for i in sel])
                uys = np.concatenate([uyf[i * pp:(i + 1) * pp] for i in sel])
                sc = _score_batch(uxs, uys, ph, pw, r0s[sel], c0s[sel], h_l, w_l,
                                  r[sel], c[sel], ang[sel, None], dy, dx, gx, gy,
                                  _OFF2_RA, _OFF2_CA, bil, a_in)[:, 0, :]
                ks = np.argmax(sc, axis=1)
                vs = sc[np.arange(sel.size), ks]
                upd = vs > scores[sel]
                if upd.any():
                    su = sel[upd]
                    r[su] += _OFF2_RA[ks[upd]]
                    c[su] += _OFF2_CA[ks[upd]]
                    scores[su] = vs[upd]
        else:
            # 位置 ±2 网格
            sc = _score_batch(uxf, uyf, ph, pw, r0s, c0s, h_l, w_l, r, c, ang[:, None],
                              dy, dx, gx, gy, _OFF2_RA, _OFF2_CA, bil, a_in)[:, 0, :]
            k = np.argmax(sc, axis=1)
            scores = sc[idx, k]
            r = r + _OFF2_RA[k]
            c = c + _OFF2_CA[k]
        if not fixed_ang:
            if l == max(lc - 1, 0):
                # 最粗精化层做一次局部密集角度扫描（±粗步长, 步距 angle_step）,
                # 避免粗角度落在错误局部峰导致后续各层无法回到真角
                k_n = max(1, min(int(round(step / angle_step)), 48))
                offs = np.linspace(-step, step, 2 * k_n + 1)
                ang2 = ang[:, None] + offs[None, :]
            else:
                # 角度 ±step
                ang2 = np.stack([ang - step, ang + step], axis=1)
            if clamp_ang:
                ang2 = np.clip(ang2, a_lo, a_hi)
            sc = _score_batch(uxf, uyf, ph, pw, r0s, c0s, h_l, w_l, r, c, ang2,
                              dy, dx, gx, gy, _OFF0_RA, _OFF0_CA, bil, a_in)[:, :, 0]
            k = np.argmax(sc, axis=1)
            upd = sc[idx, k] > scores
            ang = np.where(upd, ang2[idx, k], ang)
            scores = np.where(upd, sc[idx, k], scores)
            # 新角度下位置 ±1 微调
            sc = _score_batch(uxf, uyf, ph, pw, r0s, c0s, h_l, w_l, r, c, ang[:, None],
                              dy, dx, gx, gy, _OFF1_RA, _OFF1_CA, bil, a_in)[:, 0, :]
            k = np.argmax(sc, axis=1)
            upd = sc[idx, k] > scores
            r = np.where(upd, r + _OFF1_RA[k], r)
            c = np.where(upd, c + _OFF1_CA[k], c)
            scores = np.where(upd, sc[idx, k], scores)
        step *= 0.5
        if l == 1 and n_c > 1:
            # 已收敛到同一峰（位置 ≤1 细层像素且角度 ≤min(2.5*step, 10°)）的候选合并, 只精化一次最细层
            keep = _merge_converged(scores, r, c, ang, 1.0, min(2.5 * step, math.radians(10.0)))
            if keep.size < n_c:
                scores = scores[keep]
                r = r[keep]
                c = c[keep]
                ang = ang[keep]
                n_c = keep.size
                idx = np.arange(n_c)
        if l == 0:
            l0_ctx = (uxf, uyf, ph, pw, r0s, c0s, h_l, w_l, dy, dx, gx, gy, a_in)
    uxf, uyf, ph, pw, r0s, c0s, h_l, w_l, dy, dx, gx, gy, a_in = l0_ctx
    # 额外角度细化: 步长减半直到不粗于 min(angle_step, 1°)（粗步长较大时补足角度精度）
    ang_fine = min(float(angle_step), math.radians(1.0))
    while (not fixed_ang) and step > ang_fine * (1.0 + 1e-9):
        ang2 = np.stack([ang - step, ang + step], axis=1)
        if clamp_ang:
            ang2 = np.clip(ang2, a_lo, a_hi)
        sc = _score_batch(uxf, uyf, ph, pw, r0s, c0s, h_l, w_l, r, c, ang2,
                          dy, dx, gx, gy, _OFF0_RA, _OFF0_CA, False, a_in)[:, :, 0]
        k = np.argmax(sc, axis=1)
        upd = sc[idx, k] > scores
        ang = np.where(upd, ang2[idx, k], ang)
        scores = np.where(upd, sc[idx, k], scores)
        step *= 0.5
    # 像素级输出: scores 始终为最终 (r, c, ang) 处的得分, 无需再评分
    return [(float(scores[i]), float(r[i]), float(c[i]), float(ang[i])) for i in range(n_c)]


def _rot_corners(ang, hw, hh):
    ca = math.cos(ang)
    sa = math.sin(ang)
    pts = []
    for dy, dx in ((-hh, -hw), (-hh, hw), (hh, hw), (hh, -hw)):
        pts.append((ca * dy - sa * dx, sa * dy + ca * dx))
    return pts


def _signed_area(poly):
    s = 0.0
    n = len(poly)
    for i in range(n):
        r1, c1 = poly[i]
        r2, c2 = poly[(i + 1) % n]
        s += r1 * c2 - r2 * c1
    return 0.5 * s


def _clip_convex(subj, clip):
    """Sutherland-Hodgman 凸多边形求交 (坐标为 (row,col))。"""
    sign = 1.0 if _signed_area(clip) >= 0.0 else -1.0
    out = list(subj)
    n = len(clip)
    for i in range(n):
        a = clip[i]
        b = clip[(i + 1) % n]
        if not out:
            break
        inp = out
        out = []

        def inside(pt):
            cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
            return cross * sign >= -1e-12

        def inter(p, q):
            x1, y1 = p
            x2, y2 = q
            x3, y3 = a
            x4, y4 = b
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(den) < 1e-15:
                return q
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

        prev = inp[-1]
        pin = inside(prev)
        for cur in inp:
            cin = inside(cur)
            if cin:
                if not pin:
                    out.append(inter(prev, cur))
                out.append(cur)
            elif pin:
                out.append(inter(prev, cur))
            prev = cur
            pin = cin
    return out


def _match_rect(work, model, rect_off, p):
    r_off, c_off = rect_off
    levels = model["levels"]
    lmax = len(levels)
    if p["num_levels"] > 0:
        lmax = min(lmax, p["num_levels"])
    lmax = max(1, lmax)
    # 图像金字塔层数受图像尺寸限制
    work_pyr = _build_pyr(work, lmax)
    lc = len(work_pyr) - 1
    if lc > len(levels) - 1:
        lc = len(levels) - 1
    edge_thr = float(model.get("min_contrast", 40))
    # 仅粗层需要整幅单位梯度; 精化层按候选邻域局部计算
    ux_c, uy_c = _unit_grad(work_pyr[lc], edge_thr)
    a_start = p["angle_start"]
    if a_start is None or not math.isfinite(a_start):
        a_start = model["angle_start"]
    a_extent = p["angle_extent"]
    if a_extent is None or not math.isfinite(a_extent):
        a_extent = model["angle_extent"]
    angle_step = _model_angle_step(model)
    coarse_step = _coarse_step(model, lc)
    angles = _make_angles(a_start, a_extent, coarse_step)
    iy_a, ix_a, gx_a, gy_a = _coarse_templates(model, lc, angles)
    cands = _coarse_search(ux_c, uy_c, levels[lc], iy_a, ix_a, gx_a, gy_a, angles,
                           p["min_score"], p["greediness"],
                           max_cand=min(48, max(12, 4 * p["num_matches"])))
    if not cands:
        return []
    # 粗层候选去重: 位置距离 <= 2 粗像素且角度差 <= 1.5 粗步长视为同一候选
    pos_tol = 2.0
    ang_tol = 1.5 * coarse_step
    uniq = []
    for cand in cands:
        dup = False
        for u in uniq:
            if abs(cand[1] - u[1]) <= pos_tol and abs(cand[2] - u[2]) <= pos_tol and \
                    abs(cand[3] - u[3]) <= ang_tol:
                dup = True
                break
        if not dup:
            uniq.append(cand)
        if len(uniq) >= min(16, max(4, 2 * p["num_matches"] + 2)):
            break
    cands = uniq
    if math.isfinite(a_extent) and a_extent > 0.0:
        a_lo, a_hi = float(a_start), float(a_start + a_extent)
    else:
        a_lo, a_hi = float(a_start), float(a_start)
    refined = []
    for s, r, c, ang in _refine_candidates(work_pyr, levels, lc, cands, coarse_step,
                                           angle_step, edge_thr, a_lo, a_hi):
        if s >= p["min_score"] and math.isfinite(s):
            refined.append((s, r, c, ang))
    refined.sort(key=lambda t: (-t[0], t[1], t[2]))
    w0 = float(levels[0]["w"])
    h0 = float(levels[0]["h"])
    hw = w0 * 0.5
    hh = h0 * 0.5
    area0 = w0 * h0
    accepted = []
    polys = []
    for (s, r, c, ang) in refined:
        if len(accepted) >= p["num_matches"]:
            break
        rel = _rot_corners(ang, hw, hh)
        poly = [(r + pr, c + pc) for (pr, pc) in rel]
        overlap = False
        for prev_poly in polys:
            inter = _clip_convex(poly, prev_poly)
            if len(inter) >= 3:
                ratio = abs(_signed_area(inter)) / area0
                if ratio > p["max_overlap"] + 1e-9:
                    overlap = True
                    break
        if overlap:
            continue
        accepted.append((s, r, c, ang))
        polys.append(poly)
    hits = []
    for (s, r, c, ang) in accepted:
        hits.append((s, r + r_off, c + c_off, ang))
    return hits


def visionai_find_shape_model(iconic_in, control_in=None):
    """形状模板匹配：返回 (row, col, angle, score) 列表（分数降序）。"""
    p = _merge_control(control_in, {
        "angle_start": None, "angle_extent": None, "min_score": 0.5, "num_matches": 1,
        "max_overlap": 0.5, "sub_pixel": "interpolation", "num_levels": 0, "greediness": 0.9,
    })
    # 参数校验
    if p["angle_start"] is not None:
        p["angle_start"] = _as_float(p["angle_start"], "angle_start")
    if p["angle_extent"] is not None:
        p["angle_extent"] = _as_float(p["angle_extent"], "angle_extent")
        if math.isfinite(p["angle_extent"]) and p["angle_extent"] < 0.0:
            raise ValueError("angle_extent 不能为负")
    min_score = _as_float(p["min_score"], "min_score")
    if not (0.0 <= min_score <= 1.0):
        raise ValueError("min_score 取值须在 [0,1]")
    num_matches = _as_int(p["num_matches"], "num_matches")
    if num_matches < 1 or num_matches > 64:
        raise ValueError("num_matches 须在 [1,64]")
    max_overlap = _as_float(p["max_overlap"], "max_overlap")
    if not (0.0 <= max_overlap < 1.0):
        raise ValueError("max_overlap 取值须在 [0,1)")
    greediness = _as_float(p["greediness"], "greediness")
    if not (0.0 <= greediness <= 1.0):
        raise ValueError("greediness 取值须在 [0,1]")
    num_levels = _as_int(p["num_levels"], "num_levels")
    if num_levels < 0:
        raise ValueError("num_levels 不能为负")
    sub_pixel = p["sub_pixel"]
    if sub_pixel is None:
        sub_pixel = "interpolation"
    if sub_pixel not in ("none", "interpolation", "least_squares"):
        raise ValueError("sub_pixel 取值非法 (none/interpolation/least_squares)")
    p["min_score"] = min_score
    p["num_matches"] = num_matches
    p["max_overlap"] = max_overlap
    p["greediness"] = greediness
    p["num_levels"] = num_levels
    p["sub_pixel"] = sub_pixel

    img, data = _get_image(iconic_in, "image")
    model = _get_model(iconic_in)
    roi_items = _get_roi(iconic_in, "roi")
    gray = _to_gray8(data, int(img.get("channels")))
    H, W = gray.shape
    if roi_items is None:
        rects = [(0, 0, H - 1, W - 1)]
    else:
        rects = _roi_bboxes(roi_items, H, W)
    hits = []
    for (r1, c1, r2, c2) in rects:
        if len(hits) >= num_matches:
            break
        work = np.ascontiguousarray(gray[r1:r2 + 1, c1:c2 + 1])
        hits.extend(_match_rect(work, model, (r1, c1), p))
    hits.sort(key=lambda t: (-t[0], t[1], t[2]))
    if len(hits) > num_matches:
        hits = hits[:num_matches]
    rows = [float(h[1]) for h in hits]
    cols = [float(h[2]) for h in hits]
    angles = [float(h[3]) for h in hits]
    scores = [float(h[0]) for h in hits]
    return {
        "iconic_out": {},
        "control_out": {"count": len(hits), "rows": rows, "cols": cols,
                        "angles": angles, "scores": scores},
    }


if __name__ == "__main__":
    print("visionai_find_shape_model module OK")
