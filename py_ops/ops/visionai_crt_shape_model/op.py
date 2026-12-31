# -*- coding: utf-8 -*-
"""visionai_crt_shape_model — 创建形状模板（对标 Halcon create_shape_model / EdgeMatchCpp 封装）。

数据契约:
  输入: tmpl (visionai.image/1, byte 8UC1 灰度 / 8UC3 BGR 彩色);
        roi 可选 region（多连通域取非零包围盒并集作为模板 ROI; 空/越界 -> ValueError）
  参数: num_levels >= 0（0=自动, 金字塔层数上限 6）; angle_start 弧度（NaN -> -π）;
        angle_extent >= 0 弧度（0/NaN -> 2π, 与 C++ 代码一致）;
        angle_step >= 0 弧度（0=自动 1°; 内部换算为度并截断到 [0.1°, 30°]）;
        optimization ∈ {none, auto, point_reduction_low, point_reduction_medium,
        point_reduction_high}（每层边缘点上限 1600/800/800/500/300）;
        metric ∈ {use_polarity}（极性敏感, 其他值 -> ValueError）;
        min_contrast 梯度幅值门限（<=0 用默认 40）
  语义: 纯 numpy 边缘模板建模（与 C++ EdgeMatch 内核语义对齐）:
        灰度化 → ROI 裁剪（至少 8×8）→ 2×2 均值金字塔 → Sobel 梯度（幅值/4 归一到灰度级）→
        幅值门限 + 沿主方向非极大值抑制 → 按幅值降序截断 maxPoints →
        每层保存相对模板中心的边缘点偏移 (dy,dx) 与单位梯度 (gx,gy);
        并按 angle_start/angle_extent/angle_step（默认每 1° 一个）向量化预生成各层旋转模板
        （整数偏移 iy/ix 与旋转后单位梯度 gx/gy, 存于 model["templates"]）, 供 find_shape_model
        粗层批量相关直接取用（不再运行时逐角度旋转）;
        输出只读句柄 visionai.shape_model/1（纯 dict + ndarray, 可序列化/传递 find_shape_model）
  输出: iconic_out {"model": ShapeModel}; control_out {"num_levels", "num_points", "tmpl_width", "tmpl_height"}
  异常: 图像/ROI/参数非法、模板无有效边缘点、ROI 过小(<8x8) -> ValueError
"""
import math
import numpy as np

try:  # Gemini 沙箱预装 opencv-python；无 cv2 时走 numpy 等价路径
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None

OP_SPEC = {
    "id": "visionai_crt_shape_model",
    "name_zh": "创建形状模板",
    "category": "形状匹配",
    "tier": "python_only",
    "iconic_in": [
        {"name": "tmpl", "type": "Image", "required": True},
        {"name": "roi", "type": "Region", "required": False},
    ],
    "iconic_out": [{"name": "model", "type": "ShapeModel"}],
    "control_in": [
        {"name": "num_levels", "label": "金字塔层数", "type": "int", "min": 0, "max": 16, "default": 0},
        {"name": "angle_start", "label": "起始角度", "type": "float", "min": -6.2831853,
         "max": 6.2831853, "step": 0.0174533, "default": -3.141592653589793, "unit": "rad"},
        {"name": "angle_extent", "label": "角度范围", "type": "float", "min": 0.0, "max": 12.5663706,
         "step": 0.0174533, "default": 6.283185307179586, "unit": "rad"},
        {"name": "angle_step", "label": "角度步长", "type": "float", "min": 0.0, "max": 1.5707963,
         "step": 0.0174533, "default": 0.0, "unit": "rad"},
        {"name": "optimization", "label": "优化档位", "type": "enum",
         "values": ["auto", "none", "point_reduction_low", "point_reduction_medium",
                    "point_reduction_high"], "default": "auto"},
        {"name": "metric", "label": "匹配度量", "type": "enum", "values": ["use_polarity"],
         "default": "use_polarity"},
        {"name": "min_contrast", "label": "最小对比度", "type": "int", "min": 0, "max": 255,
         "default": 40},
    ],
    "control_out": [
        {"name": "num_levels", "label": "金字塔层数", "type": "int", "unit": "层"},
        {"name": "num_points", "label": "最细层边缘点数", "type": "int", "unit": "点"},
        {"name": "tmpl_width", "label": "模板宽度", "type": "int", "unit": "px"},
        {"name": "tmpl_height", "label": "模板高度", "type": "int", "unit": "px"},
    ],
}

_OPT_POINTS = {
    "auto": 800,
    "none": 1600,
    "point_reduction_low": 800,
    "point_reduction_medium": 500,
    "point_reduction_high": 300,
}
_MAX_AUTO_LEVELS = 6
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


def _to_gray_f32(data, channels):
    if channels == 1:
        return data.astype(np.float32)
    if _cv2 is not None:
        # OpenCV 原生 BGR->Gray
        return _cv2.cvtColor(np.ascontiguousarray(data), _cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = data.astype(np.float32)
    g = d[..., 0] * 0.114 + d[..., 1] * 0.587 + d[..., 2] * 0.299
    return np.clip(np.rint(g), 0, 255).astype(np.float32)


def _sobel(im):
    if _cv2 is not None:
        # OpenCV 原生 Sobel（3x3, 反射101边界, 幅值/4 归一到灰度级）
        gx = _cv2.Sobel(im, _cv2.CV_32F, 1, 0, ksize=3, scale=0.25,
                        borderType=_cv2.BORDER_REFLECT_101)
        gy = _cv2.Sobel(im, _cv2.CV_32F, 0, 1, ksize=3, scale=0.25,
                        borderType=_cv2.BORDER_REFLECT_101)
        return gx, gy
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
        # OpenCV 原生 INTER_AREA（2x2 精确均值, 先裁到偶数尺寸对齐契约）
        return _cv2.resize(np.ascontiguousarray(im[:2 * h2, :2 * w2]), (w2, h2),
                           interpolation=_cv2.INTER_AREA)
    a = im[0:2 * h2:2, 0:2 * w2:2]
    b = im[1:2 * h2:2, 0:2 * w2:2]
    c = im[0:2 * h2:2, 1:2 * w2:2]
    d = im[1:2 * h2:2, 1:2 * w2:2]
    return ((a + b + c + d) * 0.25).astype(np.float32)


def _nms_edges(gx, gy, mag, mask):
    """沿主梯度方向 3 点非极大值抑制（向量化切片）。"""
    h, w = mag.shape
    keep = mask.copy()
    use_x = np.abs(gx) >= np.abs(gy)
    # 水平主方向: 比较左右
    ml = np.zeros_like(mag)
    mr = np.zeros_like(mag)
    ml[:, 1:] = mag[:, :-1]
    mr[:, :-1] = mag[:, 1:]
    keep_x = mask & use_x & (mag >= ml) & (mag >= mr)
    mu = np.zeros_like(mag)
    md = np.zeros_like(mag)
    mu[1:, :] = mag[:-1, :]
    md[:-1, :] = mag[1:, :]
    keep_y = mask & (~use_x) & (mag >= mu) & (mag >= md)
    return keep_x | keep_y


_MAX_TEMPLATES = 7201  # angle_step 最小 0.1° 时 4π 范围最多 7201 个（防御性上限）


def _template_angles(a_start, a_extent, step_rad):
    """生成模板角度列表（与 find_shape_model._make_angles 同规则）。"""
    n = int(math.floor(a_extent / step_rad)) + 1
    if n > _MAX_TEMPLATES:
        n = _MAX_TEMPLATES
    angles = [a_start + k * step_rad for k in range(n)]
    if angles[-1] < a_start + a_extent - 1e-9:
        angles.append(a_start + a_extent)
    return angles


def _precompute_templates(levels, angles):
    """每度（angle_step）预生成各层旋转模板：向量化旋转偏移与单位梯度。

    返回 {"angles": float64 (na,), "levels": [{"iy","ix" int16, "gx","gy" float32}]},
    数组形状均为 (na, n_points_l)；旋转公式与 find_shape_model 解析路径一致:
      dyr = cos*dy - sin*dx, dxr = sin*dy + cos*dx,
      gyr = cos*gy - sin*gx, gxr = sin*gy + cos*gx,
      iy = floor(dyr+0.5), ix = floor(dxr+0.5)（四舍五入取整, 半像素偏移一致向上,
      避免银行家舍入在偶数模板半整数偏移上产生系统偏差）
    """
    a = np.asarray(angles, dtype=np.float64)
    ca = np.cos(a)[:, None]
    sa = np.sin(a)[:, None]
    out_levels = []
    for lv in levels:
        dy = lv["dy"].astype(np.float64)[None, :]
        dx = lv["dx"].astype(np.float64)[None, :]
        gy = lv["gy"].astype(np.float64)[None, :]
        gx = lv["gx"].astype(np.float64)[None, :]
        dyr = ca * dy - sa * dx
        dxr = sa * dy + ca * dx
        gyr = ca * gy - sa * gx
        gxr = sa * gy + ca * gx
        out_levels.append({
            "iy": np.floor(dyr + 0.5).astype(np.int16),
            "ix": np.floor(dxr + 0.5).astype(np.int16),
            "gx": gxr.astype(np.float32),
            "gy": gyr.astype(np.float32),
        })
    return {"angles": a, "levels": out_levels}


def visionai_crt_shape_model(iconic_in, control_in=None):
    """创建形状模板：返回 visionai.shape_model/1 只读句柄。"""
    p = _merge_control(control_in, {
        "num_levels": 0, "angle_start": -math.pi, "angle_extent": 2.0 * math.pi,
        "angle_step": 0.0, "optimization": "auto", "metric": "use_polarity",
        "min_contrast": 40,
    })
    num_levels = _as_int(p["num_levels"], "num_levels")
    if num_levels < 0:
        raise ValueError("num_levels 不能为负")
    angle_start = _as_float(p["angle_start"], "angle_start")
    angle_extent = _as_float(p["angle_extent"], "angle_extent")
    if math.isfinite(angle_extent) and angle_extent < 0.0:
        raise ValueError("angle_extent 不能为负")
    angle_step = _as_float(p["angle_step"], "angle_step")
    if math.isfinite(angle_step) and angle_step < 0.0:
        raise ValueError("angle_step 不能为负")
    opt = p["optimization"]
    if opt is None or opt == "":
        opt = "auto"
    if not isinstance(opt, str) or opt not in _OPT_POINTS:
        raise ValueError("optimization 取值非法 (none/auto/point_reduction_low/medium/high)")
    metric = p["metric"]
    if metric is None or metric == "":
        metric = "use_polarity"
    if metric != "use_polarity":
        raise ValueError("EdgeMatch 内核为极性敏感, metric 仅支持 use_polarity")
    min_contrast = _as_int(p["min_contrast"], "min_contrast")
    if min_contrast > 255:
        raise ValueError("min_contrast 取值非法")
    edge_thr = float(min_contrast) if min_contrast > 0 else 40.0
    max_points = _OPT_POINTS[opt]

    img, data = _get_image(iconic_in, "tmpl")
    channels = int(img.get("channels"))
    gray = _to_gray_f32(data, channels)
    H, W = gray.shape
    roi_items = _get_roi(iconic_in, "roi")
    if roi_items is None:
        r1, c1, r2, c2 = 0, 0, H - 1, W - 1
    else:
        bbs = _roi_bboxes(roi_items, H, W)
        if not bbs:
            raise ValueError("模板 ROI 为空")
        r1 = min(b[0] for b in bbs)
        c1 = min(b[1] for b in bbs)
        r2 = max(b[2] for b in bbs)
        c2 = max(b[3] for b in bbs)
    crop = np.ascontiguousarray(gray[r1:r2 + 1, c1:c2 + 1])
    ch_h, ch_w = crop.shape
    if ch_w < 8 or ch_h < 8:
        raise ValueError("模板 ROI 过小 (至少 8x8)")

    # 金字塔: 自动层数时最粗层模板最小边 ≥8 像素（4 像素级最粗层点数过少、粗定位不稳, 不采用）
    if num_levels == 0:
        lv = 1
        while lv < _MAX_AUTO_LEVELS and min(ch_h, ch_w) // (2 ** lv) >= 8:
            lv += 1
    else:
        lv = min(num_levels, _MAX_AUTO_LEVELS)
    imgs = [crop]
    while len(imgs) < lv:
        if imgs[-1].shape[0] // 2 < 4 or imgs[-1].shape[1] // 2 < 4:
            break
        imgs.append(_down2(imgs[-1]))
    lv = len(imgs)

    cx0 = (ch_w - 1) * 0.5
    cy0 = (ch_h - 1) * 0.5
    levels = []
    for l in range(lv):
        im = imgs[l]
        h, w = im.shape
        gx, gy = _sobel(im)
        mag = np.sqrt(gx * gx + gy * gy)
        mask = mag >= edge_thr
        keep = _nms_edges(gx, gy, mag, mask)
        ys, xs = np.nonzero(keep)
        if ys.size == 0:
            ys, xs = np.nonzero(mask)
        if ys.size > max_points:
            order = np.argsort(-mag[ys, xs], kind="stable")[:max_points]
            ys = ys[order]
            xs = xs[order]
        if ys.size > 0:
            gxs = gx[ys, xs]
            gys = gy[ys, xs]
            ms = np.sqrt(gxs * gxs + gys * gys)
            ms = np.where(ms < 1e-6, 1.0, ms)
            ux = (gxs / ms).astype(np.float32)
            uy = (gys / ms).astype(np.float32)
        else:
            ux = np.zeros(0, dtype=np.float32)
            uy = np.zeros(0, dtype=np.float32)
        # 层中心: 由最细层中心按 2x2 下采样映射反推
        scale = float(2 ** l)
        cx_l = (cx0 - (scale - 1.0) * 0.5) / scale
        cy_l = (cy0 - (scale - 1.0) * 0.5) / scale
        dy = (ys.astype(np.float64) - cy_l).astype(np.float32)
        dx = (xs.astype(np.float64) - cx_l).astype(np.float32)
        levels.append({"w": int(w), "h": int(h), "dy": dy, "dx": dx,
                       "gx": ux, "gy": uy})

    if not levels or levels[0]["dy"].size == 0:
        raise ValueError("模板无有效边缘点, 请降低 min_contrast 或更换模板区域")

    a_start = angle_start if math.isfinite(angle_start) else -math.pi
    a_ext = angle_extent if (math.isfinite(angle_extent) and angle_extent > 0.0) else 2.0 * math.pi
    if math.isfinite(angle_step) and angle_step > 0.0:
        step_deg = min(30.0, max(0.1, angle_step * 180.0 / math.pi))
    else:
        step_deg = 1.0  # 每度创建一个模板
    step_rad = float(step_deg * math.pi / 180.0)
    tpl_angles = _template_angles(a_start, a_ext, step_rad)
    templates = _precompute_templates(levels, tpl_angles)
    model = {
        "schema": "visionai.shape_model/1",
        "levels": levels,
        "num_levels": lv,
        "angle_start": float(a_start),
        "angle_extent": float(a_ext),
        "angle_step": float(step_rad),
        "angle_step_deg": float(step_deg),
        "templates": templates,
        "optimization": opt,
        "metric": "use_polarity",
        "min_contrast": int(edge_thr),
        "max_points": int(max_points),
        "tmpl_w": int(ch_w),
        "tmpl_h": int(ch_h),
        "center_row": float((r1 + r2) * 0.5),
        "center_col": float((c1 + c2) * 0.5),
    }
    return {
        "iconic_out": {"model": model},
        "control_out": {
            "num_levels": int(lv),
            "num_points": int(levels[0]["dy"].size),
            "tmpl_width": int(ch_w),
            "tmpl_height": int(ch_h),
        },
    }


if __name__ == "__main__":
    tm = np.zeros((32, 32), dtype=np.uint8)
    tm[8:24, 8:24] = 255
    bus = {"tmpl": {"schema": "visionai.image/1", "width": 32, "height": 32,
                    "channels": 1, "dtype": "byte", "data": tm}}
    out = visionai_crt_shape_model(bus)
    m = out["iconic_out"]["model"]
    assert m["schema"] == "visionai.shape_model/1" and out["control_out"]["num_points"] > 0
    print("visionai_crt_shape_model self-test OK", out["control_out"])
