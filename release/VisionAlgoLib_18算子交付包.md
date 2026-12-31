# VisionAlgoLib — 18 个视觉算子完整交付包

> 用途：把下面 18 个算子的**源码**与**接口**一次性交给你（Gemini）。
> 你在沙箱里 `import` / 复制源码直接用，开发并测试视觉逻辑，最后把逻辑编译进一个自包含 HTML 文件。

## 0. 环境与依赖

- Python 3.12（沙箱自带）
- `numpy`：**18 个全用**
- `cv2`（opencv-python）：**3 个** —— `crt_shape_model`、`find_circle_cal`、`find_shape_model`
- `threading`：**1 个** —— `find_shape_model`（六线程 360° 并行匹配）
- `math`：标准库

## 1. 统一调用约定（所有算子一致）

```python
result = visionai_xxx(iconic_in, control_in=None)
# iconic_in:  dict，图元输入（图像/卡尺/点集/轮廓/ROI/模板），无则传 {} 或 None
# control_in: dict，控制参数（可省略，用默认值），键名见各算子参数表
# 返回: {"iconic_out": {...}, "control_out": {...}}
#       真正的结果在 result["control_out"] 里，键名见各算子输出表
```

## 2. 图元数据结构（喂数据必须按这个 schema）

### 2.1 图像 `visionai.image/1`
```python
{"schema": "visionai.image/1", "width": W, "height": H,
 "channels": 1, "dtype": "byte", "data": np.uint8 数组}   # 单通道灰度图
```

### 2.2 卡尺 `visionai.caliper/1`（由 `crt_cal_rrect` 生成）
```python
{"schema": "visionai.caliper/1", "row": r, "col": c, "phi": rad,
 "length1": 半长, "length2": 半宽, "width": W, "height": H,
 "interpolation": "bilinear"}
```

### 2.3 点集/轮廓/中线 `visionai.contour/1`
```python
{"schema": "visionai.contour/1",
 "contours": [{"row": np.ndarray(float64), "col": np.ndarray(float64)}]}
# 几何算子吃 points（取 contours[0]）；traj_ext_edge 吃 midline（取 contours[0]）
```

### 2.4 ROI 区域 `visionai.region/1`
```python
{"schema": "visionai.region/1",
 "items": [{"r0": 起始行, "c0": 起始列, "mask": np.uint8 二维掩膜(>0 有效)}]}
```

### 2.5 形状模板句柄 `visionai.shape_model/1`（由 `crt_shape_model` 生成，只读）
```python
{"schema": "visionai.shape_model/1", "levels": [{"dy","dx","gx","gy","w","h"}, ...],
 "angle_start", "angle_extent", "angle_step", "min_contrast"}
# 不要手工构造，直接把 crt_shape_model 返回的 iconic_out.model 原样传给 find_shape_model
```

## 3. 数据流链路（谁产生、谁消费）

```
crt_cal_rrect  ──caliper──▶  cal_ext_edge / cal_ext_edge_pair
crt_shape_model ──model──▶  find_shape_model
crt_midline    ──contour─▶  traj_ext_edge
find_circle_cal / find_fan_points  直接吃 image（内部自建卡尺）
几何算子  吃 contour(points) 或纯数值
```

## 4. 签名速查表（18 个一眼扫全）

| # | 函数 | 中文名 | 类别 | 图元输入 | 输出(control_out) |
|---|---|---|---|---|---|
| 1 | `visionai_cal_ext_edge` | 卡尺边缘检测 | 卡尺测量 | image, caliper | count, row_edges, col_edges, amplitude, distance |
| 2 | `visionai_cal_ext_edge_pair` | 卡尺成对边缘检测 | 卡尺测量 | image, caliper | count, row_begin, col_begin, amp_first, row_end, col_end, amp_second, pair_width, pair_size |
| 3 | `visionai_crt_cal_rrect` | 生成旋转矩形卡尺 | 卡尺测量 | — | — |
| 4 | `visionai_find_circle_cal` | 卡尺找圆 | 卡尺测量 | image | found, row, col, radius, residual_rms, point_count, inlier_count, rows, cols, angles |
| 5 | `visionai_find_fan_points` | 扇形卡尺找点 | 卡尺测量 | image | count, rows, cols, angles, radii |
| 6 | `visionai_crt_midline` | 轨迹中线提取 | 轨迹检测 | image, roi | contour_count, point_count, closed |
| 7 | `visionai_traj_ext_edge` | 轨迹边缘检测 | 轨迹检测 | image, midline | count, rows1, cols1, rows2, cols2, mid_rows, mid_cols, distances |
| 8 | `visionai_crt_shape_model` | 创建形状模板 | 形状匹配 | tmpl, roi | num_levels, num_points, tmpl_width, tmpl_height |
| 9 | `visionai_find_shape_model` | 形状模板匹配 | 形状匹配 | image, model, roi | count, rows, cols, angles, scores |
| 10 | `visionai_free_shape_model` | 释放形状模板 | 形状匹配 | — | released |
| 11 | `visionai_geo_angle_ll` | 两线夹角 | 几何测量 | — | angle, angle_abs |
| 12 | `visionai_geo_dist_pc` | 点圆距离 | 几何测量 | — | distance, edge_distance, angle |
| 13 | `visionai_geo_dist_pl` | 点线距离 | 几何测量 | — | distance, foot_row, foot_col |
| 14 | `visionai_geo_dist_pp` | 点点距离 | 几何测量 | — | distance, dr, dc, angle |
| 15 | `visionai_geo_line_intersect` | 两线交点 | 几何测量 | — | row, col |
| 16 | `visionai_geo_points_line_dist` | 多点线距离 | 几何测量 | points | count, distances, min_distance, max_distance, mean_distance |
| 17 | `visionai_geo_points_stats` | 点集统计 | 几何测量 | points | row, col, index, count |
| 18 | `visionai_shape_combine` | 轮廓合并 | 轮廓处理 | contours1, contours2 | count, points1, points2 |

---

## 5. 各算子完整规格 + 源码

### 卡尺测量

#### 1. visionai_cal_ext_edge · 卡尺边缘检测

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `image` | Image | 是 |
| `caliper` | Caliper | 是 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `sigma` | 高斯平滑σ | float | 1.0 |
| `threshold` | 导数阈值 | float | 10.0 |
| `transition` | 边缘极性 | enum all/positive/negative | all |
| `select` | 选择方式 | enum all/first/last | all |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `count` | 边缘数量 | int 个 |
| `row_edges` | 边缘行坐标 | float_list px |
| `col_edges` | 边缘列坐标 | float_list px |
| `amplitude` | 带符号幅值 | float_list |
| `distance` | 相邻边缘距离 | float_list px |

**完整源码 (op.py)**：

```python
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
```


#### 2. visionai_cal_ext_edge_pair · 卡尺成对边缘检测

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `image` | Image | 是 |
| `caliper` | Caliper | 是 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `sigma` | 高斯平滑σ | float | 1.0 |
| `threshold` | 导数阈值 | float | 10.0 |
| `transition` | 边缘极性 | enum all/positive/negative | all |
| `select` | 选择方式 | enum all/first/last | all |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `count` | 边缘对数量 | int 对 |
| `row_begin` | 起始边缘行 | float_list px |
| `col_begin` | 起始边缘列 | float_list px |
| `amp_first` | 起始边缘幅值 | float_list |
| `row_end` | 结束边缘行 | float_list px |
| `col_end` | 结束边缘列 | float_list px |
| `amp_second` | 结束边缘幅值 | float_list |
| `pair_width` | 对内宽度 | float_list px |
| `pair_size` | 对外间距 | float_list px |

**完整源码 (op.py)**：

```python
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
```


#### 3. visionai_crt_cal_rrect · 生成旋转矩形卡尺

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `row` | 中心行 | float | 100.0 |
| `col` | 中心列 | float | 100.0 |
| `phi` | 主轴角(rad) | float | 0.0 |
| `length1` | 主轴半长 | float | 20.0 |
| `length2` | 垂直半宽 | float | 5.0 |
| `width` | 目标图像宽 | int | 640 |
| `height` | 目标图像高 | int | 480 |
| `interpolation` | 插值方式 | enum nearest_neighbor/bilinear | bilinear |

**句柄输出 (iconic_out)**：`iconic_out.caliper`（visionai.caliper/1）→ 供 `cal_ext_edge` / `cal_ext_edge_pair` 用

**完整源码 (op.py)**：

```python
# -*- coding: utf-8 -*-
"""visionai_crt_cal_rrect — 生成旋转矩形卡尺（对标 Halcon gen_measure_rectangle2）。

数据契约:
  参数: row,col 中心（像素中心坐标）; phi 主轴角（弧度，主轴单位向量 (sinφ, cosφ)）;
        length1 主轴半长 >=0; length2 垂直半宽 >=0;
        width/height 目标图像尺寸（执行 cal_ext_edge 时校验一致）;
        interpolation ∈ {'nearest_neighbor','bilinear'}（'bicubic' 未实现，抛 ValueError）
  语义: 校验测量矩形完全位于目标图像内（采样角点 (s,t) ∈ {±floor(L1)}×{±floor(L2)}
        须满足 -0.5<=row<=height-0.5 且 -0.5<=col<=width-0.5）;
        输出无状态卡尺对象 visionai.caliper/1（纯 dict，可直接序列化）
  输出: iconic_out {"caliper": {"schema":"visionai.caliper/1",row,col,phi,length1,length2,
        width,height,interpolation}}; control_out {}
  异常: 参数非法/越界/插值方式不支持 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_crt_cal_rrect",
    "name_zh": "生成旋转矩形卡尺",
    "category": "卡尺测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [{"name": "caliper", "type": "Caliper"}],
    "control_in": [
        {"name": "row", "label": "中心行", "type": "float", "min": -1e6, "max": 1e6,
         "step": 1, "default": 100.0},
        {"name": "col", "label": "中心列", "type": "float", "min": -1e6, "max": 1e6,
         "step": 1, "default": 100.0},
        {"name": "phi", "label": "主轴角(rad)", "type": "float", "min": -6.2832, "max": 6.2832,
         "step": 0.01, "default": 0.0},
        {"name": "length1", "label": "主轴半长", "type": "float", "min": 0, "max": 100000,
         "step": 1, "default": 20.0},
        {"name": "length2", "label": "垂直半宽", "type": "float", "min": 0, "max": 100000,
         "step": 1, "default": 5.0},
        {"name": "width", "label": "目标图像宽", "type": "int", "min": 1, "max": 100000,
         "step": 1, "default": 640},
        {"name": "height", "label": "目标图像高", "type": "int", "min": 1, "max": 100000,
         "step": 1, "default": 480},
        {"name": "interpolation", "label": "插值方式", "type": "enum",
         "values": ["nearest_neighbor", "bilinear"], "default": "bilinear"},
    ],
    "control_out": [],
}

_MAX_LEN = 1e7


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


def visionai_crt_cal_rrect(iconic_in=None, control_in=None):
    """生成旋转矩形卡尺（无状态 Caliper 对象）。"""
    p = _merge_control(control_in, {
        "row": 100.0, "col": 100.0, "phi": 0.0, "length1": 20.0, "length2": 5.0,
        "width": 640, "height": 480, "interpolation": "bilinear",
    })
    row = _as_float(p["row"], "row")
    col = _as_float(p["col"], "col")
    phi = _as_float(p["phi"], "phi")
    l1 = _as_float(p["length1"], "length1")
    l2 = _as_float(p["length2"], "length2")
    if l1 < 0 or l2 < 0:
        raise ValueError("测量矩形半长/半宽必须 >= 0")
    if l1 > _MAX_LEN or l2 > _MAX_LEN:
        raise ValueError("测量矩形尺寸过大")
    width = _as_int(p["width"], "width")
    height = _as_int(p["height"], "height")
    if width <= 0 or height <= 0:
        raise ValueError("图像尺寸必须 > 0")
    if width > 2147483647 or height > 2147483647:
        raise ValueError("图像尺寸过大")
    interp = p["interpolation"]
    if interp not in ("nearest_neighbor", "bilinear"):
        raise ValueError("interpolation 仅支持 'nearest_neighbor'/'bilinear' ('bicubic' 暂未实现)")
    _check_rect_in_image(row, col, phi, l1, l2, width, height)
    cal = {"schema": "visionai.caliper/1", "row": row, "col": col, "phi": phi,
           "length1": l1, "length2": l2, "width": width, "height": height,
           "interpolation": interp}
    return {"iconic_out": {"caliper": cal}, "control_out": {}}


if __name__ == "__main__":
    res = visionai_crt_cal_rrect({}, {"row": 50.0, "col": 60.0, "phi": 0.0,
                                      "length1": 20.0, "length2": 5.0,
                                      "width": 100, "height": 100,
                                      "interpolation": "bilinear"})
    c = res["iconic_out"]["caliper"]
    assert c["schema"] == "visionai.caliper/1" and c["width"] == 100 and res["control_out"] == {}
    print("visionai_crt_cal_rrect self-test OK")
```


#### 4. visionai_find_circle_cal · 卡尺找圆

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `image` | Image | 是 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `center_row` | 初始圆心行 | float | 256.0 |
| `center_col` | 初始圆心列 | float | 256.0 |
| `radius` | 初始半径 | float | 100.0 |
| `caliper_length` | 径向卡尺长度 | float | 20.0 |
| `caliper_num` | 卡尺数量 | int | 36 |
| `sigma` | 高斯平滑σ | float | 1.0 |
| `threshold` | 梯度阈值 | float | 10.0 |
| `edge_mode` | 找边模式 | enum gradient/threshold | gradient |
| `gray_threshold` | 灰度阈值(threshold) | float | 128.0 |
| `polarity` | 极性 | enum all/positive/negative | all |
| `select` | 边缘选择 | enum nearest/strongest/first/last | nearest |
| `fit_method` | 拟合方式 | enum least_squares/min_enclosing/fit_ellipse | least_squares |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `found` | 是否找到 | int |
| `row` | 圆心行 | float px |
| `col` | 圆心列 | float px |
| `radius` | 拟合半径 | float px |
| `residual_rms` | 半径残差RMS | float px |
| `point_count` | 边缘点数 | int 个 |
| `inlier_count` | 内点数 | int 个 |
| `rows` | 边缘点行坐标 | float_list px |
| `cols` | 边缘点列坐标 | float_list px |
| `angles` | 卡尺角度 | float_list rad |

**完整源码 (op.py)**：

```python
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
```


#### 5. visionai_find_fan_points · 扇形卡尺找点

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `image` | Image | 是 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `center_row` | 圆心行 | float | 256.0 |
| `center_col` | 圆心列 | float | 256.0 |
| `inner_radius` | 内半径 | float | 80.0 |
| `outer_radius` | 外半径 | float | 120.0 |
| `start_angle` | 起始角度 | float | 0.0 |
| `end_angle` | 结束角度 | float | 6.2831853 |
| `caliper_num` | 卡尺数量 | int | 36 |
| `threshold` | 灰度阈值 | float | 128.0 |
| `polarity` | 极性 | enum white_to_black/black_to_white | white_to_black |
| `scan_direction` | 扫描方向 | enum inner_to_outer/outer_to_inner | inner_to_outer |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `count` | 找到点数 | int 个 |
| `rows` | 点行坐标 | float_list px |
| `cols` | 点列坐标 | float_list px |
| `angles` | 点角度 | float_list rad |
| `radii` | 点半径 | float_list px |

**完整源码 (op.py)**：

```python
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
```


### 轨迹检测

#### 6. visionai_crt_midline · 轨迹中线提取

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `image` | Image | 是 |
| `roi` | Region | 否 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `threshold` | 二值阈值 | float | 128.0 |
| `mode` | 前景模式 | enum bright/dark | bright |
| `min_points` | 最少骨架点数 | int | 10 |
| `max_iters` | 最大细化迭代 | int | 100 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `contour_count` | 中线数量 | int 条 |
| `point_count` | 总点数 | int 个 |
| `closed` | 第一条是否闭合 | int |

**句柄输出 (iconic_out)**：`iconic_out.contour`（visionai.contour/1，中线）→ 供 `traj_ext_edge` 用

**完整源码 (op.py)**：

```python
# -*- coding: utf-8 -*-
"""visionai_crt_midline — 轨迹中线提取（二值化 + Zhang-Suen 细化 + 骨架路径排序，对标 VisionDiscovery_2d TrajectoryEditorForm）。

数据契约:
  输入: image (visionai.image/1, uint8 灰度或 3 通道 BGR);
        roi 可选 Region（仅保留 ROI 并集内的前景）
  参数: threshold 灰度阈值 (0~255); mode: bright（gray > threshold）/ dark（gray < threshold）;
        min_points 骨架路径最少点数（过滤噪声，2~10000）; max_iters 细化最大迭代次数 (1~500)。
  输出:
    iconic_out.contour: visionai.contour/1，每条骨架路径一个 contour（row/col 数组，float64）;
    control_out: contour_count, point_count, closed（第一条路径是否闭合，0/1）
  说明: 使用 Zhang-Suen 细化（纯 numpy），不依赖 opencv-contrib；闭合环不重复首点。
  异常: 图像/参数非法 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_crt_midline",
    "name_zh": "轨迹中线提取",
    "category": "轨迹检测",
    "tier": "purejs",
    "iconic_in": [
        {"name": "image", "type": "Image", "required": True},
        {"name": "roi", "type": "Region", "required": False},
    ],
    "iconic_out": [{"name": "contour", "type": "Contour"}],
    "control_in": [
        {"name": "threshold", "label": "二值阈值", "type": "float", "min": 0, "max": 255, "step": 1, "default": 128.0},
        {"name": "mode", "label": "前景模式", "type": "enum", "values": ["bright", "dark"], "default": "bright"},
        {"name": "min_points", "label": "最少骨架点数", "type": "int", "min": 2, "max": 10000, "step": 1, "default": 10},
        {"name": "max_iters", "label": "最大细化迭代", "type": "int", "min": 1, "max": 500, "step": 1, "default": 100},
    ],
    "control_out": [
        {"name": "contour_count", "label": "中线数量", "type": "int", "unit": "条"},
        {"name": "point_count", "label": "总点数", "type": "int", "unit": "个"},
        {"name": "closed", "label": "第一条是否闭合", "type": "int"},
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


def _roi_mask(iconic_in, h, w):
    roi = iconic_in.get("roi")
    if roi is None:
        return None
    if not isinstance(roi, dict) or roi.get("schema") != "visionai.region/1":
        raise ValueError("roi 必须为 visionai.region/1")
    items = roi.get("items")
    if not isinstance(items, list):
        raise ValueError("roi.items 必须为列表")
    out = np.zeros((h, w), dtype=bool)
    for it in items:
        if not isinstance(it, dict):
            raise ValueError("roi item 非法")
        r0 = int(it.get("r0", 0))
        c0 = int(it.get("c0", 0))
        m = it.get("mask")
        if not isinstance(m, np.ndarray) or m.ndim != 2:
            raise ValueError("roi mask 非法")
        mh, mw = m.shape
        if r0 < 0 or c0 < 0 or r0 + mh > h or c0 + mw > w:
            raise ValueError("roi 越界")
        out[r0:r0 + mh, c0:c0 + mw] |= (m > 0)
    return out


_ZS_LUT = None


def _zs_luts():
    global _ZS_LUT
    if _ZS_LUT is not None:
        return _ZS_LUT
    lut0 = np.zeros(256, dtype=bool)
    lut1 = np.zeros(256, dtype=bool)
    for code in range(256):
        p = [(code >> i) & 1 for i in range(8)]  # p2..p9
        B = sum(p)
        A = sum(1 for i in range(8) if p[i] == 0 and p[(i + 1) % 8] == 1)
        if 2 <= B <= 6 and A == 1:
            p2, p3, p4, p5, p6, p7, p8, p9 = p
            if p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0:
                lut0[code] = True
            if p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0:
                lut1[code] = True
    _ZS_LUT = (lut0, lut1)
    return _ZS_LUT


def _thin_zhang_suen(mask, max_iters):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    r0, r1 = int(ys.min()), int(ys.max()) + 1
    c0, c1 = int(xs.min()), int(xs.max()) + 1
    # 1px 零边框 + 中心视图；邻居视图随中心更新自动同步，无需每轮 np.pad
    img = np.zeros((r1 - r0 + 2, c1 - c0 + 2), dtype=np.uint8)
    center = img[1:-1, 1:-1]
    center[:] = mask[r0:r1, c0:c1].astype(np.uint8)
    p2 = img[:-2, 1:-1]
    p3 = img[:-2, 2:]
    p4 = img[1:-1, 2:]
    p5 = img[2:, 2:]
    p6 = img[2:, 1:-1]
    p7 = img[2:, :-2]
    p8 = img[1:-1, :-2]
    p9 = img[:-2, :-2]
    lut0, lut1 = _zs_luts()
    for _ in range(max_iters):
        changed = False
        code = (p2 | (p3 << 1) | (p4 << 2) | (p5 << 3) | (p6 << 4) | (p7 << 5) | (p8 << 6) | (p9 << 7))
        rem = (center == 1) & lut0[code]
        if rem.any():
            center[rem] = 0
            changed = True
        code = (p2 | (p3 << 1) | (p4 << 2) | (p5 << 3) | (p6 << 4) | (p7 << 5) | (p8 << 6) | (p9 << 7))
        rem = (center == 1) & lut1[code]
        if rem.any():
            center[rem] = 0
            changed = True
        if not changed:
            break
    sk = np.argwhere(center == 1)
    if sk.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    return np.column_stack([sk[:, 0] + r0, sk[:, 1] + c0])


def _order_skeletons(sk, min_points):
    pts = set((int(r), int(c)) for r, c in sk)
    nb8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    visited = set()
    paths = []
    closed_flags = []
    for start in sorted(pts):
        if start in visited:
            continue
        # BFS 收集连通分量
        comp = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for dr, dc in nb8:
                q = (cur[0] + dr, cur[1] + dc)
                if q in pts and q not in visited:
                    visited.add(q)
                    stack.append(q)
        comp_set = set(comp)
        deg = {q: sum((q[0] + dr, q[1] + dc) in comp_set for dr, dc in nb8) for q in comp}
        endpoints = sorted([q for q in comp if deg[q] <= 1])
        # 从端点（开放路径）或最小点（闭合环）开始
        path = []
        used = set()
        starts = endpoints if endpoints else [min(comp)]
        for s in starts:
            if s in used:
                continue
            cur = s
            prev = None
            path = [cur]
            used.add(cur)
            while True:
                nbs = [(cur[0] + dr, cur[1] + dc) for dr, dc in nb8]
                nbs = [q for q in nbs if q in comp_set and q != prev and q not in used]
                if not nbs:
                    break
                # 优先走度数小的（避免分叉处跑偏），同度数取字典序最小
                nxt = min(nbs, key=lambda q: (deg[q], q))
                path.append(nxt)
                used.add(nxt)
                prev, cur = cur, nxt
            if len(path) >= min_points:
                closed = (len(path) > 3 and max(abs(path[-1][0] - path[0][0]), abs(path[-1][1] - path[0][1])) <= 1)
                paths.append(path)
                closed_flags.append(closed)
            # 分叉残留点：简单丢弃（仅保留主路径）
            if endpoints and len(used) < len(comp):
                pass
    # 按点数降序、起点升序，保证确定性
    order = sorted(range(len(paths)), key=lambda i: (-len(paths[i]), paths[i][0]))
    return [(paths[i], closed_flags[i]) for i in order]


def visionai_crt_midline(iconic_in, control_in=None):
    defaults = {c["name"]: c.get("default") for c in OP_SPEC["control_in"]}
    p = _merge_control(control_in, defaults)
    img = _get_gray(iconic_in)
    h, w = img.shape
    thr = _as_float(p["threshold"], "threshold")
    mode = p["mode"]
    min_points = _as_int(p["min_points"], "min_points")
    max_iters = _as_int(p["max_iters"], "max_iters")
    if not (0.0 <= thr <= 255.0):
        raise ValueError("threshold 必须在 0~255 之间")
    if mode not in ("bright", "dark"):
        raise ValueError("mode 非法")
    if not (2 <= min_points <= 10000):
        raise ValueError("min_points 必须在 2~10000 之间")
    if not (1 <= max_iters <= 500):
        raise ValueError("max_iters 必须在 1~500 之间")

    mask = (img > thr) if mode == "bright" else (img < thr)
    rm = _roi_mask(iconic_in, h, w)
    if rm is not None:
        mask &= rm
    sk = _thin_zhang_suen(mask, max_iters)
    ordered = _order_skeletons(sk, min_points)
    contours = []
    total = 0
    first_closed = 0
    for idx, (path, closed) in enumerate(ordered):
        arr = np.asarray(path, dtype=np.float64)
        contours.append({"row": arr[:, 0], "col": arr[:, 1]})
        total += len(path)
        if idx == 0 and closed:
            first_closed = 1
    return {
        "iconic_out": {"contour": {"schema": "visionai.contour/1", "contours": contours}},
        "control_out": {"contour_count": len(contours), "point_count": int(total), "closed": first_closed},
    }


if __name__ == "__main__":
    img = np.zeros((120, 160), dtype=np.uint8)
    img[50:60, 20:140] = 255
    bus = {"image": {"schema": "visionai.image/1", "width": 160, "height": 120, "channels": 1, "dtype": "byte", "data": img}}
    r = visionai_crt_midline(bus, {})
    print(r["control_out"], r["iconic_out"]["contour"]["contours"][0]["row"][:3])
```


#### 7. visionai_traj_ext_edge · 轨迹边缘检测

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `image` | Image | 是 |
| `midline` | Contour | 是 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `step` | 采样步长 | int | 5 |
| `dir_size` | 切线邻域半宽 | int | 3 |
| `caliper_length` | 法线卡尺长度 | float | 20.0 |
| `min_dist` | 最小边缘距离 | float | 0.0 |
| `max_dist` | 最大边缘距离(0=不限) | float | 0.0 |
| `closed` | 中线闭合 | bool | False |
| `sigma` | 高斯平滑σ | float | 1.0 |
| `threshold` | 梯度阈值 | float | 10.0 |
| `edge_mode` | 找边模式 | enum gradient/threshold | gradient |
| `gray_threshold` | 灰度阈值(threshold) | float | 128.0 |
| `polarity` | 极性 | enum all/positive/negative | all |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `count` | 有效边缘对数 | int 对 |
| `rows1` | 边缘1行坐标 | float_list px |
| `cols1` | 边缘1列坐标 | float_list px |
| `rows2` | 边缘2行坐标 | float_list px |
| `cols2` | 边缘2列坐标 | float_list px |
| `mid_rows` | 中点行坐标 | float_list px |
| `mid_cols` | 中点列坐标 | float_list px |
| `distances` | 双侧距离 | float_list px |

**完整源码 (op.py)**：

```python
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
```


### 形状匹配

#### 8. visionai_crt_shape_model · 创建形状模板

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `tmpl` | Image | 是 |
| `roi` | Region | 否 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `num_levels` | 金字塔层数 | int | 0 |
| `angle_start` | 起始角度 | float | -3.141592653589793 |
| `angle_extent` | 角度范围 | float | 6.283185307179586 |
| `angle_step` | 角度步长 | float | 0.0 |
| `optimization` | 优化档位 | enum auto/none/point_reduction_low/point_reduction_medium/point_reduction_high | auto |
| `metric` | 匹配度量 | enum use_polarity | use_polarity |
| `min_contrast` | 最小对比度 | int | 40 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `num_levels` | 金字塔层数 | int 层 |
| `num_points` | 最细层边缘点数 | int 点 |
| `tmpl_width` | 模板宽度 | int px |
| `tmpl_height` | 模板高度 | int px |

**句柄输出 (iconic_out)**：`iconic_out.model`（visionai.shape_model/1）→ 供 `find_shape_model` 用

**完整源码 (op.py)**：

```python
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
```


#### 9. visionai_find_shape_model · 形状模板匹配

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `image` | Image | 是 |
| `model` | ShapeModel | 是 |
| `roi` | Region | 否 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `angle_start` | 起始角度 | float | — |
| `angle_extent` | 角度范围 | float | — |
| `min_score` | 最低分数 | float | 0.5 |
| `num_matches` | 最大匹配数 | int | 1 |
| `max_overlap` | 最大重叠 | float | 0.5 |
| `sub_pixel` | 亚像素模式 | enum interpolation/least_squares/none | interpolation |
| `num_levels` | 使用金字塔层数 | int | 0 |
| `greediness` | 贪婪度 | float | 0.9 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `count` | 匹配数量 | int 个 |
| `rows` | 中心行坐标 | float_list px |
| `cols` | 中心列坐标 | float_list px |
| `angles` | 匹配角度 | float_list rad |
| `scores` | 匹配分数 | float_list |

**完整源码 (op.py)**：

```python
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
```


#### 10. visionai_free_shape_model · 释放形状模板

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `released` | 已释放(1=是) | int |

**完整源码 (op.py)**：

```python
# -*- coding: utf-8 -*-
"""visionai_free_shape_model — 释放形状模板（对标 Halcon clear_shape_model）。

数据契约:
  输入: iconic_in 可为 None/{}（可选 model 句柄, 若提供须为 visionai.shape_model/1 dict）
  语义: 幂等释放; 本沙箱实现无全局状态/句柄所有权, 始终返回 released=1
  输出: iconic_out {}; control_out {"released": 1}
  异常: iconic_in/control_in 非 dict、model 句柄结构非法 -> ValueError
"""
import numpy as np

OP_SPEC = {
    "id": "visionai_free_shape_model",
    "name_zh": "释放形状模板",
    "category": "形状匹配",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [],
    "control_out": [
        {"name": "released", "label": "已释放(1=是)", "type": "int"},
    ],
}


def visionai_free_shape_model(iconic_in=None, control_in=None):
    """释放形状模板（幂等，无全局状态）。"""
    if iconic_in is not None:
        if not isinstance(iconic_in, dict):
            raise ValueError("iconic_in 必须是 dict 或 None")
        m = iconic_in.get("model")
        if m is not None:
            if not isinstance(m, dict) or m.get("schema") != "visionai.shape_model/1":
                raise ValueError("model 句柄非法")
            if not isinstance(m.get("levels"), list):
                raise ValueError("model.levels 必须是列表")
    if control_in is not None and not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict 或 None")
    return {"iconic_out": {}, "control_out": {"released": 1}}


if __name__ == "__main__":
    assert visionai_free_shape_model()["control_out"]["released"] == 1
    assert visionai_free_shape_model({"model": None})["control_out"]["released"] == 1
    print("visionai_free_shape_model self-test OK")
```


### 几何测量

#### 11. visionai_geo_angle_ll · 两线夹角

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `line1_row1` | 线1点1行 | float | 0.0 |
| `line1_col1` | 线1点1列 | float | 0.0 |
| `line1_row2` | 线1点2行 | float | 0.0 |
| `line1_col2` | 线1点2列 | float | 1.0 |
| `line2_row1` | 线2点1行 | float | 0.0 |
| `line2_col1` | 线2点1列 | float | 0.0 |
| `line2_row2` | 线2点2行 | float | 1.0 |
| `line2_col2` | 线2点2列 | float | 0.0 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `angle` | 有向夹角 | float rad |
| `angle_abs` | 最小夹角 | float rad |

**完整源码 (op.py)**：

```python
# -*- coding: utf-8 -*-
"""visionai_geo_angle_ll — 两直线夹角（旧版 geo_angle_ll 能力补齐）。

控制参数: line1_row1/col1/row2/col2, line2_row1/col1/row2/col2
输出: angle（a2-a1 归一化到 (-π, π]）, angle_abs（两直线最小夹角 [0, π/2]）
异常: 参数非有限 / 任一直线两点重合 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_angle_ll",
    "name_zh": "两线夹角",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "line1_row1", "label": "线1点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_col1", "label": "线1点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_row2", "label": "线1点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_col2", "label": "线1点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 1.0, "unit": "px"},
        {"name": "line2_row1", "label": "线2点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line2_col1", "label": "线2点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line2_row2", "label": "线2点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 1.0, "unit": "px"},
        {"name": "line2_col2", "label": "线2点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "angle", "label": "有向夹角", "type": "float", "unit": "rad"},
        {"name": "angle_abs", "label": "最小夹角", "type": "float", "unit": "rad"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_angle_ll(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r1 = _num(control_in.get("line1_row1", 0.0), "line1_row1")
    c1 = _num(control_in.get("line1_col1", 0.0), "line1_col1")
    r2 = _num(control_in.get("line1_row2", 0.0), "line1_row2")
    c2 = _num(control_in.get("line1_col2", 1.0), "line1_col2")
    r3 = _num(control_in.get("line2_row1", 0.0), "line2_row1")
    c3 = _num(control_in.get("line2_col1", 0.0), "line2_col1")
    r4 = _num(control_in.get("line2_row2", 1.0), "line2_row2")
    c4 = _num(control_in.get("line2_col2", 0.0), "line2_col2")
    if math.hypot(r2 - r1, c2 - c1) <= 1e-12:
        raise ValueError("线1两点重合")
    if math.hypot(r4 - r3, c4 - c3) <= 1e-12:
        raise ValueError("线2两点重合")
    a1 = math.atan2(r2 - r1, c2 - c1)
    a2 = math.atan2(r4 - r3, c4 - c3)
    ang = a2 - a1
    while ang <= -math.pi:
        ang += 2.0 * math.pi
    while ang > math.pi:
        ang -= 2.0 * math.pi
    a_abs = abs(ang)
    if a_abs > math.pi / 2.0:
        a_abs = math.pi - a_abs
    return {
        "iconic_out": {},
        "control_out": {"angle": ang, "angle_abs": a_abs},
    }


if __name__ == "__main__":
    print(visionai_geo_angle_ll({}, {})["control_out"])
```


#### 12. visionai_geo_dist_pc · 点圆距离

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `row` | 点行 | float | 0.0 |
| `col` | 点列 | float | 0.0 |
| `circle_row` | 圆心行 | float | 0.0 |
| `circle_col` | 圆心列 | float | 0.0 |
| `circle_radius` | 圆半径 | float | 50.0 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `distance` | 点到圆心距离 | float px |
| `edge_distance` | 点到圆周距离 | float px |
| `angle` | 相对圆心方位角 | float rad |

**完整源码 (op.py)**：

```python
# -*- coding: utf-8 -*-
"""visionai_geo_dist_pc — 点与圆距离/方位角（对标 VisionDiscovery_2d PointCircleDistance / PointCircleAngle）。

控制参数: row, col（点）; circle_row, circle_col, circle_radius（圆心/半径）
输出: distance（点到圆心距离，与项目语义一致）, edge_distance（|distance-radius|）, angle（点相对圆心方位角）
异常: 参数非有限 / radius<0 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_dist_pc",
    "name_zh": "点圆距离",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "row", "label": "点行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "col", "label": "点列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "circle_row", "label": "圆心行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "circle_col", "label": "圆心列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "circle_radius", "label": "圆半径", "type": "float", "min": 0, "max": 1e7, "step": 1, "default": 50.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "distance", "label": "点到圆心距离", "type": "float", "unit": "px"},
        {"name": "edge_distance", "label": "点到圆周距离", "type": "float", "unit": "px"},
        {"name": "angle", "label": "相对圆心方位角", "type": "float", "unit": "rad"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_dist_pc(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r = _num(control_in.get("row", 0.0), "row")
    c = _num(control_in.get("col", 0.0), "col")
    cr = _num(control_in.get("circle_row", 0.0), "circle_row")
    cc = _num(control_in.get("circle_col", 0.0), "circle_col")
    rad = _num(control_in.get("circle_radius", 50.0), "circle_radius")
    if rad < 0.0:
        raise ValueError("circle_radius 必须 >= 0")
    dr = r - cr
    dc = c - cc
    dist = math.hypot(dr, dc)
    ang = math.atan2(dr, dc) if dist > 0.0 else 0.0
    return {
        "iconic_out": {},
        "control_out": {"distance": dist, "edge_distance": abs(dist - rad), "angle": ang},
    }


if __name__ == "__main__":
    print(visionai_geo_dist_pc({}, {"row": 0, "col": 100, "circle_row": 0, "circle_col": 0, "circle_radius": 60})["control_out"])
```


#### 13. visionai_geo_dist_pl · 点线距离

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `row` | 点行 | float | 0.0 |
| `col` | 点列 | float | 0.0 |
| `line_row1` | 直线点1行 | float | 0.0 |
| `line_col1` | 直线点1列 | float | 0.0 |
| `line_row2` | 直线点2行 | float | 0.0 |
| `line_col2` | 直线点2列 | float | 1.0 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `distance` | 点到直线距离 | float px |
| `foot_row` | 垂足行 | float px |
| `foot_col` | 垂足列 | float px |

**完整源码 (op.py)**：

```python
# -*- coding: utf-8 -*-
"""visionai_geo_dist_pl — 点到直线距离与垂足（对标 VisionDiscovery_2d PointLineDistance）。

控制参数: row, col（点）; line_row1, line_col1, line_row2, line_col2（直线两点）
输出: distance, foot_row, foot_col
异常: 参数非有限 / 直线两点重合 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_dist_pl",
    "name_zh": "点线距离",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "row", "label": "点行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "col", "label": "点列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_row1", "label": "直线点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_col1", "label": "直线点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_row2", "label": "直线点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line_col2", "label": "直线点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 1.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "distance", "label": "点到直线距离", "type": "float", "unit": "px"},
        {"name": "foot_row", "label": "垂足行", "type": "float", "unit": "px"},
        {"name": "foot_col", "label": "垂足列", "type": "float", "unit": "px"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_dist_pl(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r = _num(control_in.get("row", 0.0), "row")
    c = _num(control_in.get("col", 0.0), "col")
    r1 = _num(control_in.get("line_row1", 0.0), "line_row1")
    c1 = _num(control_in.get("line_col1", 0.0), "line_col1")
    r2 = _num(control_in.get("line_row2", 0.0), "line_row2")
    c2 = _num(control_in.get("line_col2", 1.0), "line_col2")
    dr = r2 - r1
    dc = c2 - c1
    len2 = dr * dr + dc * dc
    if len2 <= 1e-24:
        raise ValueError("直线两点重合，无法计算点线距离")
    t = ((r - r1) * dr + (c - c1) * dc) / len2
    fr = r1 + t * dr
    fc = c1 + t * dc
    dist = math.hypot(r - fr, c - fc)
    return {
        "iconic_out": {},
        "control_out": {"distance": dist, "foot_row": fr, "foot_col": fc},
    }


if __name__ == "__main__":
    print(visionai_geo_dist_pl({}, {"row": 5, "col": 0, "line_row1": 0, "line_col1": 0, "line_row2": 0, "line_col2": 10})["control_out"])
```


#### 14. visionai_geo_dist_pp · 点点距离

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `row1` | 点1行 | float | 0.0 |
| `col1` | 点1列 | float | 0.0 |
| `row2` | 点2行 | float | 0.0 |
| `col2` | 点2列 | float | 0.0 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `distance` | 距离 | float px |
| `dr` | 行差 | float px |
| `dc` | 列差 | float px |
| `angle` | 方位角 | float rad |

**完整源码 (op.py)**：

```python
# -*- coding: utf-8 -*-
"""visionai_geo_dist_pp — 点点距离与方位角（对标 VisionDiscovery_2d PointPointDistance / PointPointAngle）。

控制参数: row1, col1, row2, col2（像素坐标）
输出: distance（欧氏距离）, dr, dc, angle（atan2(dr, dc)，范围 (-π, π]，重合点返回 0）
异常: 参数非有限数值 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_dist_pp",
    "name_zh": "点点距离",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "row1", "label": "点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "col1", "label": "点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "row2", "label": "点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "col2", "label": "点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "distance", "label": "距离", "type": "float", "unit": "px"},
        {"name": "dr", "label": "行差", "type": "float", "unit": "px"},
        {"name": "dc", "label": "列差", "type": "float", "unit": "px"},
        {"name": "angle", "label": "方位角", "type": "float", "unit": "rad"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_dist_pp(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r1 = _num(control_in.get("row1", 0.0), "row1")
    c1 = _num(control_in.get("col1", 0.0), "col1")
    r2 = _num(control_in.get("row2", 0.0), "row2")
    c2 = _num(control_in.get("col2", 0.0), "col2")
    dr = r2 - r1
    dc = c2 - c1
    dist = math.hypot(dr, dc)
    ang = math.atan2(dr, dc) if dist > 0.0 else 0.0
    return {
        "iconic_out": {},
        "control_out": {"distance": dist, "dr": dr, "dc": dc, "angle": ang},
    }


if __name__ == "__main__":
    print(visionai_geo_dist_pp({}, {"row1": 0, "col1": 0, "row2": 3, "col2": 4})["control_out"])
```


#### 15. visionai_geo_line_intersect · 两线交点

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `line1_row1` | 线1点1行 | float | 0.0 |
| `line1_col1` | 线1点1列 | float | 0.0 |
| `line1_row2` | 线1点2行 | float | 0.0 |
| `line1_col2` | 线1点2列 | float | 10.0 |
| `line2_row1` | 线2点1行 | float | 0.0 |
| `line2_col1` | 线2点1列 | float | 0.0 |
| `line2_row2` | 线2点2行 | float | 10.0 |
| `line2_col2` | 线2点2列 | float | 0.0 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `row` | 交点行 | float px |
| `col` | 交点列 | float px |

**完整源码 (op.py)**：

```python
# -*- coding: utf-8 -*-
"""visionai_geo_line_intersect — 两直线交点（对标 VisionDiscovery_2d LineLineIntersection）。

控制参数: line1_row1/col1/row2/col2, line2_row1/col1/row2/col2
输出: row, col（交点）
异常: 参数非有限 / 任一直线退化为点 / 两直线平行或重合 -> ValueError
"""
import math
import numpy as np

OP_SPEC = {
    "id": "visionai_geo_line_intersect",
    "name_zh": "两线交点",
    "category": "几何测量",
    "tier": "purejs",
    "iconic_in": [],
    "iconic_out": [],
    "control_in": [
        {"name": "line1_row1", "label": "线1点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_col1", "label": "线1点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_row2", "label": "线1点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line1_col2", "label": "线1点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 10.0, "unit": "px"},
        {"name": "line2_row1", "label": "线2点1行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line2_col1", "label": "线2点1列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
        {"name": "line2_row2", "label": "线2点2行", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 10.0, "unit": "px"},
        {"name": "line2_col2", "label": "线2点2列", "type": "float", "min": -1e7, "max": 1e7, "step": 1, "default": 0.0, "unit": "px"},
    ],
    "control_out": [
        {"name": "row", "label": "交点行", "type": "float", "unit": "px"},
        {"name": "col", "label": "交点列", "type": "float", "unit": "px"},
    ],
}


def _num(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("%s 必须为数值" % name)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("%s 必须为有限数值" % name)
    return x


def visionai_geo_line_intersect(iconic_in, control_in=None):
    if iconic_in is not None and not isinstance(iconic_in, dict):
        raise ValueError("iconic_in 必须是 dict")
    if control_in is None:
        control_in = {}
    if not isinstance(control_in, dict):
        raise ValueError("control_in 必须是 dict")
    r1 = _num(control_in.get("line1_row1", 0.0), "line1_row1")
    c1 = _num(control_in.get("line1_col1", 0.0), "line1_col1")
    r2 = _num(control_in.get("line1_row2", 0.0), "line1_row2")
    c2 = _num(control_in.get("line1_col2", 10.0), "line1_col2")
    r3 = _num(control_in.get("line2_row1", 0.0), "line2_row1")
    c3 = _num(control_in.get("line2_col1", 0.0), "line2_col1")
    r4 = _num(control_in.get("line2_row2", 10.0), "line2_row2")
    c4 = _num(control_in.get("line2_col2", 0.0), "line2_col2")
    dr1 = r2 - r1
    dc1 = c2 - c1
    dr2 = r4 - r3
    dc2 = c4 - c3
    if math.hypot(dr1, dc1) <= 1e-12:
        raise ValueError("线1两点重合")
    if math.hypot(dr2, dc2) <= 1e-12:
        raise ValueError("线2两点重合")
    det = dc1 * dr2 - dr1 * dc2
    if abs(det) <= 1e-12:
        raise ValueError("两直线平行或重合")
    t = ((c3 - c1) * dr2 - (r3 - r1) * dc2) / det
    row = r1 + t * dr1
    col = c1 + t * dc1
    if not (math.isfinite(row) and math.isfinite(col)):
        raise ValueError("交点数值溢出")
    return {"iconic_out": {}, "control_out": {"row": row, "col": col}}


if __name__ == "__main__":
    print(visionai_geo_line_intersect({}, {})["control_out"])
```


#### 16. visionai_geo_points_line_dist · 多点线距离

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `points` | Contour | 是 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `line_row1` | 直线点1行 | float | 0.0 |
| `line_col1` | 直线点1列 | float | 0.0 |
| `line_row2` | 直线点2行 | float | 0.0 |
| `line_col2` | 直线点2列 | float | 10.0 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `count` | 点数 | int 个 |
| `distances` | 逐点距离 | float_list px |
| `min_distance` | 最小距离 | float px |
| `max_distance` | 最大距离 | float px |
| `mean_distance` | 平均距离 | float px |

**完整源码 (op.py)**：

```python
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
```


#### 17. visionai_geo_points_stats · 点集统计

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `points` | Contour | 是 |

**控制参数 (control_in)**：

| 键 | 说明 | 类型 | 默认 |
|---|---|---|---|
| `mode` | 统计方式 | enum average/far_left/far_right/far_top/far_bottom | average |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `row` | 结果行 | float px |
| `col` | 结果列 | float px |
| `index` | 点索引 | int |
| `count` | 点数 | int 个 |

**完整源码 (op.py)**：

```python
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
```


### 轮廓处理

#### 18. visionai_shape_combine · 轮廓合并

**图元输入 (iconic_in)**：

| 键 | 类型 | 必填 |
|---|---|---|
| `contours1` | Contour | 是 |
| `contours2` | Contour | 是 |

**输出 (control_out)**：

| 键 | 说明 | 类型 |
|---|---|---|
| `count` | 轮廓总数 | int 条 |
| `points1` | 输入1点数 | int 个 |
| `points2` | 输入2点数 | int 个 |

**完整源码 (op.py)**：

```python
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
```

