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
