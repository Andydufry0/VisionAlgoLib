# -*- coding: utf-8 -*-
"""卡尺工具全量验证：L1/L2/L3 + fuzz(3000) + 内存(1万次) + 稳定性(180s) + bench。

覆盖: crt_cal_rrect / cal_ext_edge / cal_ext_edge_pair
运行: python3 tests/test_caliper.py [all|test|fuzz|mem|bench|soak]
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_common as H  # noqa: E402

NAMES = ["visionai_crt_cal_rrect", "visionai_cal_ext_edge", "visionai_cal_ext_edge_pair"]

check = H.check
expect_ve = H.expect_ve
mk_img = H.mk_img
mk_item = H.mk_item
mk_region = H.mk_region
run_fuzz = H.run_fuzz
mem_check = H.mem_check
bench = H.bench

_PI = math.pi


def _ref_extract_profile(data, cal):
    h, w = data.shape
    L1 = int(math.floor(cal["length1"]))
    L2 = int(math.floor(cal["length2"]))
    n1 = 2 * L1 + 1
    n2 = 2 * L2 + 1
    row = cal["row"]
    col = cal["col"]
    phi = cal["phi"]
    ur, uc = math.sin(phi), math.cos(phi)
    vr, vc = math.cos(phi), -math.sin(phi)
    prof = [0.0] * n1
    if cal["interpolation"] == "nearest_neighbor":
        for k in range(n1):
            s = k - L1
            acc = 0.0
            cnt = 0
            for j in range(n2):
                t = j - L2
                pr = row + s * ur + t * vr
                pc = col + s * uc + t * vc
                ir = int(math.floor(pr + 0.5))
                ic = int(math.floor(pc + 0.5))
                if ir < 0 or ir >= h or ic < 0 or ic >= w:
                    continue
                acc += float(data[ir, ic])
                cnt += 1
            prof[k] = acc / cnt if cnt else 0.0
    else:
        for k in range(n1):
            s = k - L1
            acc = 0.0
            cnt = 0
            for j in range(n2):
                t = j - L2
                pr = row + s * ur + t * vr
                pc = col + s * uc + t * vc
                if pr < -0.5 or pr > h - 0.5 or pc < -0.5 or pc > w - 0.5:
                    continue
                r0 = int(math.floor(pr))
                c0 = int(math.floor(pc))
                r1 = min(r0 + 1, h - 1)
                c1 = min(c0 + 1, w - 1)
                rr = max(r0, 0)
                cc = max(c0, 0)
                fr = pr - r0
                fc = pc - c0
                v = (float(data[rr, cc]) * (1 - fr) * (1 - fc) +
                     float(data[rr, c1]) * (1 - fr) * fc +
                     float(data[r1, cc]) * fr * (1 - fc) +
                     float(data[r1, c1]) * fr * fc)
                acc += v
                cnt += 1
            prof[k] = acc / cnt if cnt else 0.0
    return prof


def _ref_smooth(prof, sigma):
    n = len(prof)
    rad = max(0, int(math.ceil(3.0 * sigma))) if sigma > 0 else 0
    if rad == 0:
        return list(prof)
    kernel = [math.exp(-(i * i) / (2.0 * sigma * sigma)) for i in range(-rad, rad + 1)]
    s = sum(kernel)
    kernel = [x / s for x in kernel]
    if n == 1:
        return list(prof)
    p = 2 * n - 2
    out = []
    for i in range(n):
        acc = 0.0
        for k in range(-rad, rad + 1):
            idx = i + k
            idx = ((idx % p) + p) % p
            if idx >= n:
                idx = p - idx
            acc += prof[idx] * kernel[k + rad]
        out.append(acc)
    return out


def _ref_detect(prof, threshold):
    n = len(prof)
    if n < 3:
        return [], []
    d = [0.0] * n
    for i in range(1, n - 1):
        d[i] = (prof[i + 1] - prof[i - 1]) / 2.0
    pos = []
    amp = []
    for i in range(1, n - 2):
        a = d[i]
        b = d[i + 1]
        is_max = (a > d[i - 1]) and (a >= b) and (abs(a) > threshold)
        is_min = (a < d[i - 1]) and (a <= b) and (abs(a) > threshold)
        if not (is_max or is_min):
            continue
        dl = d[i - 1]
        dm = d[i]
        dr2 = d[i + 1]
        denom = dl - 2.0 * dm + dr2
        delta = 0.0
        amp0 = dm
        if abs(denom) > 1e-12:
            delta = 0.5 * (dl - dr2) / denom
            delta = max(-1.0, min(1.0, delta))
            amp0 = dm - 0.25 * (dl - dr2) * delta
        pos.append(float(i) + delta)
        amp.append(amp0)
    return pos, amp


def _ref_cal_edge(data, cal, sigma, threshold, transition, select):
    prof = _ref_extract_profile(data, cal)
    sm = _ref_smooth(prof, sigma)
    pos, amp = _ref_detect(sm, threshold)
    if transition == "positive":
        keep = [i for i in range(len(pos)) if amp[i] > 0]
        pos = [pos[i] for i in keep]
        amp = [amp[i] for i in keep]
    elif transition == "negative":
        keep = [i for i in range(len(pos)) if amp[i] < 0]
        pos = [pos[i] for i in keep]
        amp = [amp[i] for i in keep]
    if pos and select == "first":
        pos = pos[:1]
        amp = amp[:1]
    elif pos and select == "last":
        pos = pos[-1:]
        amp = amp[-1:]
    L1 = int(math.floor(cal["length1"]))
    ur = math.sin(cal["phi"])
    uc = math.cos(cal["phi"])
    rows = [cal["row"] + (p - L1) * ur for p in pos]
    cols = [cal["col"] + (p - L1) * uc for p in pos]
    dist = ([0.0] + [pos[i] - pos[i - 1] for i in range(1, len(pos))]) if pos else []
    return {"count": len(pos), "row_edges": rows, "col_edges": cols,
            "amplitude": amp, "distance": dist}


def _ref_cal_pairs(data, cal, sigma, threshold, transition, select):
    prof = _ref_extract_profile(data, cal)
    sm = _ref_smooth(prof, sigma)
    pos, amp = _ref_detect(sm, threshold)
    pairs = []
    prev = None
    for i in range(len(pos)):
        if prev is None:
            prev = i
            continue
        if (amp[prev] > 0) != (amp[i] > 0):
            pairs.append((prev, i))
            prev = None
        else:
            prev = i
    if transition == "positive":
        pairs = [p for p in pairs if amp[p[0]] > 0]
    elif transition == "negative":
        pairs = [p for p in pairs if amp[p[0]] < 0]
    if pairs and select == "first":
        pairs = pairs[:1]
    elif pairs and select == "last":
        pairs = pairs[-1:]
    L1 = int(math.floor(cal["length1"]))
    ur = math.sin(cal["phi"])
    uc = math.cos(cal["phi"])

    def pt(p):
        s = p - L1
        return cal["row"] + s * ur, cal["col"] + s * uc

    rb, cb, re_, ce, af, as_, pw, ps = [], [], [], [], [], [], [], []
    for i, (bi, ei) in enumerate(pairs):
        r1, c1 = pt(pos[bi])
        r2, c2 = pt(pos[ei])
        rb.append(r1)
        cb.append(c1)
        re_.append(r2)
        ce.append(c2)
        af.append(amp[bi])
        as_.append(amp[ei])
        pw.append(pos[ei] - pos[bi])
        ps.append(pos[pairs[i + 1][0]] - pos[ei] if i + 1 < len(pairs) else 0.0)
    return {"count": len(pairs), "row_begin": rb, "col_begin": cb, "amp_first": af,
            "row_end": re_, "col_end": ce, "amp_second": as_,
            "pair_width": pw, "pair_size": ps}


def _close_lists(a, b, tol):
    if len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def _close_cal(co, ref, tol):
    if int(co["count"]) != int(ref["count"]):
        return False
    for k in ("row_edges", "col_edges", "amplitude", "distance"):
        if not _close_lists(co[k], ref[k], tol):
            return False
    return True


def _close_pairs(co, ref, tol):
    if int(co["count"]) != int(ref["count"]):
        return False
    for k in ("row_begin", "col_begin", "amp_first", "row_end", "col_end",
              "amp_second", "pair_width", "pair_size"):
        if not _close_lists(co[k], ref[k], tol):
            return False
    return True


def test_crt_cal_rrect(mods):
    print("[visionai_crt_cal_rrect]")
    op = mods["visionai_crt_cal_rrect"].visionai_crt_cal_rrect
    o = op({}, {"row": 50.0, "col": 60.0, "phi": 0.3, "length1": 20.0, "length2": 5.0,
                "width": 100, "height": 100, "interpolation": "bilinear"})
    c = o["iconic_out"]["caliper"]
    check("L1 输出 caliper schema/字段",
          c["schema"] == "visionai.caliper/1" and c["row"] == 50.0 and c["col"] == 60.0 and
          c["phi"] == 0.3 and c["length1"] == 20.0 and c["length2"] == 5.0 and
          c["width"] == 100 and c["height"] == 100 and c["interpolation"] == "bilinear" and
          set(c.keys()) == {"schema", "row", "col", "phi", "length1", "length2",
                            "width", "height", "interpolation"} and
          o["control_out"] == {})
    o = op({})
    c = o["iconic_out"]["caliper"]
    check("L1 缺省参数可用", c["width"] == 640 and c["height"] == 480 and
          c["interpolation"] == "bilinear")
    o = op({}, {"row": 50.0, "col": 50.0, "phi": 0.0, "length1": 20.0, "length2": 5.0,
                "width": 100, "height": 100, "interpolation": "nearest_neighbor"})
    check("L1 nearest_neighbor 可用", o["iconic_out"]["caliper"]["interpolation"] == "nearest_neighbor")
    o = op({}, {"interpolation": None})
    check("L1 interpolation=None 用默认 bilinear",
          o["iconic_out"]["caliper"]["interpolation"] == "bilinear")
    o = op({}, {"row": 0.4, "col": 0.4, "phi": 0.0, "length1": 0.0, "length2": 0.0,
                "width": 10, "height": 10, "interpolation": "bilinear"})
    check("L1 length1/length2=0 可用", o["iconic_out"]["caliper"]["length1"] == 0.0)
    o = op({}, {"row": -0.5, "col": 9.5, "phi": 0.0, "length1": 0.0, "length2": 0.0,
                "width": 10, "height": 10, "interpolation": "bilinear"})
    check("L1 边界 -0.5/height-0.5 接受", o["iconic_out"]["caliper"]["row"] == -0.5)
    o = op({}, {"row": 50.0, "col": 50.0, "phi": _PI / 2, "length1": 30.0, "length2": 5.0,
                "width": 100, "height": 100, "interpolation": "bilinear"})
    check("L1 phi=pi/2 旋转矩形", o["iconic_out"]["caliper"]["phi"] == _PI / 2)

    # L2 不修改 control_in
    ci = {"row": 50.0, "col": 50.0, "phi": 0.1, "length1": 10.0, "length2": 2.0,
          "width": 100, "height": 100, "interpolation": "bilinear"}
    ci0 = dict(ci)
    op({}, ci)
    check("L2 不修改 control_in", ci == ci0)
    check("L2 control_in None 可用", op({}, None)["iconic_out"]["caliper"]["width"] == 640)

    # L3 矩形在图像内的随机合法参数全部接受；越界角点拒绝
    rng = np.random.default_rng(307)
    ok = True
    for _ in range(30):
        w = int(rng.integers(20, 120))
        h = int(rng.integers(20, 120))
        phi = float(rng.uniform(-_PI, _PI))
        l1 = float(rng.integers(0, max(1, min(8, h // 5, w // 5))))
        l2 = float(rng.integers(0, max(1, min(4, h // 6, w // 6))))
        mr = l1 * abs(math.sin(phi)) + l2 * abs(math.cos(phi)) + 0.5
        mc = l1 * abs(math.cos(phi)) + l2 * abs(math.sin(phi)) + 0.5
        if 2 * mr >= h or 2 * mc >= w:
            continue
        row = float(rng.uniform(mr, h - 1 - mr))
        col = float(rng.uniform(mc, w - 1 - mc))
        interp = ["nearest_neighbor", "bilinear"][int(rng.integers(0, 2))]
        out = op({}, {"row": row, "col": col, "phi": phi, "length1": l1, "length2": l2,
                      "width": w, "height": h, "interpolation": interp})["iconic_out"]["caliper"]
        if out["row"] != row or out["width"] != w or out["interpolation"] != interp:
            ok = False
    check("L3 30 组随机合法参数均接受", ok)

    bads = [
        lambda: op({}, {"length1": -1.0}),
        lambda: op({}, {"length2": -0.1}),
        lambda: op({}, {"width": 0}),
        lambda: op({}, {"height": -5}),
        lambda: op({}, {"width": 10.0}),
        lambda: op({}, {"height": True}),
        lambda: op({}, {"row": float("nan")}),
        lambda: op({}, {"col": float("inf")}),
        lambda: op({}, {"phi": "0"}),
        lambda: op({}, {"length1": True}),
        lambda: op({}, {"interpolation": "bicubic"}),
        lambda: op({}, {"interpolation": "linear"}),
        lambda: op({}, {"row": 0.0, "col": 0.0, "phi": 0.0, "length1": 1.0, "length2": 1.0,
                        "width": 10, "height": 10, "interpolation": "bilinear"}),
        lambda: op({}, {"row": 0.0, "col": 0.0, "phi": 0.0, "length1": 0.0, "length2": 50.0,
                        "width": 100, "height": 100, "interpolation": "bilinear"}),
        lambda: op({}, {"row": 99.6, "col": 50.0, "phi": 0.0, "length1": 0.0, "length2": 0.0,
                        "width": 100, "height": 100, "interpolation": "bilinear"}),
        lambda: op({}, {"row": 50.0, "col": 50.0, "phi": 0.0, "length1": 1e9, "length2": 0.0,
                        "width": 100, "height": 100, "interpolation": "bilinear"}),
        lambda: op({}, {"row": 50.0, "col": 50.0, "phi": 0.0, "length1": 0.0, "length2": 0.0,
                        "width": 2 ** 40, "height": 10, "interpolation": "bilinear"}),
        lambda: op({}, "bad"),
    ]
    check("L1/L2 非法参数/越界均抛 ValueError", all(expect_ve(f) for f in bads))


def _cal(w=100, h=100, row=50.0, col=50.0, phi=0.0, l1=30.0, l2=5.0, interp="bilinear"):
    return {"schema": "visionai.caliper/1", "row": float(row), "col": float(col),
            "phi": float(phi), "length1": float(l1), "length2": float(l2),
            "width": int(w), "height": int(h), "interpolation": interp}


def _mk_cal_inside(rng, w, h, interp=None):
    phi = float(rng.uniform(-_PI, _PI))
    l1 = float(rng.integers(1, 5))
    l2 = float(rng.integers(0, 3))
    mr = l1 * abs(math.sin(phi)) + l2 * abs(math.cos(phi)) + 0.6
    mc = l1 * abs(math.cos(phi)) + l2 * abs(math.sin(phi)) + 0.6
    if 2 * mr >= h or 2 * mc >= w:
        phi = 0.0
        l1 = float(max(1, min(4, w // 4 - 1)))
        l2 = float(max(0, min(2, h // 4 - 1)))
        mr = l2 + 0.6
        mc = l1 + 0.6
    row = float(rng.uniform(mr, max(mr, h - 1 - mr)))
    col = float(rng.uniform(mc, max(mc, w - 1 - mc)))
    if interp is None:
        interp = ["nearest_neighbor", "bilinear"][int(rng.integers(0, 2))]
    return _cal(w, h, row, col, phi, l1, l2, interp)


def _rand_gray(rng, hh, ww):
    x = np.linspace(0.0, 1.0, ww)[None, :]
    y = np.linspace(0.0, 1.0, hh)[:, None]
    f = 128.0 + 90.0 * np.sin(2 * _PI * (2.0 * x + 1.3 * y + 0.2)) * \
        np.cos(2 * _PI * (1.1 * y - 0.4 * x + 0.1)) + rng.uniform(-15, 15, (hh, ww))
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


# ---------------- cal_ext_edge ----------------
def test_cal_ext_edge(mods):
    print("[visionai_cal_ext_edge]")
    op = mods["visionai_cal_ext_edge"].visionai_cal_ext_edge
    crt = mods["visionai_crt_cal_rrect"].visionai_crt_cal_rrect

    img = np.zeros((100, 100), dtype=np.uint8)
    img[:, 50:] = 255
    cal = crt({}, {"row": 50.0, "col": 50.0, "phi": 0.0, "length1": 30.0, "length2": 5.0,
                   "width": 100, "height": 100, "interpolation": "bilinear"})["iconic_out"]["caliper"]
    o = op({"image": mk_img(img), "caliper": cal}, {"sigma": 1.0, "threshold": 10.0})
    co = o["control_out"]
    check("L1 单阶跃边基本属性",
          co["count"] == 1 and abs(co["row_edges"][0] - 50.0) < 1e-9 and
          abs(co["col_edges"][0] - 50.0) < 0.6 and co["amplitude"][0] > 0 and
          co["distance"] == [0.0] and o["iconic_out"] == {})
    ref = _ref_cal_edge(img, cal, 1.0, 10.0, "all", "all")
    check("L1 与逐点循环参考一致(≤1e-9)", _close_cal(co, ref, 1e-9))

    # 明带（上升+下降双边缘）
    img2 = np.zeros((100, 120), dtype=np.uint8)
    img2[:, 30:70] = 255
    cal2 = _cal(120, 100, 50.0, 60.0, 0.0, 50.0, 5.0, "bilinear")
    o = op({"image": mk_img(img2), "caliper": cal2}, {"sigma": 1.0, "threshold": 10.0})
    co = o["control_out"]
    check("L2 明带双边缘(升+降)",
          co["count"] == 2 and co["amplitude"][0] > 0 and co["amplitude"][1] < 0 and
          abs(co["col_edges"][0] - 30.0) < 1.0 and abs(co["col_edges"][1] - 70.0) < 1.0 and
          abs(co["distance"][1] - 40.0) < 1.0 and co["distance"][0] == 0.0)
    ref2 = _ref_cal_edge(img2, cal2, 1.0, 10.0, "all", "all")
    check("L2 双边缘与参考一致(≤1e-9)", _close_cal(co, ref2, 1e-9))

    o_pos = op({"image": mk_img(img2), "caliper": cal2},
               {"sigma": 1.0, "threshold": 10.0, "transition": "positive"})["control_out"]
    o_neg = op({"image": mk_img(img2), "caliper": cal2},
               {"sigma": 1.0, "threshold": 10.0, "transition": "negative"})["control_out"]
    o_first = op({"image": mk_img(img2), "caliper": cal2},
                 {"sigma": 1.0, "threshold": 10.0, "select": "first"})["control_out"]
    o_last = op({"image": mk_img(img2), "caliper": cal2},
                {"sigma": 1.0, "threshold": 10.0, "select": "last"})["control_out"]
    o_pf = op({"image": mk_img(img2), "caliper": cal2},
              {"sigma": 1.0, "threshold": 10.0, "transition": "positive",
               "select": "last"})["control_out"]
    check("L2 transition positive 仅上升沿",
          o_pos["count"] == 1 and o_pos["amplitude"][0] > 0 and
          abs(o_pos["col_edges"][0] - 30.0) < 1.0)
    check("L2 transition negative 仅下降沿",
          o_neg["count"] == 1 and o_neg["amplitude"][0] < 0 and
          abs(o_neg["col_edges"][0] - 70.0) < 1.0)
    check("L2 select first/last",
          o_first["count"] == 1 and abs(o_first["col_edges"][0] - 30.0) < 1.0 and
          o_last["count"] == 1 and abs(o_last["col_edges"][0] - 70.0) < 1.0)
    check("L2 positive+last 仍为唯一上升沿",
          o_pf["count"] == 1 and o_pf["amplitude"][0] > 0)

    # 暗带（背景亮）
    imgd = np.full((100, 120), 255, dtype=np.uint8)
    imgd[:, 30:70] = 0
    od = op({"image": mk_img(imgd), "caliper": cal2},
            {"sigma": 1.0, "threshold": 10.0})["control_out"]
    check("L2 暗带首边缘为负幅值",
          od["count"] == 2 and od["amplitude"][0] < 0 and od["amplitude"][1] > 0)

    # phi = pi/2 水平边（沿行扫描）
    imgh = np.zeros((100, 100), dtype=np.uint8)
    imgh[40:, :] = 255
    calh = _cal(100, 100, 40.0, 50.0, _PI / 2, 30.0, 5.0, "bilinear")
    oh = op({"image": mk_img(imgh), "caliper": calh},
            {"sigma": 1.0, "threshold": 10.0})["control_out"]
    check("L2 phi=pi/2 水平边",
          oh["count"] == 1 and abs(oh["row_edges"][0] - 40.0) < 0.6 and
          abs(oh["col_edges"][0] - 50.0) < 1e-9 and oh["amplitude"][0] > 0)
    refh = _ref_cal_edge(imgh, calh, 1.0, 10.0, "all", "all")
    check("L2 phi=pi/2 与参考一致(≤1e-9)", _close_cal(oh, refh, 1e-9))

    # nearest_neighbor 与参考一致
    caln = _cal(100, 100, 50.0, 50.0, 0.0, 30.0, 5.0, "nearest_neighbor")
    on = op({"image": mk_img(img), "caliper": caln},
            {"sigma": 1.0, "threshold": 10.0})["control_out"]
    refn = _ref_cal_edge(img, caln, 1.0, 10.0, "all", "all")
    check("L2 nearest_neighbor 与参考一致(≤1e-9)", _close_cal(on, refn, 1e-9))

    # 四种 dtype 均可检测
    ok_dt = True
    for dt, data in (
            ("uint2", (img.astype(np.uint16) * 257)),
            ("int2", (img.astype(np.int16) - 128)),
            ("real", (img.astype(np.float32) * 0.5))):
        od_ = op({"image": mk_img(data), "caliper": cal},
                 {"sigma": 1.0, "threshold": 10.0 if dt != "real" else 5.0})["control_out"]
        if od_["count"] != 1 or not (abs(od_["col_edges"][0] - 50.0) < 0.6):
            ok_dt = False
    check("L2 uint2/int2/real 灰度图均可检测", ok_dt)

    # sigma<=0 不平滑；负 sigma 等价 sigma=0
    o0 = op({"image": mk_img(img), "caliper": cal}, {"sigma": 0.0, "threshold": 10.0})["control_out"]
    ong = op({"image": mk_img(img), "caliper": cal}, {"sigma": -2.0, "threshold": 10.0})["control_out"]
    ref0 = _ref_cal_edge(img, cal, 0.0, 10.0, "all", "all")
    check("L2 sigma=0 不平滑且负 sigma 等价", _close_cal(o0, ref0, 1e-9) and
          o0 == ong)

    # 无边缘：常量图 / 超高阈值
    const = np.full((100, 100), 123, dtype=np.uint8)
    oc = op({"image": mk_img(const), "caliper": cal}, {"sigma": 1.0, "threshold": 10.0})["control_out"]
    check("L1 常量图 0 边缘(空列表)",
          oc["count"] == 0 and oc["row_edges"] == [] and oc["col_edges"] == [] and
          oc["amplitude"] == [] and oc["distance"] == [])
    ot = op({"image": mk_img(img), "caliper": cal}, {"sigma": 1.0, "threshold": 1e6})["control_out"]
    check("L1 阈值过大 0 边缘", ot["count"] == 0 and ot["row_edges"] == [])

    # 不修改输入
    imc = img.copy()
    calc = dict(cal)
    op({"image": mk_img(img), "caliper": cal}, {"sigma": 1.0, "threshold": 10.0})
    check("L2 不修改输入图像/卡尺", np.array_equal(img, imc) and cal == calc)
    check("L2 control_in None 可用",
          op({"image": mk_img(img), "caliper": cal}, None)["control_out"]["count"] == 1)

    # L3 随机图/随机卡尺/随机参数对照参考
    rng = np.random.default_rng(308)
    ok = True
    for _ in range(10):
        hh = int(rng.integers(20, 40))
        ww = int(rng.integers(20, 40))
        im = _rand_gray(rng, hh, ww)
        ca = _mk_cal_inside(rng, ww, hh)
        sigma = float(rng.uniform(0.0, 2.0))
        thr = float(rng.uniform(0.0, 30.0))
        tr = ["all", "positive", "negative"][int(rng.integers(0, 3))]
        se = ["all", "first", "last"][int(rng.integers(0, 3))]
        got = op({"image": mk_img(im), "caliper": ca},
                 {"sigma": sigma, "threshold": thr, "transition": tr, "select": se})["control_out"]
        rv = _ref_cal_edge(im, ca, sigma, thr, tr, se)
        if not _close_cal(got, rv, 1e-6):
            ok = False
    check("L3 10 组随机对照逐点参考一致(≤1e-6)", ok)

    bads = [
        lambda: op(None, {}),
        lambda: op({"caliper": cal}, {}),
        lambda: op({"image": mk_img(img)}, {}),
        lambda: op({"image": mk_img(img), "caliper": _cal(101, 100, 50.0, 50.0)},
                   {"sigma": 1.0, "threshold": 10.0}),
        lambda: op({"image": mk_img(np.zeros((100, 100, 3), np.uint8)),
                    "caliper": cal}, {"sigma": 1.0, "threshold": 10.0}),
        lambda: op({"image": mk_img(np.zeros((0, 0), np.uint8)), "caliper": cal}, {}),
        lambda: op({"image": {"schema": "visionai.image/2", "width": 100, "height": 100,
                              "channels": 1, "dtype": "byte", "data": img}, "caliper": cal}, {}),
        lambda: op({"image": {"schema": "visionai.image/1", "width": 100, "height": 100,
                              "channels": 1, "dtype": "real",
                              "data": img.astype(np.float64)}, "caliper": cal}, {}),
        lambda: op({"image": mk_img(img), "caliper": {"schema": "visionai.caliper/2"}}, {}),
        lambda: op({"image": mk_img(img), "caliper": dict(cal, interpolation="bicubic")}, {}),
        lambda: op({"image": mk_img(img), "caliper": dict(cal, length1=-1.0)}, {}),
        lambda: op({"image": mk_img(img), "caliper": dict(cal, row=float("nan"))}, {}),
        lambda: op({"image": mk_img(img), "caliper": dict(cal, row=0.0)}, {}),
        lambda: op({"image": mk_img(img), "caliper": dict(cal, width=100.0)}, {}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"sigma": float("nan")}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"threshold": float("inf")}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"sigma": "1"}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"threshold": True}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"sigma": 1e-200}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"sigma": 1e10}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"transition": "up"}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"select": "middle"}),
        lambda: op({"image": mk_img(img), "caliper": cal}, "bad"),
    ]
    check("L1/L2 非法输入/越界/参数非法均抛 ValueError", all(expect_ve(f) for f in bads))


# ---------------- cal_ext_edge_pair ----------------
def test_cal_ext_edge_pair(mods):
    print("[visionai_cal_ext_edge_pair]")
    op = mods["visionai_cal_ext_edge_pair"].visionai_cal_ext_edge_pair
    crt = mods["visionai_crt_cal_rrect"].visionai_crt_cal_rrect

    img = np.zeros((100, 120), dtype=np.uint8)
    img[:, 30:70] = 255
    cal = crt({}, {"row": 50.0, "col": 60.0, "phi": 0.0, "length1": 50.0, "length2": 5.0,
                   "width": 120, "height": 100, "interpolation": "bilinear"})["iconic_out"]["caliper"]
    o = op({"image": mk_img(img), "caliper": cal}, {"sigma": 1.0, "threshold": 10.0})
    co = o["control_out"]
    check("L1 明带 1 对边缘",
          co["count"] == 1 and abs(co["col_begin"][0] - 30.0) < 1.0 and
          abs(co["col_end"][0] - 70.0) < 1.0 and co["amp_first"][0] > 0 and
          co["amp_second"][0] < 0 and abs(co["pair_width"][0] - 40.0) < 1.0 and
          co["pair_size"] == [0.0] and o["iconic_out"] == {})
    ref = _ref_cal_pairs(img, cal, 1.0, 10.0, "all", "all")
    check("L1 与逐点循环参考一致(≤1e-9)", _close_pairs(co, ref, 1e-9))

    # 双带 -> 2 对，外宽 pair_size[0]
    img2 = np.zeros((100, 160), dtype=np.uint8)
    img2[:, 20:40] = 255
    img2[:, 90:120] = 255
    cal2 = _cal(160, 100, 50.0, 80.0, 0.0, 70.0, 3.0, "bilinear")
    o2 = op({"image": mk_img(img2), "caliper": cal2}, {"sigma": 1.0, "threshold": 10.0})
    co2 = o2["control_out"]
    check("L2 双带 2 对及 pair_size",
          co2["count"] == 2 and abs(co2["col_begin"][0] - 20.0) < 1.0 and
          abs(co2["col_end"][0] - 40.0) < 1.0 and abs(co2["col_begin"][1] - 90.0) < 1.0 and
          abs(co2["col_end"][1] - 120.0) < 1.0 and
          abs(co2["pair_width"][0] - 20.0) < 1.0 and abs(co2["pair_width"][1] - 30.0) < 1.0 and
          abs(co2["pair_size"][0] - 50.0) < 1.0 and co2["pair_size"][1] == 0.0)
    ref2 = _ref_cal_pairs(img2, cal2, 1.0, 10.0, "all", "all")
    check("L2 双带与参考一致(≤1e-9)", _close_pairs(co2, ref2, 1e-9))

    o_first = op({"image": mk_img(img2), "caliper": cal2},
                 {"sigma": 1.0, "threshold": 10.0, "select": "first"})["control_out"]
    o_last = op({"image": mk_img(img2), "caliper": cal2},
                {"sigma": 1.0, "threshold": 10.0, "select": "last"})["control_out"]
    check("L2 select first/last",
          o_first["count"] == 1 and abs(o_first["col_begin"][0] - 20.0) < 1.0 and
          o_first["pair_size"] == [0.0] and
          o_last["count"] == 1 and abs(o_last["col_begin"][0] - 90.0) < 1.0 and
          o_last["pair_size"] == [0.0])

    # 暗带 -> 首边缘负幅值；transition 过滤按首边缘符号
    imgd = np.full((100, 120), 255, dtype=np.uint8)
    imgd[:, 30:70] = 0
    cald = _cal(120, 100, 50.0, 60.0, 0.0, 50.0, 5.0, "bilinear")
    od = op({"image": mk_img(imgd), "caliper": cald},
            {"sigma": 1.0, "threshold": 10.0})["control_out"]
    od_pos = op({"image": mk_img(imgd), "caliper": cald},
                {"sigma": 1.0, "threshold": 10.0, "transition": "positive"})["control_out"]
    od_neg = op({"image": mk_img(imgd), "caliper": cald},
                {"sigma": 1.0, "threshold": 10.0, "transition": "negative"})["control_out"]
    check("L2 暗带首边缘负/transition 过滤",
          od["count"] == 1 and od["amp_first"][0] < 0 and od["amp_second"][0] > 0 and
          od_pos["count"] == 0 and od_pos["row_begin"] == [] and
          od_neg["count"] == 1 and od_neg["amp_first"][0] < 0)

    # 单个阶跃边（奇数边缘）-> 0 对
    imgs = np.zeros((100, 100), dtype=np.uint8)
    imgs[:, 50:] = 255
    cals = _cal(100, 100, 50.0, 50.0, 0.0, 30.0, 5.0, "bilinear")
    os_ = op({"image": mk_img(imgs), "caliper": cals},
             {"sigma": 1.0, "threshold": 10.0})["control_out"]
    check("L1 单阶跃边(奇数边缘) 0 对", os_["count"] == 0 and os_["pair_width"] == [] and
          os_["pair_size"] == [])

    # 常量图 0 对
    const = np.full((100, 100), 77, dtype=np.uint8)
    oc = op({"image": mk_img(const), "caliper": cals},
            {"sigma": 1.0, "threshold": 10.0})["control_out"]
    check("L1 常量图 0 对", oc["count"] == 0 and oc["row_begin"] == [])

    # 不修改输入
    imc = imgs.copy()
    op({"image": mk_img(imgs), "caliper": cals}, {"sigma": 1.0, "threshold": 10.0})
    check("L2 不修改输入图像", np.array_equal(imgs, imc))
    check("L2 control_in None 可用",
          op({"image": mk_img(imgs), "caliper": cals}, None)["control_out"]["count"] == 0)

    # L3 随机对照参考
    rng = np.random.default_rng(309)
    ok = True
    for _ in range(10):
        hh = int(rng.integers(20, 40))
        ww = int(rng.integers(20, 40))
        im = _rand_gray(rng, hh, ww)
        ca = _mk_cal_inside(rng, ww, hh)
        sigma = float(rng.uniform(0.0, 2.0))
        thr = float(rng.uniform(0.0, 30.0))
        tr = ["all", "positive", "negative"][int(rng.integers(0, 3))]
        se = ["all", "first", "last"][int(rng.integers(0, 3))]
        got = op({"image": mk_img(im), "caliper": ca},
                 {"sigma": sigma, "threshold": thr, "transition": tr, "select": se})["control_out"]
        rv = _ref_cal_pairs(im, ca, sigma, thr, tr, se)
        if not _close_pairs(got, rv, 1e-6):
            ok = False
    check("L3 10 组随机对照逐点参考一致(≤1e-6)", ok)

    bads = [
        lambda: op(None, {}),
        lambda: op({"caliper": cal}, {}),
        lambda: op({"image": mk_img(img)}, {}),
        lambda: op({"image": mk_img(img), "caliper": _cal(121, 100, 50.0, 60.0)},
                   {"sigma": 1.0, "threshold": 10.0}),
        lambda: op({"image": mk_img(np.zeros((100, 120, 3), np.uint8)),
                    "caliper": cal}, {"sigma": 1.0, "threshold": 10.0}),
        lambda: op({"image": mk_img(img), "caliper": {"schema": "visionai.caliper/2"}}, {}),
        lambda: op({"image": mk_img(img), "caliper": dict(cal, interpolation="bicubic")}, {}),
        lambda: op({"image": mk_img(img), "caliper": dict(cal, length2=-0.5)}, {}),
        lambda: op({"image": mk_img(img), "caliper": dict(cal, col=float("inf"))}, {}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"sigma": float("nan")}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"threshold": "10"}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"sigma": 1e-200}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"sigma": 1e10}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"transition": "up"}),
        lambda: op({"image": mk_img(img), "caliper": cal}, {"select": "middle"}),
        lambda: op({"image": mk_img(img), "caliper": cal}, "bad"),
    ]
    check("L1/L2 非法输入/越界/参数非法均抛 ValueError", all(expect_ve(f) for f in bads))


def _corrupt_val(rng):
    return [float("nan"), float("inf"), float("-inf"), "1", True, [1.0], {}][int(rng.integers(0, 7))]


def fuzz_crt_cal_rrect(mod):
    op = mod.visionai_crt_cal_rrect

    def gen(rng):
        width = int(rng.integers(10, 120))
        height = int(rng.integers(10, 120))
        kw = {"row": float(rng.uniform(-5, height + 5)),
              "col": float(rng.uniform(-5, width + 5)),
              "phi": float(rng.uniform(-_PI, _PI)),
              "length1": float(rng.uniform(0, 25)),
              "length2": float(rng.uniform(0, 12)),
              "width": width, "height": height,
              "interpolation": ["nearest_neighbor", "bilinear"][int(rng.integers(0, 2))]}
        r = int(rng.integers(0, 30))
        if r == 0:
            kw["interpolation"] = "bicubic"
        elif r == 1:
            kw["length1"] = -1.0
        elif r == 2:
            kw["width"] = 0
        elif r == 3:
            kw[str(rng.choice(["row", "col", "phi", "length1", "length2"]))] = _corrupt_val(rng)
        elif r == 4:
            kw["width"] = True
        elif r == 5:
            kw["height"] = 1.5
        elif r == 6:
            kw["interpolation"] = None
        ci = kw if rng.integers(0, 40) else "bad"
        return op({}, ci)

    return gen


def _rand_gray_img(rng, hmin=12, hmax=40):
    hh = int(rng.integers(hmin, hmax))
    ww = int(rng.integers(hmin, hmax))
    dt = ["byte", "uint2", "int2", "real"][int(rng.integers(0, 4))]
    if dt == "byte":
        data = rng.integers(0, 256, (hh, ww), dtype=np.uint8)
    elif dt == "uint2":
        data = rng.integers(0, 65536, (hh, ww), dtype=np.uint16)
    elif dt == "int2":
        data = rng.integers(-32768, 32768, (hh, ww), dtype=np.int16)
    else:
        data = rng.uniform(-50, 50, (hh, ww)).astype(np.float32)
    if rng.integers(0, 15) == 0:
        if dt == "byte":
            data = np.zeros((hh, ww), dtype=np.uint8)
        elif dt == "uint2":
            data = np.zeros((hh, ww), dtype=np.uint16)
        elif dt == "int2":
            data = np.zeros((hh, ww), dtype=np.int16)
        else:
            data = np.zeros((hh, ww), dtype=np.float32)
    return mk_img(data), dt, hh, ww


def _fuzz_cal_edge_common(op, rng):
    img, dt, hh, ww = _rand_gray_img(rng)
    phi = float(rng.uniform(-_PI, _PI))
    l1 = float(rng.integers(0, 4))
    l2 = float(rng.integers(0, 3))
    cal = _cal(ww, hh, float(hh / 2.0 + rng.uniform(-1, 1)),
               float(ww / 2.0 + rng.uniform(-1, 1)), phi, l1, l2,
               ["nearest_neighbor", "bilinear"][int(rng.integers(0, 2))])
    r = int(rng.integers(0, 30))
    if r == 0:
        cal["interpolation"] = "bicubic"
    elif r == 1:
        cal["width"] = ww + 1
    elif r == 2:
        cal["length1"] = -1.0
    elif r == 3:
        cal["schema"] = "visionai.caliper/2"
    elif r == 4:
        cal["row"] = float("nan")
    elif r == 5:
        cal["row"] = 1e9
    elif r == 6:
        del cal["col"]
    elif r == 7 and dt == "byte":
        img = {"schema": "visionai.image/1", "width": ww, "height": hh, "channels": 3,
               "dtype": "byte", "data": np.zeros((hh, ww, 3), dtype=np.uint8)}
    kw = {"sigma": float(rng.uniform(0, 2.5)), "threshold": float(rng.uniform(0, 60)),
          "transition": ["all", "positive", "negative"][int(rng.integers(0, 3))],
          "select": ["all", "first", "last"][int(rng.integers(0, 3))]}
    rr = int(rng.integers(0, 40))
    if rr == 0:
        kw["sigma"] = _corrupt_val(rng)
    elif rr == 1:
        kw["threshold"] = _corrupt_val(rng)
    elif rr == 2:
        kw["transition"] = "up"
    elif rr == 3:
        kw["select"] = "middle"
    elif rr == 4:
        kw["sigma"] = -1.0
    elif rr == 5:
        kw["sigma"] = 1e10
    elif rr == 6:
        kw["sigma"] = 1e-200
    ci = kw if rng.integers(0, 40) else "bad"
    d = {"image": img, "caliper": cal}
    if rng.integers(0, 40) == 0:
        del d["caliper"]
    elif rng.integers(0, 40) == 0:
        del d["image"]
    return op(d, ci)


def fuzz_cal_ext_edge(mod):
    op = mod.visionai_cal_ext_edge
    return lambda rng: _fuzz_cal_edge_common(op, rng)


def fuzz_cal_ext_edge_pair(mod):
    op = mod.visionai_cal_ext_edge_pair
    return lambda rng: _fuzz_cal_edge_common(op, rng)


# ---------------- bench / mem / soak ----------------
def run_bench(mods):
    print("\n=== 性能基准（本地环境：纯 numpy 路径）===")
    rng = np.random.default_rng(410)
    img = _rand_gray(rng, 600, 600)
    cal = _cal(600, 600, 300.0, 300.0, 0.0, 260.0, 5.0, "bilinear")
    suite = [
        ("visionai_crt_cal_rrect", "参数构造",
         lambda: mods["visionai_crt_cal_rrect"].visionai_crt_cal_rrect(
             {}, {"row": 300.0, "col": 300.0, "phi": 0.0, "length1": 20.0, "length2": 5.0,
                  "width": 640, "height": 480, "interpolation": "bilinear"}), 15),
        ("visionai_cal_ext_edge", "521 点剖面",
         lambda: mods["visionai_cal_ext_edge"].visionai_cal_ext_edge(
             {"image": mk_img(img), "caliper": cal}, {"sigma": 1.0, "threshold": 10.0}), 7),
        ("visionai_cal_ext_edge_pair", "521 点剖面",
         lambda: mods["visionai_cal_ext_edge_pair"].visionai_cal_ext_edge_pair(
             {"image": mk_img(img), "caliper": cal}, {"sigma": 1.0, "threshold": 10.0}), 7),
    ]
    for name, cond, fn, n in suite:
        mn, med, mx = bench(fn, warm=3, n=n)
        print("  %-26s %-14s min=%.3f median=%.3f max=%.3f ms (n=%d)" % (name, cond, mn, med, mx, n))


def run_mem(mods):
    print("\n=== 内存增长（tracemalloc，预热 2000 + 10000 次）===")
    img = np.zeros((40, 48), dtype=np.uint8)
    img[:, 24:] = 255
    img[10:30, 10:20] = 180
    cal = _cal(48, 40, 20.0, 24.0, 0.0, 10.0, 3.0, "bilinear")
    cases = [
        ("visionai_crt_cal_rrect",
         lambda: mods["visionai_crt_cal_rrect"].visionai_crt_cal_rrect(
             {}, {"row": 20.0, "col": 24.0, "phi": 0.0, "length1": 10.0, "length2": 3.0,
                  "width": 48, "height": 40, "interpolation": "bilinear"})),
        ("visionai_cal_ext_edge",
         lambda: mods["visionai_cal_ext_edge"].visionai_cal_ext_edge(
             {"image": mk_img(img), "caliper": cal}, {"sigma": 1.0, "threshold": 10.0})),
        ("visionai_cal_ext_edge_pair",
         lambda: mods["visionai_cal_ext_edge_pair"].visionai_cal_ext_edge_pair(
             {"image": mk_img(img), "caliper": cal}, {"sigma": 1.0, "threshold": 10.0})),
    ]
    for name, fn in cases:
        print(" ", name)
        mem_check(name, fn, iters=10000, warm=2000)


def run_soak(mods, seconds=180.0):
    print("\n=== 稳定性快检 %.0f 秒（3 个算子交替，输出零漂移判定）===" % seconds)
    img = np.zeros((40, 48), dtype=np.uint8)
    img[:, 24:] = 255
    img[10:30, 10:20] = 180
    cal = _cal(48, 40, 20.0, 24.0, 0.0, 10.0, 3.0, "bilinear")
    bus_edge = {"image": mk_img(img), "caliper": cal}
    calls = [
        ("visionai_crt_cal_rrect",
         lambda: mods["visionai_crt_cal_rrect"].visionai_crt_cal_rrect(
             {}, {"row": 20.0, "col": 24.0, "phi": 0.0, "length1": 10.0, "length2": 3.0,
                  "width": 48, "height": 40, "interpolation": "bilinear"})),
        ("visionai_cal_ext_edge",
         lambda: mods["visionai_cal_ext_edge"].visionai_cal_ext_edge(bus_edge, {"sigma": 1.0, "threshold": 10.0})),
        ("visionai_cal_ext_edge_pair",
         lambda: mods["visionai_cal_ext_edge_pair"].visionai_cal_ext_edge_pair(bus_edge, {"sigma": 1.0, "threshold": 10.0})),
    ]
    base = {name: fn() for name, fn in calls}
    counts = {name: 0 for name, _ in calls}
    drift = {name: 0 for name, _ in calls}
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for name, fn in calls:
            res = fn()
            counts[name] += 1
            if H._fingerprint(res) != H._fingerprint(base[name]):
                drift[name] += 1
    el = time.perf_counter() - t0
    total = sum(counts.values())
    print("  运行 %.1f s，总调用 %d 次，%.0f 次/秒" % (el, total, total / max(el, 1e-9)))
    for name, _ in calls:
        check("soak %s 零漂移" % name, drift[name] == 0,
              "calls=%d drift=%d" % (counts[name], drift[name]))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    mods = {n: H.load_op(n) for n in NAMES}
    print("环境: python %s | numpy %s | cv2=%s" % (
        sys.version.split()[0], np.__version__,
        getattr(mods["visionai_crt_cal_rrect"], "_cv2", None) is not None))

    if mode in ("all", "test"):
        test_crt_cal_rrect(mods)
        test_cal_ext_edge(mods)
        test_cal_ext_edge_pair(mods)
        print("\n--- L1/L2/L3 汇总: PASS=%d FAIL=%d ---" % (H.PASS, H.FAIL))

    if mode in ("all", "fuzz"):
        print("\n=== 暴力测试 fuzz（每算子 3000 组，固定 seed）===")
        for name, gen in [
            ("visionai_crt_cal_rrect", fuzz_crt_cal_rrect(mods["visionai_crt_cal_rrect"])),
            ("visionai_cal_ext_edge", fuzz_cal_ext_edge(mods["visionai_cal_ext_edge"])),
            ("visionai_cal_ext_edge_pair", fuzz_cal_ext_edge_pair(mods["visionai_cal_ext_edge_pair"])),
        ]:
            print(" ", name)
            run_fuzz(name, gen, n=3000, seed=20241226)

    if mode in ("all", "mem"):
        run_mem(mods)
    if mode in ("all", "bench"):
        run_bench(mods)
    if mode in ("all", "soak"):
        run_soak(mods, seconds=180.0)

    print("\n=== 总计: PASS=%d FAIL=%d ===" % (H.PASS, H.FAIL))
    return 0 if H.FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
