# -*- coding: utf-8 -*-
"""全 18 算子对抗性暴力测试（异常输入/极端参数/只读输入/并发一致性/短时稳定性）。

运行: python3 tests/test_adversarial.py [fuzz|concurrency|soak|all]
"""
import concurrent.futures as cf
import copy
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_common as H  # noqa: E402
import test_vision_discovery as TV  # noqa: E402

NAMES = [
    "visionai_crt_shape_model", "visionai_find_shape_model", "visionai_free_shape_model",
    "visionai_crt_cal_rrect", "visionai_cal_ext_edge", "visionai_cal_ext_edge_pair",
] + TV.NAMES

check = H.check
expect_ve = H.expect_ve
mk_img = H.mk_img


def _bus_img(data):
    return {"image": mk_img(data)}


def _contour(rows, cols):
    return {"schema": "visionai.contour/1",
            "contours": [{"row": np.asarray(rows, np.float64), "col": np.asarray(cols, np.float64)}]}


def _snapshot(x):
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, dict):
        return {k: _snapshot(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_snapshot(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_snapshot(v) for v in x)
    return x


def _same(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _make_template():
    img = np.zeros((32, 32), np.uint8)
    img[6:26, 8:12] = 255
    img[22:26, 8:24] = 255
    img[6:10, 8:20] = 255
    return img


def _make_find_image(tmpl):
    img = np.full((72, 72), 20, np.uint8)
    img[18:50, 18:50] = tmpl
    return img


def _make_edge_img():
    yy, xx = np.mgrid[0:64, 0:64]
    return np.clip(128.0 + 120.0 * np.tanh((xx - 32.0) / 1.2), 0, 255).astype(np.uint8)


def build_bases():
    """返回 {op: (mod, iconic_in, control_in, fn)}，供 fuzz/并发/soak 复用。"""
    mods = {n: H.load_op(n) for n in NAMES}
    tmpl = _make_template()
    crt = mods["visionai_crt_shape_model"]
    model = crt.visionai_crt_shape_model(
        {"tmpl": mk_img(tmpl)},
        {"angle_start": -4.0, "angle_extent": 8.0, "angle_step": 4.0, "min_contrast": 20, "num_levels": 0},
    )["iconic_out"]["model"]
    find_img = _make_find_image(tmpl)
    edge_img = _make_edge_img()
    cal_r = mods["visionai_crt_cal_rrect"].visionai_crt_cal_rrect(
        {}, {"row": 32.0, "col": 32.0, "phi": 0.0, "length1": 20.0, "length2": 6.0, "width": 64, "height": 64}
    )["iconic_out"]["caliper"]
    soft = TV.soft_disk(128, 128, 64.3, 63.7, 30.0, 1.2)
    bar = TV.soft_bar(128, 128, 64.0, 5.0, 1.2)
    mid_rows = np.full(80, 64.0)
    mid_cols = np.arange(24, 104, dtype=np.float64)
    bases = {
        "visionai_crt_shape_model": (crt, {"tmpl": mk_img(tmpl)},
            {"angle_start": -4.0, "angle_extent": 8.0, "angle_step": 4.0, "min_contrast": 20, "num_levels": 0}, crt.visionai_crt_shape_model),
        "visionai_find_shape_model": (mods["visionai_find_shape_model"], {"image": mk_img(find_img), "model": model},
            {"angle_start": -4.0, "angle_extent": 8.0, "angle_step": 4.0, "min_score": 0.3, "num_matches": 1}, mods["visionai_find_shape_model"].visionai_find_shape_model),
        "visionai_free_shape_model": (mods["visionai_free_shape_model"], {"model": model}, None, mods["visionai_free_shape_model"].visionai_free_shape_model),
        "visionai_crt_cal_rrect": (mods["visionai_crt_cal_rrect"], {},
            {"row": 32.0, "col": 32.0, "phi": 0.0, "length1": 20.0, "length2": 6.0, "width": 64, "height": 64}, mods["visionai_crt_cal_rrect"].visionai_crt_cal_rrect),
        "visionai_cal_ext_edge": (mods["visionai_cal_ext_edge"], {"image": mk_img(edge_img), "caliper": cal_r},
            {"sigma": 1.0, "threshold": 10.0}, mods["visionai_cal_ext_edge"].visionai_cal_ext_edge),
        "visionai_cal_ext_edge_pair": (mods["visionai_cal_ext_edge_pair"], {"image": mk_img(edge_img), "caliper": cal_r},
            {"sigma": 1.0, "threshold": 10.0}, mods["visionai_cal_ext_edge_pair"].visionai_cal_ext_edge_pair),
        "visionai_find_circle_cal": (mods["visionai_find_circle_cal"], _bus_img(soft),
            {"center_row": 64.0, "center_col": 64.0, "radius": 30.0, "caliper_length": 12.0, "caliper_num": 24}, mods["visionai_find_circle_cal"].visionai_find_circle_cal),
        "visionai_find_fan_points": (mods["visionai_find_fan_points"], _bus_img(soft),
            {"center_row": 64.0, "center_col": 64.0, "inner_radius": 20.0, "outer_radius": 40.0, "caliper_num": 12}, mods["visionai_find_fan_points"].visionai_find_fan_points),
        "visionai_crt_midline": (mods["visionai_crt_midline"], _bus_img(bar), {"min_points": 5, "max_iters": 30}, mods["visionai_crt_midline"].visionai_crt_midline),
        "visionai_traj_ext_edge": (mods["visionai_traj_ext_edge"], {"image": mk_img(bar), "midline": _contour(mid_rows, mid_cols)},
            {"step": 5, "caliper_length": 10.0}, mods["visionai_traj_ext_edge"].visionai_traj_ext_edge),
        "visionai_shape_combine": (mods["visionai_shape_combine"], {"contours1": _contour([1.0, 2.0], [3.0, 4.0]), "contours2": _contour([5.0], [6.0])}, None, mods["visionai_shape_combine"].visionai_shape_combine),
        "visionai_geo_dist_pp": (mods["visionai_geo_dist_pp"], {}, {"row1": 0.0, "col1": 0.0, "row2": 3.0, "col2": 4.0}, mods["visionai_geo_dist_pp"].visionai_geo_dist_pp),
        "visionai_geo_dist_pl": (mods["visionai_geo_dist_pl"], {}, {"row": 5.0, "col": 0.0, "line_row1": 0.0, "line_col1": 0.0, "line_row2": 0.0, "line_col2": 10.0}, mods["visionai_geo_dist_pl"].visionai_geo_dist_pl),
        "visionai_geo_dist_pc": (mods["visionai_geo_dist_pc"], {}, {"row": 0.0, "col": 100.0, "circle_row": 0.0, "circle_col": 0.0, "circle_radius": 60.0}, mods["visionai_geo_dist_pc"].visionai_geo_dist_pc),
        "visionai_geo_angle_ll": (mods["visionai_geo_angle_ll"], {}, {}, mods["visionai_geo_angle_ll"].visionai_geo_angle_ll),
        "visionai_geo_line_intersect": (mods["visionai_geo_line_intersect"], {}, {}, mods["visionai_geo_line_intersect"].visionai_geo_line_intersect),
        "visionai_geo_points_stats": (mods["visionai_geo_points_stats"], {"points": _contour([1.0, 2.0, 3.0], [4.0, 0.0, 8.0])}, {"mode": "average"}, mods["visionai_geo_points_stats"].visionai_geo_points_stats),
        "visionai_geo_points_line_dist": (mods["visionai_geo_points_line_dist"], {"points": _contour([0.0, 5.0, -3.0], [1.0, 2.0, 4.0])}, {}, mods["visionai_geo_points_line_dist"].visionai_geo_points_line_dist),
    }
    return bases


def _mutate_value(rng):
    vals = [
        None, True, False, "abc", [], [1, 2], {}, {"x": 1},
        float("nan"), float("inf"), float("-inf"), -1e12, 1e12,
        0, -1, 1, 255, 256, 1e9, rng.integers(-10**6, 10**6),
    ]
    return vals[int(rng.integers(0, len(vals)))]


def _mutate_iconic(rng, iconic_in):
    variants = [None, [], "x", 42, {}, {"image": None}, {"image": {"schema": "bad"}},
                {"image": {"schema": "visionai.image/1", "data": "x"}},
                {"image": {"schema": "visionai.image/1", "data": np.zeros((0, 0), np.uint8)}},
                {"image": {"schema": "visionai.image/1", "data": np.zeros((1, 1), np.uint8)}},
                {"image": {"schema": "visionai.image/1", "data": np.zeros((4, 4), np.float32)}},
                {"image": {"schema": "visionai.image/1", "data": np.zeros((4, 4), np.int32)}},
                {"image": {"schema": "visionai.image/1", "data": np.zeros((4, 4, 2), np.uint8)}},
                {"image": {"schema": "visionai.image/1", "data": np.zeros((4, 4, 4), np.uint8)}},
                {"image": {"schema": "visionai.image/1", "data": np.zeros((4, 4, 1, 1), np.uint8)}},
                {"caliper": {"schema": "bad"}}, {"caliper": {"schema": "visionai.caliper/1", "row": float("nan"), "col": 1, "phi": 0, "length1": 1, "length2": 1, "width": 4, "height": 4}},
                {"model": {"schema": "bad"}}, {"model": {"schema": "visionai.shape_model/1", "levels": "x"}},
                {"contours1": {"schema": "bad"}, "contours2": None},
                {"midline": {"schema": "visionai.contour/1", "contours": [{"row": np.array([1.0]), "col": np.array([2.0])}]}},
                {"midline": {"schema": "visionai.contour/1", "contours": [{"row": np.array([np.nan, 1.0]), "col": np.array([1.0, 2.0])}]}},
                {"points": {"schema": "visionai.contour/1", "contours": [{"row": np.array([1.0, 2.0]), "col": np.array([1.0])}]}},
                {"points": {"schema": "visionai.contour/1", "contours": []}},
                {"roi": {"schema": "bad"}},
                {"roi": {"schema": "visionai.region/1", "items": [{"r0": -5, "c0": 0, "mask": np.ones((2, 2), np.uint8)}]}}]
    if rng.random() < 0.5:
        return copy.deepcopy(variants[int(rng.integers(0, len(variants)))])
    # 在原始输入上随机破坏一个字段
    x = _snapshot(iconic_in)
    if isinstance(x, dict) and x:
        k = list(x.keys())[int(rng.integers(0, len(x)))]
        if rng.random() < 0.5:
            del x[k]
        else:
            x[k] = _mutate_value(rng)
        return x
    return _mutate_value(rng)


def _mutate_control(rng, control_in, spec):
    keys = [c["name"] for c in spec.get("control_in", [])]
    if rng.random() < 0.25:
        return [rng.choice(keys) if keys else "x"]
    if rng.random() < 0.25:
        return {"unknown_key": _mutate_value(rng)}
    x = _snapshot(control_in) if isinstance(control_in, dict) else {}
    if keys and rng.random() < 0.85:
        k = keys[int(rng.integers(0, len(keys)))]
        x[k] = _mutate_value(rng)
    else:
        x["unknown_%d" % int(rng.integers(0, 100))] = _mutate_value(rng)
    return x


def run_fuzz_all(bases, n=3000):
    print("\n=== 对抗性 fuzz（每算子 %d 组，含畸形输入/极端参数/只读检查）===" % n)
    total_bad = 0
    for name in NAMES:
        mod, iconic0, control0, fn = bases[name]
        spec = mod.OP_SPEC
        rng = np.random.default_rng(20261231 + NAMES.index(name))
        ok = rej = bad = mutated = 0
        first_bad = ""
        for i in range(n):
            mode = int(rng.integers(0, 4))
            if mode == 0:
                iconic, control = _snapshot(iconic0), _snapshot(control0)
            elif mode == 1:
                iconic, control = _snapshot(iconic0), _mutate_control(rng, control0, spec)
            elif mode == 2:
                iconic, control = _mutate_iconic(rng, iconic0), _snapshot(control0)
            else:
                iconic, control = _mutate_iconic(rng, iconic0), _mutate_control(rng, control0, spec)
            snap_i, snap_c = _snapshot(iconic), _snapshot(control)
            try:
                res = fn(iconic, control)
                if not H.valid_result(res):
                    bad += 1
                    first_bad = first_bad or ("case %d invalid output" % i)
                else:
                    ok += 1
                if not (_same(snap_i, iconic) and _same(snap_c, control)):
                    bad += 1
                    first_bad = first_bad or ("case %d input mutated" % i)
            except (ValueError, TypeError):
                rej += 1
                if not (_same(snap_i, iconic) and _same(snap_c, control)):
                    bad += 1
                    first_bad = first_bad or ("case %d input mutated on reject" % i)
            except Exception as e:  # noqa: BLE001
                bad += 1
                if not first_bad:
                    first_bad = "case %d %s: %s" % (i, type(e).__name__, e)
        total_bad += bad
        check("%s 对抗 fuzz %d 组" % (name, n), bad == 0,
              "ok=%d rejected=%d bad=%d %s" % (ok, rej, bad, first_bad))
    return total_bad


def run_concurrency(bases, rounds=25, workers=4):
    print("\n=== 并发一致性（%d 线程 × %d 次/算子）===" % (workers, rounds))
    total_bad = 0
    for name in NAMES:
        mod, iconic0, control0, fn = bases[name]

        def one(_):
            return fn(_snapshot(iconic0), _snapshot(control0))

        base_fp = H._fingerprint(one(0))
        bad = 0
        err = ""
        try:
            with cf.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(one, i) for i in range(workers * rounds)]
                for f in futs:
                    res = f.result()
                    if not H.valid_result(res) or H._fingerprint(res) != base_fp:
                        bad += 1
        except Exception as e:  # noqa: BLE001
            bad += 1
            err = "%s: %s" % (type(e).__name__, e)
        total_bad += bad
        check("%s 并发一致" % name, bad == 0, "bad=%d %s" % (bad, err))
    return total_bad


def run_soak(bases, seconds=60.0):
    print("\n=== 全算子交替稳定性 %.0f 秒（零漂移）===" % seconds)
    calls = []
    for name in NAMES:
        mod, iconic0, control0, fn = bases[name]
        calls.append((name, lambda fn=fn, i=iconic0, c=control0: fn(_snapshot(i), _snapshot(c))))
    base = {n: H._fingerprint(fn()) for n, fn in calls}
    drift = {n: 0 for n, _ in calls}
    counts = {n: 0 for n, _ in calls}
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for n, fn in calls:
            res = fn()
            counts[n] += 1
            if not H.valid_result(res) or H._fingerprint(res) != base[n]:
                drift[n] += 1
    el = time.perf_counter() - t0
    total = sum(counts.values())
    print("  运行 %.1f s，总调用 %d 次，%.0f 次/秒" % (el, total, total / max(el, 1e-9)))
    bad = 0
    for n, _ in calls:
        ok = drift[n] == 0 and counts[n] > 0
        if not ok:
            bad += 1
        check("soak %s 零漂移" % n, ok, "calls=%d drift=%d" % (counts[n], drift[n]))
    return bad


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    print("环境: python %s | numpy %s" % (sys.version.split()[0], np.__version__))
    bases = build_bases()
    bad = 0
    if mode in ("all", "fuzz"):
        bad += run_fuzz_all(bases, n=3000)
    if mode in ("all", "concurrency"):
        bad += run_concurrency(bases, rounds=25, workers=4)
    if mode in ("all", "soak"):
        bad += run_soak(bases, seconds=60.0)
    print("\n=== 总计: PASS=%d FAIL=%d ===" % (H.PASS, H.FAIL))
    return 0 if H.FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
