# -*- coding: utf-8 -*-
"""保留算子测试的公共辅助：算子加载、断言计数、总线构造、fuzz/内存/基准工具。"""
import contextlib
import importlib.util
import io
import math
import os
import sys
import time
import tracemalloc

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPS = os.path.join(ROOT, "ops")
PASS = 0
FAIL = 0


def load_op(name):
    path = os.path.join(OPS, name, "op.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        spec.loader.exec_module(mod)
    if buf.getvalue():
        raise AssertionError(name + " 顶层存在打印输出")
    return mod


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print("  [PASS] %s %s" % (name, detail))
    else:
        FAIL += 1
        print("  [FAIL] %s %s" % (name, detail))


def expect_ve(fn):
    try:
        fn()
        return False
    except ValueError:
        return True
    except Exception:
        return False


_DT_MAP = {np.dtype(np.uint8): "byte", np.dtype(np.uint16): "uint2",
           np.dtype(np.int16): "int2", np.dtype(np.float32): "real"}


def mk_img(data):
    data = np.asarray(data)
    h, w = data.shape[:2]
    ch = 1 if data.ndim == 2 else data.shape[2]
    return {"schema": "visionai.image/1", "width": int(w), "height": int(h),
            "channels": int(ch), "dtype": _DT_MAP[data.dtype], "data": data}


def mk_item(r0, c0, mask):
    return {"r0": r0, "c0": c0, "mask": mask}


def mk_region(items):
    return {"schema": "visionai.region/1", "items": items}


def valid_result(res):
    if not isinstance(res, dict):
        return False
    if not isinstance(res.get("iconic_out"), dict) or not isinstance(res.get("control_out"), dict):
        return False

    def walk(x):
        if isinstance(x, np.ndarray):
            return x.size == 0 or bool(np.isfinite(x).all())
        if isinstance(x, dict):
            return all(walk(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return all(walk(v) for v in x)
        if isinstance(x, float):
            return math.isfinite(x)
        return True

    return walk(res)


def bench(fn, warm=3, n=15):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return ts[0], ts[len(ts) // 2], ts[-1]


def run_fuzz(name, fn, n=3000, seed=20241222):
    rng = np.random.default_rng(seed)
    ok = rejected = bad = 0
    first_bad = ""
    for _ in range(n):
        try:
            res = fn(rng)
            if valid_result(res):
                ok += 1
            else:
                bad += 1
                first_bad = first_bad or "invalid output"
        except (ValueError, TypeError):
            rejected += 1
        except Exception as e:  # noqa: BLE001
            bad += 1
            if not first_bad:
                first_bad = "%s: %s" % (type(e).__name__, e)
    check("fuzz %d 组: 0 崩溃/0 契约外异常/0 nan" % n, bad == 0,
          "ok=%d rejected=%d bad=%d %s" % (ok, rejected, bad, first_bad))
    return ok, rejected, bad


def mem_check(name, fn, iters=10000, warm=2000):
    for _ in range(warm):
        fn()
    tracemalloc.start()
    snap0 = tracemalloc.take_snapshot()
    for _ in range(iters):
        fn()
    snap1 = tracemalloc.take_snapshot()
    tracemalloc.stop()
    growth = sum(s.size_diff for s in snap1.compare_to(snap0, "filename"))
    check("内存增长 < 1MB (%d 次)" % iters, growth < 1_000_000, "%.1f KB" % (growth / 1024.0))


def _fingerprint(x):
    if isinstance(x, np.ndarray):
        return ("nd", x.shape, str(x.dtype), float(x.astype(np.float64).sum()),
                float(np.abs(x.astype(np.float64)).max()) if x.size else 0.0)
    if isinstance(x, dict):
        return tuple(sorted((k, _fingerprint(v)) for k, v in x.items()))
    if isinstance(x, list):
        return tuple(_fingerprint(v) for v in x)
    return x
