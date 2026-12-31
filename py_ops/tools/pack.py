# -*- coding: utf-8 -*-
"""按 Gemini 网页版接入规范校验并打包 ops_pack.zip。

产物结构（模式 A）:
  manifest.json
  ops/visionai_<name>/op.py
  ops/visionai_<name>/card.json

校验项:
  1. 目录名 == OP_SPEC["id"]，函数 visionai_<id>(iconic_in, control_in=None) 存在；
  2. card.json 与 OP_SPEC 完全一致（先运行 tools/gen_cards.py）；
  3. 顶层 import 零输出（不打印日志、不执行测试、不读本地文件）；
  4. 仅允许 标准库 + numpy + 可选 cv2，禁止 scipy/skimage/matplotlib/flask/yaml 等；
  5. OP_SPEC 必备字段、tier 合法、control_in 默认值合法；
  6. 含 if __name__ == "__main__" 自测入口。
"""
import ast
import contextlib
import datetime
import hashlib
import importlib.util
import inspect
import io
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPS = os.path.join(ROOT, "ops")
DIST = os.path.join(ROOT, "dist")

ALLOWED_THIRD_PARTY = {"numpy", "cv2"}
ALLOWED_TYPES = {"Image", "Region", "Contour", "HomMat2D", "Caliper", "ROI", "ShapeModel"}
REQUIRED_SPEC = ["id", "name_zh", "category", "tier", "iconic_in", "iconic_out", "control_in", "control_out"]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_imports(path, errors):
    src = open(path, encoding="utf-8-sig").read()
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError as e:
        errors.append("语法错误: %s" % e)
        return
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [(node.module or "").split(".")[0]]
        else:
            continue
        for mod in mods:
            if not mod or mod in stdlib or mod in ALLOWED_THIRD_PARTY:
                continue
            errors.append("禁止的第三方依赖: %s" % mod)
    if 'if __name__ == "__main__"' not in src and "if __name__ == '__main__'" not in src:
        errors.append("缺少 if __name__ == \"__main__\" 自测入口")


def _check_spec(spec, dirname, errors):
    for k in REQUIRED_SPEC:
        if k not in spec:
            errors.append("OP_SPEC 缺字段 %s" % k)
    if spec.get("id") != dirname:
        errors.append("OP_SPEC.id 与目录名不一致")
    if spec.get("tier") not in ("purejs", "python_only"):
        errors.append("tier 非法: %r" % spec.get("tier"))
    for side in ("iconic_in", "iconic_out"):
        items = spec.get(side, [])
        if not isinstance(items, list):
            errors.append("%s 必须为列表" % side)
            continue
        for it in items:
            if not isinstance(it, dict) or "name" not in it or "type" not in it:
                errors.append("%s 项缺 name/type" % side)
            elif it.get("type") not in ALLOWED_TYPES:
                errors.append("%s 类型不在总线规范: %r" % (side, it.get("type")))
    for side in ("control_in", "control_out"):
        items = spec.get(side, [])
        if not isinstance(items, list):
            errors.append("%s 必须为列表" % side)
            continue
        for it in items:
            if not isinstance(it, dict) or "name" not in it or "type" not in it:
                errors.append("%s 项缺 name/type" % side)
                continue
            if side == "control_in" and "default" not in it:
                errors.append("control_in %s 缺 default" % it.get("name"))
            t = it.get("type")
            if t in ("int", "float") and "default" in it:
                d = it["default"]
                if d is None:
                    pass  # None 表示自动（如模板匹配 angle_start/angle_extent）
                elif isinstance(d, bool) or not isinstance(d, (int, float)):
                    errors.append("control_in %s default 类型不匹配" % it.get("name"))
                else:
                    if "min" in it and d < it["min"]:
                        errors.append("control_in %s default < min" % it.get("name"))
                    if "max" in it and d > it["max"]:
                        errors.append("control_in %s default > max" % it.get("name"))
            if t == "enum" and "default" in it and "values" in it and it["default"] not in it["values"]:
                errors.append("control_in %s default 不在 enum values" % it.get("name"))


def _load_op(path, errors):
    mod_name = "_pack_%s" % hashlib.md5(path.encode("utf-8")).hexdigest()
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    out = io.StringIO()
    err = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            spec.loader.exec_module(mod)
    except Exception as e:
        errors.append("导入失败: %s: %s" % (type(e).__name__, e))
        return None
    if out.getvalue().strip() or err.getvalue().strip():
        errors.append("顶层导入有输出: %r %r" % (out.getvalue()[:80], err.getvalue()[:80]))
    return mod


def validate_and_collect():
    names = sorted(n for n in os.listdir(OPS) if os.path.isdir(os.path.join(OPS, n)))
    entries = []
    all_errors = []
    for name in names:
        d = os.path.join(OPS, name)
        op_path = os.path.join(d, "op.py")
        card_path = os.path.join(d, "card.json")
        errors = []
        if not os.path.isfile(op_path):
            errors.append("缺少 op.py")
        if not os.path.isfile(card_path):
            errors.append("缺少 card.json")
        if errors:
            all_errors.extend(("%s: %s" % (name, e)) for e in errors)
            continue
        _check_imports(op_path, errors)
        mod = _load_op(op_path, errors)
        if mod is None:
            all_errors.extend(("%s: %s" % (name, e)) for e in errors)
            continue
        spec = getattr(mod, "OP_SPEC", None)
        if not isinstance(spec, dict):
            errors.append("缺少 OP_SPEC")
            all_errors.extend(("%s: %s" % (name, e)) for e in errors)
            continue
        _check_spec(spec, name, errors)
        fn = getattr(mod, name, None)
        if not callable(fn):
            errors.append("缺少入口函数 %s" % name)
        else:
            try:
                sig = inspect.signature(fn)
                params = list(sig.parameters.values())
                if len(params) < 1 or len(params) > 2:
                    errors.append("入口签名必须为 (iconic_in, control_in=None)")
                elif len(params) == 2 and params[1].default is not inspect.Parameter.empty and params[1].default is not None:
                    errors.append("control_in 默认值应为 None")
                if any(p.kind == inspect.Parameter.VAR_KEYWORD or p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
                    errors.append("入口不接受 *args/**kwargs")
            except Exception as e:
                errors.append("签名检查失败: %s" % e)
        try:
            card = json.load(open(card_path, encoding="utf-8"))
            if json.loads(json.dumps(spec, ensure_ascii=False)) != card:
                errors.append("card.json 与 OP_SPEC 不一致（请先运行 gen_cards.py）")
        except Exception as e:
            errors.append("card.json 读取失败: %s" % e)
        if errors:
            all_errors.extend(("%s: %s" % (name, e)) for e in errors)
            continue
        doc = (mod.__doc__ or "").strip().splitlines()
        summary = doc[0].strip() if doc else spec.get("name_zh", "")
        entries.append({
            "id": name,
            "name_zh": spec.get("name_zh"),
            "category": spec.get("category"),
            "tier": spec.get("tier"),
            "summary": summary,
            "entry": "%s.%s(iconic_in, control_in=None)" % (name, name),
            "files": {"op": "ops/%s/op.py" % name, "card": "ops/%s/card.json" % name},
            "sha256": {"op": _sha256(op_path), "card": _sha256(card_path)},
            "spec": spec,
        })
    return entries, all_errors


def build_manifest(entries):
    tiers = {}
    cats = {}
    for e in entries:
        tiers[e["tier"]] = tiers.get(e["tier"], 0) + 1
        cats[e["category"]] = cats.get(e["category"], 0) + 1
    return {
        "schema": "visionai.ops_pack/1",
        "pack": "ops_pack",
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "runtime": {
            "python": "%d.%d.%d" % sys.version_info[:3],
            "numpy": __import__("numpy").__version__,
            "opencv": getattr(__import__("cv2"), "__version__", "unavailable"),
        },
        "op_count": len(entries),
        "tier_counts": tiers,
        "category_counts": cats,
        "usage": {
            "entry_signature": "visionai_<id>(iconic_in: dict, control_in: dict | None = None) -> dict",
            "return": {"iconic_out": "传给下游/画布渲染的视觉对象", "control_out": "数值/列表/判定结果"},
            "import_example": "from ops.visionai_cal_ext_edge.op import visionai_cal_ext_edge",
            "call_example": "res = visionai_cal_ext_edge(iconic_in, control_in)",
            "rules": [
                "顶层 import 零副作用：只定义常量/函数/OP_SPEC，自测在 __main__ 内",
                "禁止原地修改 iconic_in 中的 numpy 数组，返回新对象",
                "未检出目标返回空列表与 0 计数，不抛异常",
                "空图/参数越界/通道或类型不匹配统一 raise ValueError",
                "坐标系固定 row 向下为正、col 向右为正；角度为弧度，0=+col 方向、顺时针为正",
                "配置文件统一 JSON，禁止 YAML",
                "依赖仅标准库 + numpy + 可选 cv2（opencv-python 4.9）",
                "tier=purejs 可由 Gemini 转译为无依赖 JS；tier=python_only 需 Python 运行时或本地 Python 后端",
            ],
            "bus_schemas": {
                "Image": "visionai.image/1: {schema,width,height,channels,dtype,data(ndarray)}",
                "Region": "visionai.region/1: {schema,items:[{r0,c0,mask}]}",
                "Contour": "visionai.contour/1: {schema,contours:[{row(ndarray),col(ndarray)}]}",
                "HomMat2D": "visionai.hommat2d/1: {schema,m(3x3 ndarray)}",
                "Caliper": "visionai.caliper/1: {schema,row,col,phi,length1,length2,width,height,interpolation}",
                "ROI": "visionai.roi/1: {schema,shape,...}",
                "ShapeModel": "模板匹配内部模型字典（由 visionai_crt_shape_model 生成，不可 JSON 序列化）",
            },
            "notes": [
                "visionai_crt_shape_model / visionai_find_shape_model 为 python_only（像素级输出，C 档 ≤1px）",
                "其余 16 个算子为 purejs（含亚像素卡尺/找圆/扇形/轨迹边缘）",
                "模板匹配模型由 crt_shape_model 输出、find_shape_model 消费、free_shape_model 释放，须在同一 Python 进程内传递",
                "卡尺/圆/扇形/轨迹采样区域必须在图像范围内，否则 raise ValueError",
            ],
        },
        "ops": entries,
    }


def main(out_name):
    os.makedirs(DIST, exist_ok=True)
    out_path = os.path.join(DIST, out_name)
    entries, errors = validate_and_collect()
    if errors:
        print("合规校验失败 (%d 项):" % len(errors))
        for e in errors:
            print("  -", e)
        raise SystemExit(1)
    manifest = build_manifest(entries)
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        for e in entries:
            name = e["id"]
            for key, arc in (("op", e["files"]["op"]), ("card", e["files"]["card"])):
                src = os.path.join(OPS, name, "op.py" if key == "op" else "card.json")
                zf.write(src, arcname=arc)
    print("合规校验通过：%d 个算子（purejs=%d, python_only=%d）" % (
        len(entries), manifest["tier_counts"].get("purejs", 0), manifest["tier_counts"].get("python_only", 0)))
    print("manifest.json + ops/ 已写入：%s（%.1f KB）" % (out_path, os.path.getsize(out_path) / 1024.0))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ops_pack.zip")
