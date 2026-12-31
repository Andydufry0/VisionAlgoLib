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
