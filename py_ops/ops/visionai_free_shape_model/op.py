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
