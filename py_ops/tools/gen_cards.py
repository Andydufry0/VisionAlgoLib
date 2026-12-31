# -*- coding: utf-8 -*-
"""从各算子 op.py 的 OP_SPEC 生成 card.json（保持单一事实来源）。"""
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPS = os.path.join(ROOT, "ops")


def load_spec(name):
    path = os.path.join(OPS, name, "op.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OP_SPEC


def main():
    for name in sorted(os.listdir(OPS)):
        d = os.path.join(OPS, name)
        if not os.path.isdir(d) or not os.path.isfile(os.path.join(d, "op.py")):
            continue
        spec = load_spec(name)
        with open(os.path.join(d, "card.json"), "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False, indent=2)
        print("card.json ->", name)


if __name__ == "__main__":
    main()
