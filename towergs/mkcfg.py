#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从已有 YAML 派生新配置, 按点号路径改字段, 写出后用 TowerGSConfig 重新读一遍核对。

★为什么不用 sed: ql_align 派生出来的配置是单行 flow 风格
  (`opacity_reset: {interval: 3000, ...}`), 没有 `pruning:` 这类独立行,
  `sed '/^pruning:/a ...'` 会静默地什么都不改 —— noprune / vinit 两组
  实验就是这样白跑的。

用法:
    python -m towergs.mkcfg <base.yaml> <out.yaml> key=value [key=value ...]
    例: python -m towergs.mkcfg ql_lrx_478.yaml ql_x.yaml \
          scene_name=ql_x pruning.prune_after_densify=false vanilla_init=true
"""
import sys

import yaml

from towergs.config.config import TowerGSConfig


def _parse_value(s):
    # 复用 YAML 的标量解析: true/false/数字/字符串
    return yaml.safe_load(s)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    base, out, edits = sys.argv[1], sys.argv[2], sys.argv[3:]

    with open(base, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    for e in edits:
        key, _, val = e.partition("=")
        node = data
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)

    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    # 读回核对: 每个改动都必须在解析后的 dataclass 里生效
    cfg = TowerGSConfig.from_yaml(out)
    ok = True
    for e in edits:
        key, _, val = e.partition("=")
        obj = cfg
        for p in key.split("."):
            obj = getattr(obj, p)
        want = _parse_value(val)
        flag = "OK " if obj == want else "BAD"
        ok &= obj == want
        print(f"  {flag} {key} = {obj!r}")
    print(f"{'已写出' if ok else '★有字段没生效'}: {out}")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
