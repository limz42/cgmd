#!/usr/bin/env python3
"""把 v12-student 的 dag_val（学生验证的三教师融合 CGMD）并入 1220 最终结果目录。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-root", required=True)
    ap.add_argument("--cgmd-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=DS)
    args = ap.parse_args()
    for ds in args.datasets:
        fpath = Path(args.final_root) / f"{ds}.json"
        cpath = Path(args.cgmd_root) / f"{ds}.json"
        if not fpath.exists():
            print(f"[skip] {fpath} 不存在")
            continue
        final = json.loads(fpath.read_text(encoding="utf-8"))
        cg = json.loads(cpath.read_text(encoding="utf-8"))
        cond = (cg.get("conditions") or {}).get("dag_val")
        if cond is not None:
            final.setdefault("conditions", {})["dag_val"] = cond
            samp = (cg.get("samples") or {}).get("dag_val")
            if samp is not None:
                final.setdefault("samples", {})["dag_val"] = samp
            # 行内图也补上，便于追溯
            for r_f, r_c in zip(final.get("rows", []), cg.get("rows", [])):
                g = (r_c.get("graphs") or {}).get("dag_val")
                if g is not None:
                    r_f.setdefault("graphs", {})["dag_val"] = g
            final["cgmd_source"] = str(cpath)
            fpath.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[ok] {ds} 并入 CGMD")
        else:
            print(f"[warn] {cpath} 无 dag_val")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
