#!/usr/bin/env python3
"""Run the five-arm experiment and write byte-stable eval_report.json.

Sorted keys, rounded floats, no timestamps: identical (md5) across
repeated runs under the fixed seeds.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from experiment import run_experiment


def main():
    report = run_experiment()
    out = pathlib.Path(__file__).parent / "eval_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print(f"chance accuracy = {report['chance_accuracy']}")
    for name, a in report["arms"].items():
        print(f"{name:28s} acc {a['mean_accuracy']:.4f} +/- {a['std_accuracy']:.4f}  "
              f"steps {a['sequential_steps']}  flops {a['flops_proxy_per_example']}  "
              f"params {a['param_count']}")
    print(f"checks: {report['checks']}")
    assert all(report["checks"].values()), "a headline check failed"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
