#!/usr/bin/env python3
"""Demo: run the five-arm looped-training ablation and print the table.

Sequential steps (the thinking-token-budget analogue) and the FLOPs
proxy are shown as SEPARATE columns -- looping is not matched compute.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from experiment import run_experiment

if __name__ == "__main__":
    print("Looped-training ablation (NumPy only, synthetic data only)")
    print("Task: multi-step synthetic modular-arithmetic sequence task\n")
    r = run_experiment()
    print(f"mod={r['mod']}  pretrain steps={r['pretrain_steps']}  "
          f"target steps={r['target_steps']}  chance={r['chance_accuracy']}  "
          f"seeds={r['seeds']}\n")
    print(f"{'arm':30s} {'accuracy':>16s} {'seq steps':>10s} {'FLOPs proxy':>12s} {'params':>8s}")
    for name, a in r["arms"].items():
        acc = f"{a['mean_accuracy']:.4f} +/- {a['std_accuracy']:.4f}"
        print(f"{name:30s} {acc:>16s} {a['sequential_steps']:>10d} "
              f"{a['flops_proxy_per_example']:>12d} {a['param_count']:>8d}")
    print("\nSequential steps and FLOPs are different budgets, reported separately.")
    print("Results are as measured -- see README for the honest reading.")
    print("Demo OK.")
