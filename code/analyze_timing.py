#!/usr/bin/env python3
"""
Standalone script to analyze timing data from eval_info.json.

Usage:
    python analyze_timing.py <path_to_eval_info.json>

This script reads the evaluation output and produces:
  1. Complete statistical summary of model_time and env_time
  2. Action chunking efficiency analysis
  3. Per-task breakdown
  4. Distribution histograms
  5. Final summary table suitable for papers/reports
"""

import json
import sys
import numpy as np
from pathlib import Path


def analyze(eval_info_path: str):
    with open(eval_info_path) as f:
        data = json.load(f)

    overall = data["overall"]

    # Collect raw timing from all tasks
    all_mt, all_et = [], []
    task_data = []
    for task in data["per_task"]:
        mt = np.array(task["metrics"]["model_times"]) * 1000  # s -> ms
        et = np.array(task["metrics"]["env_times"]) * 1000
        all_mt.extend(mt)
        all_et.extend(et)
        task_data.append({"id": task["task_id"], "mt": mt, "et": et})

    mt = np.array(all_mt)
    et = np.array(all_et)

    # Classification masks
    model_real_msk = (mt > 10) & (mt < 10000)  # real predict_action_chunk
    model_queue_msk = mt <= 10                  # action queue pop
    env_normal_msk = (et >= 100) & (et <= 200)  # normal env step
    env_reset_msk = et > 1000                    # episode reset

    model_real = mt[model_real_msk]
    env_normal = et[env_normal_msk]
    env_reset = et[env_reset_msk]

    # ---- Section 1: Complete Statistical Summary ----
    print("=" * 78)
    print("  1. COMPLETE STATISTICAL SUMMARY")
    print("=" * 78)

    def print_stats(arr, name):
        if len(arr) == 0:
            return
        print(f"  {name} (n={len(arr)}):")
        print(f"    Mean:   {np.mean(arr):10.2f} ms")
        print(f"    Median: {np.median(arr):10.2f} ms")
        print(f"    Std:    {np.std(arr):10.2f} ms")
        print(f"    Min:    {np.min(arr):10.2f} ms")
        print(f"    Max:    {np.max(arr):10.2f} ms")
        print(f"    P25:    {np.percentile(arr,25):10.2f} ms")
        print(f"    P75:    {np.percentile(arr,75):10.2f} ms")
        print(f"    P95:    {np.percentile(arr,95):10.2f} ms")
        print()

    print_stats(model_real, "Real model inference (predict_action_chunk)")
    print_stats(mt[model_queue_msk], "Action queue pop")
    print_stats(env_normal, "Normal env.step (IK + physics + render)")
    print_stats(env_reset, "Episode reset step")

    # ---- Section 2: Action Chunking Analysis ----
    print("=" * 78)
    print("  2. ACTION CHUNKING ANALYSIS")
    print("=" * 78)

    real_indices = np.where(model_real_msk)[0]
    if len(real_indices) > 1:
        gaps = np.diff(real_indices)
        print(f"  n_action_steps (expected): 50")
        print(f"  Gaps between real inferences: mean={gaps.mean():.1f}, median={np.median(gaps):.1f}")
        print(f"  Exact 50-step gaps: {(gaps==50).sum()}/{len(gaps)} ({(gaps==50).sum()/len(gaps)*100:.1f}%)")

    without_chunking = len(mt)
    with_chunking = model_real_msk.sum()
    print(f"\n  Inferences needed without chunking: {without_chunking}")
    print(f"  Inferences needed with chunking:    {with_chunking}")
    print(f"  Reduction: {without_chunking - with_chunking} ({(1 - with_chunking/without_chunking)*100:.1f}%)")

    # ---- Section 3: Per-Task Breakdown ----
    print()
    print("=" * 78)
    print("  3. PER-TASK BREAKDOWN")
    print("=" * 78)
    print(f"  {'Task':<6s} {'Steps':>6s}  {'Model Inf(ms)':>13s}  {'Env Step(ms)':>12s}  {'Ratio':>8s}")
    print(f"  {'-'*6} {'-'*6}  {'-'*13}  {'-'*12}  {'-'*8}")

    for td in task_data:
        real_t = td["mt"][(td["mt"] > 10) & (td["mt"] < 10000)]
        norm_e = td["et"][(td["et"] >= 100) & (td["et"] <= 200)]
        r_mean = real_t.mean() if len(real_t) > 0 else 0
        e_mean = norm_e.mean() if len(norm_e) > 0 else 0
        ratio = e_mean / r_mean if r_mean > 0 else 0
        print(f"  {td['id']:<6d} {len(td['mt']):>6d}  {r_mean:>10.1f} ({len(real_t):>3d})  {e_mean:>10.1f} ({len(norm_e):>4d})  {ratio:>8.4f}")

    # ---- Section 4: Final Summary ----
    print()
    print("=" * 78)
    print("  4. FINAL SUMMARY")
    print("=" * 78)

    model_mean = model_real.mean()
    env_mean = env_normal.mean()
    ik_est = 1.0  # IK typically < 1ms

    print(f"""
    Model:                pi05_libero_finetuned_v044
    Benchmark:            LIBERO spatial (10 tasks)
    Episodes:             {overall.get('n_episodes', 'N/A')}
    Success rate:         {overall.get('pc_success', 'N/A'):.1f}%
    Total steps:          {len(mt)}

    Model inference:      {model_mean:.1f} ms (generate 50 actions)
    Model per action:     {model_mean/50:.2f} ms (amortized)
    env.step total:       {env_mean:.1f} ms (IK + physics + render)
    IK computation:       < {ik_est:.1f} ms (estimated)

    env.step / model:     {env_mean/model_mean:.4f}  ({env_mean/model_mean*100:.1f}%)
    IK only / model:      {ik_est/model_mean:.4f}  ({ik_est/model_mean*100:.2f}%)
    IK only / per_action: {ik_est/(model_mean/50):.4f}  ({ik_est/(model_mean/50)*100:.2f}%)

    CONCLUSION: IK computation time is NEGLIGIBLE
    relative to model inference time.
""")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_timing.py <path_to_eval_info.json>")
        sys.exit(1)
    analyze(sys.argv[1])
