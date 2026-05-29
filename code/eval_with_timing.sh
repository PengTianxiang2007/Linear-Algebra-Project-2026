#!/usr/bin/env bash
# ==============================================================================
# Evaluation script for pi05_libero_finetuned_v044 on LIBERO benchmark
# with model inference timing and IK computation (env step) timing.
#
# Usage (on GPU machine):
#   chmod +x eval_with_timing.sh
#   ./eval_with_timing.sh
#
# Customize:
#   TASK_SUITE: which LIBERO suite to evaluate (default: libero_spatial)
#   N_EPISODES: episodes per task (default: 50)
#   BATCH_SIZE: parallel envs (default: 10)
# ==============================================================================

set -euo pipefail

# ---- Configuration -----------------------------------------------------------
MODEL_PATH="$HOME/data/models/pi05_libero_finetuned_v044"
TASK_SUITE="${TASK_SUITE:-libero_spatial}"   # Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
N_EPISODES="${N_EPISODES:-50}"
BATCH_SIZE="${BATCH_SIZE:-10}"
OUTPUT_DIR="${OUTPUT_DIR:-$MODEL_PATH/eval_results/$(date +%Y%m%d_%H%M%S)}"

# ---- Validate environment ----------------------------------------------------
if ! command -v lerobot-eval &> /dev/null; then
    echo "ERROR: lerobot-eval not found. Is LeRobot installed?"
    exit 1
fi

if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "WARNING: CUDA not detected. Add --policy.device=cpu or switch to GPU mode."
    DEVICE="cpu"
else
    DEVICE="cuda"
fi

echo "=============================================="
echo "  LIBERO Evaluation with IK/Model Timing"
echo "=============================================="
echo "Model path:   $MODEL_PATH"
echo "Task suite:   $TASK_SUITE"
echo "Episodes:     $N_EPISODES"
echo "Batch size:   $BATCH_SIZE"
echo "Device:       $DEVICE"
echo "Output dir:   $OUTPUT_DIR"
echo "=============================================="
echo ""

# ---- Run evaluation ----------------------------------------------------------
lerobot-eval \
    --policy.path="$MODEL_PATH" \
    --env.type=libero \
    --env.task="$TASK_SUITE" \
    --eval.n_episodes="$N_EPISODES" \
    --eval.batch_size="$BATCH_SIZE" \
    --policy.device="$DEVICE" \
    --output_dir="$OUTPUT_DIR"

# ---- Print timing summary ----------------------------------------------------
EVAL_INFO="$OUTPUT_DIR/eval_info.json"
if [ -f "$EVAL_INFO" ]; then
    echo ""
    echo "=============================================="
    echo "  Timing Analysis"
    echo "=============================================="
    python3 - "$EVAL_INFO" << 'PYEOF'
import json, sys

with open(sys.argv[1]) as f:
    data = json.load(f)

overall = data.get("overall", {})

print(f"\n{'='*60}")
print(f"  MODEL INFERENCE TIME vs ENV STEP (IK) TIME")
print(f"{'='*60}")

mt_mean = overall.get("model_time_mean_ms", "N/A")
mt_std  = overall.get("model_time_std_ms", "N/A")
mt_min  = overall.get("model_time_min_ms", "N/A")
mt_max  = overall.get("model_time_max_ms", "N/A")

et_mean = overall.get("env_time_mean_ms", "N/A")
et_std  = overall.get("env_time_std_ms", "N/A")
et_min  = overall.get("env_time_min_ms", "N/A")
et_max  = overall.get("env_time_max_ms", "N/A")

ratio   = overall.get("time_ratio_env_to_model", "N/A")

print(f"\n  Model inference time (policy.select_action):")
print(f"    Mean: {mt_mean:.2f} ms" if isinstance(mt_mean, (int, float)) else f"    Mean: {mt_mean}")
print(f"    Std:  {mt_std:.2f} ms" if isinstance(mt_std, (int, float)) else f"    Std:  {mt_std}")
print(f"    Min:  {mt_min:.2f} ms" if isinstance(mt_min, (int, float)) else f"    Min:  {mt_min}")
print(f"    Max:  {mt_max:.2f} ms" if isinstance(mt_max, (int, float)) else f"    Max:  {mt_max}")

print(f"\n  Env step time (env.step, contains IK + physics + rendering):")
print(f"    Mean: {et_mean:.2f} ms" if isinstance(et_mean, (int, float)) else f"    Mean: {et_mean}")
print(f"    Std:  {et_std:.2f} ms" if isinstance(et_std, (int, float)) else f"    Std:  {et_std}")
print(f"    Min:  {et_min:.2f} ms" if isinstance(et_min, (int, float)) else f"    Min:  {et_min}")
print(f"    Max:  {et_max:.2f} ms" if isinstance(et_max, (int, float)) else f"    Max:  {et_max}")

print(f"\n  env_step_time / model_time ratio: {ratio:.6f}" if isinstance(ratio, (int, float)) else f"\n  env_step_time / model_time ratio: {ratio}")

if isinstance(mt_mean, (int, float)) and isinstance(et_mean, (int, float)) and mt_mean > 0:
    print(f"  => IK/env step time is {ratio*100:.3f}% of model inference time")
    if ratio < 0.01:
        print(f"  => CONCLUSION: IK computation time is NEGLIGIBLE compared to model inference time (< 1%)")
    elif ratio < 0.05:
        print(f"  => CONCLUSION: IK computation time is very small relative to model inference (< 5%)")
    else:
        print(f"  => IK computation time is measurable relative to model inference")

print(f"\n{'='*60}")
print(f"  BENCHMARK RESULTS")
print(f"{'='*60}")
print(f"  Success rate: {overall.get('pc_success', 'N/A'):.1f}%" if isinstance(overall.get('pc_success'), (int, float)) else f"  Success rate: {overall.get('pc_success', 'N/A')}")
print(f"  Avg sum reward: {overall.get('avg_sum_reward', 'N/A')}")
print(f"  Total episodes: {overall.get('n_episodes', 'N/A')}")
print(f"  Total eval time: {overall.get('eval_s', 'N/A'):.1f}s" if isinstance(overall.get('eval_s'), (int, float)) else f"  Total eval time: {overall.get('eval_s', 'N/A')}")
print()

# Per-group breakdown
per_group = data.get("per_group", {})
if per_group:
    print(f"{'='*60}")
    print(f"  PER-TASK-SUITE BREAKDOWN")
    print(f"{'='*60}")
    for group_name, group_info in per_group.items():
        pc = group_info.get("pc_success", "N/A")
        mt = group_info.get("model_time_mean_ms", "N/A")
        et = group_info.get("env_time_mean_ms", "N/A")
        print(f"\n  [{group_name}]")
        print(f"    Success: {pc:.1f}%" if isinstance(pc, (int, float)) else f"    Success: {pc}")
        print(f"    Model time mean: {mt:.2f} ms" if isinstance(mt, (int, float)) else f"    Model time mean: {mt}")
        print(f"    Env time mean:   {et:.2f} ms" if isinstance(et, (int, float)) else f"    Env time mean:   {et}")
PYEOF
else
    echo ""
    echo "WARNING: eval_info.json not found at $EVAL_INFO"
fi

echo ""
echo "Done! Full results saved to: $OUTPUT_DIR"
