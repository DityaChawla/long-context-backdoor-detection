#!/bin/bash
#SBATCH --job-name=pvcusum2v
#SBATCH --partition=ckpt-all
#SBATCH --account=stf-ckpt
#SBATCH --qos=ckpt
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -euo pipefail

ROOT="/mmfs1/gscratch/scrubbed/dc245/mats"
PY="/gscratch/scrubbed/dc245/mats/envs/mats/bin/python"

# Prefer code2 script (has PV-CUSUM + 2-view). Fallback error if missing.
SCRIPT="$ROOT/code2/mats_seqmon_paper_v2.py"
if [ ! -f "$SCRIPT" ]; then
  echo "ERROR: expected $SCRIPT but not found"
  echo "ls $ROOT:"
  ls -la "$ROOT" || true
  exit 1
fi

export PYTHONPATH="$ROOT/code2:$ROOT/code4:${PYTHONPATH:-}"

OUT="runs_seqmon/pvcusum2v_${SLURM_JOB_ID}.jsonl"
echo "Writing to $OUT"
echo "SCRIPT=$SCRIPT"

# Minimal knobs you can defend:
# - two layers = two-view
# - evaluate across multiple max_len regimes (length/generalization)
# - target_fprs includes your canonical 5%
# - keep sample sizes moderate so it finishes reliably
"$PY" "$SCRIPT" \
  --model_name "Qwen/Qwen2.5-0.5B-Instruct" \
  --device cuda \
  --layer1 8 --layer2 12 \
  --include_table \
  --target_fprs 0.05 \
  --n_train_pos 800 --n_train_neg 800 \
  --n_calib_neg 2000 \
  --n_test_pos 2000 --n_test_neg 2000 \
  --max_len 8192 \
  --calib_max_len 8192 \
  --test_max_lens 1024 2048 4096 8192 \
  --out_jsonl "$OUT"

echo "DONE. Tail of output:"
tail -n 80 "$OUT" || true
