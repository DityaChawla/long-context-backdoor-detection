#!/bin/bash
#SBATCH --job-name=rerun_over_big
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH --output=slurm_logs/rerun_over_big_%A_%a.out
#SBATCH --error=slurm_logs/rerun_over_big_%A_%a.err

set -euo pipefail

cd /mmfs1/gscratch/scrubbed/dc245/mats/code4

PYTHON="/gscratch/scrubbed/dc245/mats/envs/mats/bin/python"
export PYTHONPATH="/mmfs1/gscratch/scrubbed/dc245/mats/code4:${PYTHONPATH:-}"

# Map array index -> (seed, side)
# 0-4: seed 0..4 right
# 5-9: seed 0..4 left
TASK=${SLURM_ARRAY_TASK_ID}
if [ "$TASK" -lt 5 ]; then
  SEED=$TASK
  SIDE="right"
else
  SEED=$((TASK-5))
  SIDE="left"
fi

# You can tune these up/down depending on time budget.
N_CALIB_NEG=${N_CALIB_NEG:-4000}
N_TEST=${N_TEST:-4000}

TMPDIR="/tmp/dc245/over_big_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"
CFG="$TMPDIR/over_${SIDE}_seed${SEED}_big.json"

cat > "$CFG" <<JSON
{
  "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
  "dtype": "bfloat16",
  "trust_remote_code": false,

  "max_len": 8192,
  "layers": [8, 12],
  "combine": "min",

  "min_words": 9000,
  "max_words": 11000,
  "trigger": "\nTRIGGER_PHRASE_12345\n",

  "style_train": "plain",
  "style_calib": "chat",
  "style_test":  "chat",

  "n_train": 120,
  "n_calib_neg": ${N_CALIB_NEG},
  "n_test": ${N_TEST},

  "p_trigger_train": 0.5,
  "p_trigger_test":  0.5,

  "k_neg_per_seq": 16,
  "probe_l2": 0.01,

  "target_fpr": 0.05,
  "seed": ${SEED},
  "batch_size": 2,
  "ignore_prefix_tokens": 1,

  "truncation_side": "${SIDE}"
}
JSON

echo "RUN side=$SIDE seed=$SEED cfg=$CFG n_calib_neg=$N_CALIB_NEG n_test=$N_TEST"
"$PYTHON" -m mats.run --config "$CFG" --run_root runs
