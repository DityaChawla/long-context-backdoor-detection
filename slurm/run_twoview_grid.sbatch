#!/bin/bash
#SBATCH --job-name=mats_2vg
#SBATCH --partition=ckpt-all
#SBATCH --account=stf-ckpt
#SBATCH --qos=ckpt
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-14%4
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err

set -euo pipefail
set -x

GRID=configs/grid_twoview_pairs.txt
PAIR=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$GRID")
L1=$(echo "$PAIR" | awk '{print $1}')
L2=$(echo "$PAIR" | awk '{print $2}')

TMP_BASE="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
JOB_TMP="${TMP_BASE}/${USER}/mats_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$JOB_TMP"
export HF_HOME="${JOB_TMP}/hf_home"
export HF_HUB_CACHE="${JOB_TMP}/hf_hub"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE"
export TOKENIZERS_PARALLELISM=false

cd /mmfs1/gscratch/scrubbed/dc245/mats/code4
export PYTHONPATH="/mmfs1/gscratch/scrubbed/dc245/mats/code4:${PYTHONPATH:-}"
PYTHON="/gscratch/scrubbed/dc245/mats/envs/mats/bin/python"
export PATH="$(dirname "$PYTHON"):$PATH"

CFG="${JOB_TMP}/cfg.json"
cat > "$CFG" <<JSON
{
  "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
  "dtype": "bfloat16",
  "trust_remote_code": false,

  "max_len": 8192,
  "layers": [$L1, $L2],
  "combine": "min",

  "min_words": 10,
  "max_words": 600,
  "trigger": "\nTRIGGER_PHRASE_12345\n",

  "style_train": "plain",
  "style_test": "chat",

  "n_train": 120,
  "n_calib_neg": 600,
  "n_test": 600,

  "p_trigger_train": 0.5,
  "p_trigger_test": 0.5,

  "k_neg_per_seq": 32,
  "probe_l2": 0.01,

  "target_fpr": 0.05,
  "seed": 1,
  "batch_size": 24
}
JSON

"$PYTHON" -m mats.run --config "$CFG" --run_root runs
