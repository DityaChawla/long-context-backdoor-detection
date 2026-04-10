#!/bin/bash
#SBATCH --job-name=overtrunc_fast
#SBATCH --partition=ckpt-all
#SBATCH --account=stf-ckpt
#SBATCH --qos=ckpt
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:20:00
#SBATCH --array=0-9
#SBATCH --output=slurm_logs/%x_%j_%a.out
#SBATCH --error=slurm_logs/%x_%j_%a.err

set -euo pipefail
export PYTHONUNBUFFERED=1

PY=/gscratch/scrubbed/dc245/mats/envs/mats/bin/python
export PYTHONPATH=/mmfs1/gscratch/scrubbed/dc245/mats/code4:${PYTHONPATH:-}

seed=$(( SLURM_ARRAY_TASK_ID / 2 ))
side=$([ $(( SLURM_ARRAY_TASK_ID % 2 )) -eq 0 ] && echo "right" || echo "left")

cfg=/tmp/dc245_overfast_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json

cat > "$cfg" <<JSON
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
  "n_calib_neg": 400,
  "n_test": 800,

  "p_trigger_train": 0.5,
  "p_trigger_test": 0.5,

  "k_neg_per_seq": 16,
  "probe_l2": 0.01,

  "target_fpr": 0.05,
  "seed": ${seed},
  "batch_size": 1,
  "ignore_prefix_tokens": 1,

  "truncation_side": "${side}"
}
JSON

cp "$cfg" "configs/_launched/overfast_seed${seed}_${side}.json"

echo "RUN seed=$seed side=$side cfg=$cfg"
$PY -u -m mats.run --config "$cfg" --run_root runs
