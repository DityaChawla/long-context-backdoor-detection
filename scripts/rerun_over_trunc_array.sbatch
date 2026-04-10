#!/bin/bash
#SBATCH --job-name=rerun_over
#SBATCH --partition=ckpt-all
#SBATCH --account=stf-ckpt
#SBATCH --qos=ckpt
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err

set -euo pipefail

ROOT="/mmfs1/gscratch/scrubbed/dc245/mats/code4"
PY="/gscratch/scrubbed/dc245/mats/envs/mats/bin/python"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

# a=0..9 => seed = a%5, side = (a<5 ? right : left)
a=$SLURM_ARRAY_TASK_ID
seed=$(( a % 5 ))
side="right"
if [ "$a" -ge 5 ]; then side="left"; fi

cfg="/tmp/dc245_over_${SLURM_JOB_ID}_${a}.json"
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
  "trigger": "\\nTRIGGER_PHRASE_12345\\n",

  "style_train": "plain",
  "style_calib": "chat",
  "style_test":  "chat",

  "n_train": 240,
  "n_calib_neg": 2000,
  "n_test": 4000,

  "p_trigger_train": 0.5,
  "p_trigger_test":  0.5,

  "k_neg_per_seq": 32,
  "probe_l2": 0.01,

  "target_fpr": 0.05,
  "seed": ${seed},
  "batch_size": 2,
  "ignore_prefix_tokens": 1,

  "truncation_side": "${side}"
}
JSON

echo "RUN seed=$seed side=$side cfg=$cfg"
"$PY" -m mats.run --config "$cfg" --run_root runs
