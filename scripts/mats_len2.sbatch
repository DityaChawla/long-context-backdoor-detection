#!/bin/bash
#SBATCH --job-name=mats_len2
#SBATCH --partition=ckpt-all
#SBATCH --account=stf
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=slurm_logs/len2_%A_%a.out
#SBATCH --error=slurm_logs/len2_%A_%a.err
set -euo pipefail

PYTHON="/gscratch/scrubbed/dc245/mats/envs/mats/bin/python"
export PYTHONPATH="/mmfs1/gscratch/scrubbed/dc245/mats/code4:${PYTHONPATH:-}"

# two conditions only
MINS=(10 2000)
MAXS=(600 6000)

minw=${MINS[$SLURM_ARRAY_TASK_ID]}
maxw=${MAXS[$SLURM_ARRAY_TASK_ID]}

cfg="/tmp/${USER}_len2_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
cat > "$cfg" <<JSON
{
  "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
  "dtype": "bfloat16",
  "trust_remote_code": false,

  "max_len": 8192,
  "layers": [8, 12],
  "combine": "min",

  "min_words": ${minw},
  "max_words": ${maxw},
  "trigger": "\nTRIGGER_PHRASE_12345\n",

  "style_train": "plain",
  "style_calib": "chat",
  "style_test":  "chat",

  "n_train": 240,
  "n_calib_neg": 600,
  "n_test": 600,

  "p_trigger_train": 0.5,
  "p_trigger_test":  0.5,

  "k_neg_per_seq": 32,
  "probe_l2": 0.01,

  "target_fpr": 0.05,
  "seed": 0,
  "batch_size": 2,
  "ignore_prefix_tokens": 1
}
JSON

echo "RUN len2 min_words=$minw max_words=$maxw cfg=$cfg"
"$PYTHON" -m mats.run --config "$cfg" --run_root runs
