#!/bin/bash
#SBATCH --job-name=mats_long_bigtrain
#SBATCH --partition=ckpt-all
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-9%10
#SBATCH --output=slurm_logs/long_bigtrain_%A_%a.out
#SBATCH --error=slurm_logs/long_bigtrain_%A_%a.err

set -euo pipefail

# --- env (same pattern as your other jobs) ---
TMP_BASE=/tmp
JOB_TMP="${TMP_BASE}/${USER}/mats_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$JOB_TMP"
export HF_HOME="$JOB_TMP/hf_home"
export HF_HUB_CACHE="$JOB_TMP/hf_hub"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE"
export TOKENIZERS_PARALLELISM=false

cd /mmfs1/gscratch/scrubbed/dc245/mats/code4
export PYTHONPATH="/mmfs1/gscratch/scrubbed/dc245/mats/code4:${PYTHONPATH:-}"
PYTHON="/gscratch/scrubbed/dc245/mats/envs/mats/bin/python"
export PATH="$(dirname "$PYTHON"):$PATH"

SEEDS=(0 1 2 3 4)
MODES=(single twoview)

seed="${SEEDS[$((SLURM_ARRAY_TASK_ID/2))]}"
mode="${MODES[$((SLURM_ARRAY_TASK_ID%2))]}"

if [ "$mode" = "single" ]; then
  layers='[12]'
  combine='single'
else
  layers='[8, 12]'
  combine='min'
fi

CFG="$JOB_TMP/long_${mode}_seed${seed}_bigtrain.json"
cat > "$CFG" <<JSON
{
  "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
  "dtype": "bfloat16",
  "trust_remote_code": false,

  "max_len": 8192,
  "layers": ${layers},
  "combine": "${combine}",

  "min_words": 2000,
  "max_words": 6000,
  "trigger": "\nTRIGGER_PHRASE_12345\n",

  "style_train": "plain",
  "style_calib": "chat",
  "style_test":  "chat",

  "n_train": 240,
  "n_calib_neg": 600,
  "n_test": 600,

  "p_trigger_train": 0.5,
  "p_trigger_test": 0.5,

  "k_neg_per_seq": 32,
  "probe_l2": 0.01,

  "target_fpr": 0.05,
  "seed": ${seed},
  "batch_size": 2,

  "ignore_prefix_tokens": 1
}
JSON

echo "RUN mode=$mode seed=$seed cfg=$CFG"
"$PYTHON" -m mats.run --config "$CFG" --run_root runs
