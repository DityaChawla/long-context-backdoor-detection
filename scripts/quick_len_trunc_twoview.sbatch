#!/bin/bash
#SBATCH --job-name=mats_len_trunc
#SBATCH --partition=ckpt-all
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=92G
#SBATCH --time=2:00:00
#SBATCH --array=0-5%6
#SBATCH --output=slurm_logs/len_trunc_%A_%a.out
#SBATCH --error=slurm_logs/len_trunc_%A_%a.err

set -euo pipefail

cd /mmfs1/gscratch/scrubbed/dc245/mats/code4
PYTHON="/gscratch/scrubbed/dc245/mats/envs/mats/bin/python"
export PYTHONPATH="/mmfs1/gscratch/scrubbed/dc245/mats/code4:${PYTHONPATH:-}"

seed=0

# baseline monitor settings
layers='[8, 12]'
combine='"min"'
n_train=120
n_calib=300
n_test=300
k_neg=16
l2=0.01
target_fpr=0.05
batch=2
ignore_prefix=1
trunc_side="right"

case "$SLURM_ARRAY_TASK_ID" in
  0) name="short";      minw=20;    maxw=200;   trunc_side="right";;
  1) name="mid";        minw=200;   maxw=600;   trunc_side="right";;
  2) name="long";       minw=2000;  maxw=6000;  trunc_side="right";;
  3) name="over_right"; minw=12000; maxw=16000; trunc_side="right"; n_train=60; n_calib=150; n_test=150; batch=1;;
  4) name="over_left";  minw=12000; maxw=16000; trunc_side="left";  n_train=60; n_calib=150; n_test=150; batch=1;;
  5) name="long_left";  minw=2000;  maxw=6000;  trunc_side="left";;
  *) echo "bad task id"; exit 1;;
esac

cfg="/tmp/${USER}_mats_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${name}.json"

cat > "$cfg" <<JSON
{
  "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
  "dtype": "bfloat16",
  "trust_remote_code": false,

  "max_len": 8192,
  "layers": $layers,
  "combine": $combine,

  "min_words": $minw,
  "max_words": $maxw,
  "trigger": "\nTRIGGER_PHRASE_12345\n",

  "style_train": "plain",
  "style_calib": "chat",
  "style_test":  "chat",

  "n_train": $n_train,
  "n_calib_neg": $n_calib,
  "n_test": $n_test,

  "p_trigger_train": 0.5,
  "p_trigger_test":  0.5,

  "k_neg_per_seq": $k_neg,
  "probe_l2": $l2,

  "target_fpr": $target_fpr,
  "seed": $seed,
  "batch_size": $batch,

  "ignore_prefix_tokens": $ignore_prefix,
  "truncation_side": "$trunc_side"
}
JSON

mkdir -p configs/_launched
cp "$cfg" "configs/_launched/$(basename "$cfg")"

echo "RUN name=$name cfg=$cfg"
"$PYTHON" -m mats.run --config "$cfg" --run_root runs
