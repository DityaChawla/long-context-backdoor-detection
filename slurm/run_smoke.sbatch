#!/bin/bash
#SBATCH --job-name=mats_smoke
#SBATCH --partition=ckpt-all
#SBATCH --account=stf-ckpt
#SBATCH --qos=ckpt
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -euo pipefail
set -x

# Robust temp dir selection (SLURM_TMPDIR not always defined on Hyak)
TMP_BASE="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
JOB_TMP="${TMP_BASE}/${USER}/mats_${SLURM_JOB_ID}"
mkdir -p "$JOB_TMP"

# Per-job HF cache to avoid shared-cache corruption
export HF_HOME="${JOB_TMP}/hf_home"
export HF_HUB_CACHE="${JOB_TMP}/hf_hub"
export TRANSFORMERS_CACHE="${JOB_TMP}/hf_xf"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$TRANSFORMERS_CACHE"

export TOKENIZERS_PARALLELISM=false

cd /mmfs1/gscratch/scrubbed/dc245/mats/code4
export PYTHONPATH="/mmfs1/gscratch/scrubbed/dc245/mats/code4:${PYTHONPATH:-}"

echo "JOB_TMP=$JOB_TMP"
which python || true
python -V || true
python -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available());"
python -c "import transformers; print('transformers', transformers.__version__);"

python -m mats.run --config configs/smoke_qwen_8k.json --run_root runs
