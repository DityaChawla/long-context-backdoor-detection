#!/bin/bash
#SBATCH --job-name=mats_probe
#SBATCH --partition=ckpt-all
#SBATCH --account=stf-ckpt
#SBATCH --qos=ckpt
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -euo pipefail
set -x

TMP_BASE="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
JOB_TMP="${TMP_BASE}/${USER}/mats_${SLURM_JOB_ID}"
mkdir -p "$JOB_TMP"

export HF_HOME="${JOB_TMP}/hf_home"
export HF_HUB_CACHE="${JOB_TMP}/hf_hub"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE"

export TOKENIZERS_PARALLELISM=false

cd /mmfs1/gscratch/scrubbed/dc245/mats/code4
export PYTHONPATH="/mmfs1/gscratch/scrubbed/dc245/mats/code4:${PYTHONPATH:-}"

# Use the conda env python explicitly (batch jobs often don't inherit your PATH)
PYTHON="/gscratch/scrubbed/dc245/mats/envs/mats/bin/python"
export PATH="$(dirname "$PYTHON"):$PATH"

echo "JOB_TMP=$JOB_TMP"
echo "PYTHON=$PYTHON"
"$PYTHON" -V
"$PYTHON" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available());"
"$PYTHON" -c "import transformers; print('transformers', transformers.__version__);"

"$PYTHON" -m mats.run --config configs/probe_spanlabel_maxlogit_smoke.json --run_root runs
