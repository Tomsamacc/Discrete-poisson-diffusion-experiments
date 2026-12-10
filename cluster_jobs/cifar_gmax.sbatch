#!/bin/bash
#SBATCH --job-name=cifar-gmax
#SBATCH --array=0-3
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-gmax-%A_%a.out

set -euo pipefail

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

LBDS=(50 100 200 400)
LBD="${LBDS[$SLURM_ARRAY_TASK_ID]}"
OUT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/gmax/lbd${LBD}"

echo "host=$(hostname) date=$(date) lbd=${LBD}"
nvidia-smi || true

python -u - << 'PY'
import torch
from cifar.model import CifarPoissonNet
torch.manual_seed(0)
model = CifarPoissonNet(1, 0.01)
mx = float(model.backbone.out[-1].weight.detach().abs().max())
print("fresh out conv max", mx, flush=True)
if mx <= 0:
    raise SystemExit("output conv is still zero")
PY

python -u cifar/train.py \
  --group ab \
  --index 1 \
  --epochs 600 \
  --patience 10 \
  --val-every 5 \
  --batch-size 64 \
  --lr 2e-5 \
  --lbd "$LBD" \
  --out-root "$OUT"

python -u cifar/gmax_sanity.py "$LBD"
echo "done at $(date)"
