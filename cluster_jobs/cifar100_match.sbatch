#!/bin/bash
#SBATCH --job-name=c100-match
#SBATCH --array=0-2
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-c100-match-%A_%a.out

set -euo pipefail

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

MODES=(power power discrete)
POWERS=(2 3 3)
TAGS=(trainp2 trainp3 disc3)
i="$SLURM_ARRAY_TASK_ID"
mode="${MODES[$i]}"
pow="${POWERS[$i]}"
tag="${TAGS[$i]}"
out="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar100/g100_${tag}"

echo "host=$(hostname) date=$(date) mode=${mode} power=${pow}"
nvidia-smi || true

python -u cifar/train.py \
  --group ab \
  --index 1 \
  --epochs 600 \
  --patience 10 \
  --val-every 5 \
  --batch-size 64 \
  --lr 2e-5 \
  --lbd 100 \
  --seed 0 \
  --train-gamma "$mode" \
  --train-power "$pow" \
  --train-steps 100 \
  --data /home/tomsama/scratch/itdpdm/datasets/cifar100/split_80_20.npz \
  --out-root "$out"

python -u - << PY
from cifar.c100_eval import eval_run
eval_run("${out}/s0/a0_bounded", 100, [(${pow}, 100)])
PY
echo "done at $(date)"
