#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-%x-%A_%a.out

set -euo pipefail

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"

source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "host=$(hostname) date=$(date) group=${GROUP} task=${SLURM_ARRAY_TASK_ID}"
nvidia-smi || true

python -u cifar/train.py \
  --group "$GROUP" \
  --index "$SLURM_ARRAY_TASK_ID" \
  --epochs 600 \
  --patience 10 \
  --val-every 5 \
  --batch-size 64 \
  --lr 2e-5 \
  --lbd 100

echo "done at $(date)"
