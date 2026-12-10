#!/bin/bash
#SBATCH --job-name=cifar-openm1
#SBATCH --array=0-4
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-openm1-%A_%a.out

set -euo pipefail

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

echo "host=$(hostname) date=$(date) index=${SLURM_ARRAY_TASK_ID}"
nvidia-smi || true

python -u cifar/train.py \
  --group openm1 \
  --index "$SLURM_ARRAY_TASK_ID" \
  --epochs 200 \
  --patience 10 \
  --val-every 5 \
  --batch-size 64 \
  --lr 2e-5 \
  --lbd 100 \
  --seed 0 \
  --out-root /home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/openm1

python -u cifar/tier1_check.py "$SLURM_ARRAY_TASK_ID" openm1
echo "done at $(date)"
