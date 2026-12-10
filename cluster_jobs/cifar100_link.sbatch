#!/bin/bash
#SBATCH --job-name=c100-link
#SBATCH --array=0-26
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-c100-link-%A_%a.out

set -euo pipefail

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

export C100_GAMMA="${GAMMA}"
echo "host=$(hostname) date=$(date) gamma=${GAMMA} index=${SLURM_ARRAY_TASK_ID}"
nvidia-smi || true

python -u cifar/train.py \
  --group c100link \
  --index "$SLURM_ARRAY_TASK_ID" \
  --epochs 200 \
  --patience 10 \
  --val-every 5 \
  --batch-size 64 \
  --lr 2e-5 \
  --lbd "${GAMMA}" \
  --seed 0 \
  --data /home/tomsama/scratch/itdpdm/datasets/cifar100/split_80_20.npz \
  --out-root "/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar100/g${GAMMA}/link"

python -u cifar/c100_eval.py link "${GAMMA}" "$SLURM_ARRAY_TASK_ID"
echo "done at $(date)"
