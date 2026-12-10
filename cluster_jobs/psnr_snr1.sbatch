#!/bin/bash
#SBATCH --job-name=psnr-snr1
#SBATCH --array=0-1
#SBATCH --account=def-jcgroup
#SBATCH --time=04:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-psnr-snr1-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

CKPTS=(
  /home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/gmax/lbd100/s0/a0_bounded/best_ema.pt
  /home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar100/g100/s0/a0_bounded/best_ema.pt
)
DATASETS=(
  /home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz
  /home/tomsama/scratch/itdpdm/datasets/cifar100/split_80_20.npz
)
i="$SLURM_ARRAY_TASK_ID"
echo "host=$(hostname) date=$(date) index=${i}"
python -u cifar/psnr_path.py "${CKPTS[$i]}" "${DATASETS[$i]}" 100
echo "done at $(date)"
