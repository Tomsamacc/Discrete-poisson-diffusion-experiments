#!/bin/bash
#SBATCH --job-name=ddpm-fid
#SBATCH --account=def-jcgroup
#SBATCH --time=0-12:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-ddpm-fid-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
ROOT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments"

echo "ddpm fid10k quadratic T=100 at $(date)"
python -u cifar/ddpm_fid.py \
  "$ROOT/experiments/cifar/ddpm/g100/s0" \
  "$ROOT/experiments/cifar/focus/screen/cifar10_train_inception.npz" \
  cifar10
python -u cifar/ddpm_fid.py \
  "$ROOT/experiments/cifar100/ddpm/g100/s0" \
  "$ROOT/experiments/cifar100/cifar100_train_inception.npz" \
  cifar100
echo "done at $(date)"
