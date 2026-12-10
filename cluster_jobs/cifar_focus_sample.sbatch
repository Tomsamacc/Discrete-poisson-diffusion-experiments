#!/bin/bash
#SBATCH --job-name=cifar-fid
#SBATCH --array=0-7
#SBATCH --account=def-jcgroup
#SBATCH --time=24:00:00
#SBATCH --partition=gpubase_bygpu_b3
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-fid-%A_%a.out

set -euo pipefail

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

echo "host=$(hostname) date=$(date)"
nvidia-smi || true
python -u cifar/screen_fid.py "$SLURM_ARRAY_TASK_ID" 8
echo "done at $(date)"
