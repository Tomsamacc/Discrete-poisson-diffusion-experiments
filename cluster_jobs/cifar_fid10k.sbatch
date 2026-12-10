#!/bin/bash
#SBATCH --job-name=cifar-fid10k
#SBATCH --array=0-1
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-fid10k-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
RUNS=(
  /home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/link/s0/m23_moment_both
  /home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/link/s0/m23_beta05_both
)
echo "host=$(hostname) date=$(date) run=${RUNS[$SLURM_ARRAY_TASK_ID]}"
python -u cifar/c10_fid10k.py "${RUNS[$SLURM_ARRAY_TASK_ID]}" 100 2 100
echo "done at $(date)"
