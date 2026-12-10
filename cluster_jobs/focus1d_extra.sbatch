#!/bin/bash
#SBATCH --job-name=focus1d-extra
#SBATCH --array=0-1
#SBATCH --account=def-jcgroup
#SBATCH --time=12:00:00
#SBATCH --partition=gpubase_bygpu_b2
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-focus1d-extra-%A_%a.out

set -euo pipefail

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg
export PYTORCH_ALLOC_CONF=expandable_segments:True

source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

echo "host=$(hostname) date=$(date) task=${SLURM_ARRAY_TASK_ID}"
nvidia-smi || true

if [[ "${SLURM_ARRAY_TASK_ID}" == "0" ]]; then
  python -u test_exp/focus1d_seedm2.py --workers 4
else
  python -u test_exp/sample_linear_1d.py --workers 8
fi

echo "done at $(date)"
