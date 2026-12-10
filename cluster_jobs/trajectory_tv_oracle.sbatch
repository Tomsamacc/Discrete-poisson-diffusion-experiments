#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=08:00:00
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=traj-tv
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-traj-tv-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
source "$HOME/venv/itdpdm/bin/activate"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
echo "host=$(hostname) start=$(date)"
python -u extra_experiments/test_exp/trajectory_tv_oracle.py
echo "done $(date)"
