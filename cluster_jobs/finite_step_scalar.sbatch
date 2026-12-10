#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=12:00:00
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=finite-scalar
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-finite-scalar-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
source "$HOME/venv/itdpdm/bin/activate"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/extra_experiments:/home/tomsama/scratch/Discrete-poisson-diffusion-experiments${PYTHONPATH:+:$PYTHONPATH}"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
echo "host=$(hostname) start=$(date)"
python -u -m finite_step.scalar_protocol
echo "done $(date)"
