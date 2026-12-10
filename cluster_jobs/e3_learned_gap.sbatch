#!/bin/bash
#SBATCH --job-name=e3-learned-gap
#SBATCH --account=def-jcgroup
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-e3-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export OMP_NUM_THREADS=4
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
python -u test_exp/learned_constant_gap.py
