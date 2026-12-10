#!/bin/bash
#SBATCH --job-name=e2-gap-sweep
#SBATCH --account=def-jcgroup
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-e2-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
export OMP_NUM_THREADS=4
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
python -u test_exp/constant_gap_sweep.py
