#!/bin/bash
#SBATCH --job-name=e7-joint2d
#SBATCH --account=def-jcgroup
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-e7-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
export OMP_NUM_THREADS=2
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
python -u test_exp/joint2d.py
