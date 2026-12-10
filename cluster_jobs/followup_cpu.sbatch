#!/bin/bash
#SBATCH --job-name=followup-diag
#SBATCH --account=def-jcgroup
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-followup-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
export OMP_NUM_THREADS=4
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
python -u test_exp/e6_protocol.py
python -u test_exp/followup_diag.py
echo "followup done at $(date)"
