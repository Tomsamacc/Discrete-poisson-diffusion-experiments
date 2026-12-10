#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=2-00:00:00
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=mpdm-cpu
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-mpdm-cpu-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
source "$HOME/venv/itdpdm/bin/activate"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/extra_experiments:/home/tomsama/scratch/Discrete-poisson-diffusion-experiments${PYTHONPATH:+:$PYTHONPATH}"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
echo "host=$(hostname) start=$(date)"
python -u -m mpdm_kernel.worker --job cpu
echo "done $(date)"
