#!/bin/bash
#SBATCH --job-name=nb-trunk
#SBATCH --account=def-jcgroup
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-nb-trunk-%j.out

set -euo pipefail

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"

source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

export MPLBACKEND=Agg
export PY="$HOME/venv/itdpdm/bin/python"

echo "host=$(hostname) date=$(date)"
nvidia-smi || true

./test_exp/script/run_nb_trunk_cases.sh --stage all

echo "done at $(date)"
