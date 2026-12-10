#!/bin/bash
#SBATCH --job-name=scrna-pilot
#SBATCH --account=def-jcgroup
#SBATCH --time=12:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-scrna-pilot-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
python -u scrna/e0_report.py
python -u scrna/train_mean.py --input log1p
python -u scrna/sample_eval.py --input log1p
python -u scrna/train_mean.py --input z_over_lambda
python -u scrna/sample_eval.py --input z_over_lambda
echo "done at $(date)"
