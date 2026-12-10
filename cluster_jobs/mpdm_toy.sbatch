#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-1
#SBATCH --job-name=mpdm-toy
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-mpdm-toy-%A_%a.out
#SBATCH --signal=B:USR1@600

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
source "$HOME/venv/itdpdm/bin/activate"
export PATH="${CUDA_HOME}/bin:${PATH}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/extra_experiments:/home/tomsama/scratch/Discrete-poisson-diffusion-experiments${PYTHONPATH:+:$PYTHONPATH}"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
ADAPTERS=(A B)
echo "host=$(hostname) adapter=${ADAPTERS[$SLURM_ARRAY_TASK_ID]} start=$(date)"
python -u -m mpdm_kernel.worker --job toy --adapter "${ADAPTERS[$SLURM_ARRAY_TASK_ID]}"
echo "done $(date)"
