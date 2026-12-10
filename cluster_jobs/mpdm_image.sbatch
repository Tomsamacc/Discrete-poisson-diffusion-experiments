#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-5
#SBATCH --job-name=mpdm-image
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-mpdm-image-%A_%a.out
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
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/extra_experiments:/home/tomsama/scratch/Discrete-poisson-diffusion-experiments${PYTHONPATH:+:$PYTHONPATH}"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
ADAPTERS=(A A A B B B)
SEEDS=(0 1 2 0 1 2)
echo "host=$(hostname) adapter=${ADAPTERS[$SLURM_ARRAY_TASK_ID]} seed=${SEEDS[$SLURM_ARRAY_TASK_ID]} start=$(date)"
python -u -m mpdm_kernel.worker --job image --adapter "${ADAPTERS[$SLURM_ARRAY_TASK_ID]}" --seed "${SEEDS[$SLURM_ARRAY_TASK_ID]}"
echo "done $(date)"
