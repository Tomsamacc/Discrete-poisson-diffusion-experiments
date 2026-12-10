#!/bin/bash
#SBATCH --job-name=count-reserve-eval
#SBATCH --array=0-2
#SBATCH --account=def-jcgroup
#SBATCH --time=12:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-count-reserve-eval-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
source "$HOME/venv/itdpdm/bin/activate"
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONPATH="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments:/home/tomsama/scratch/count-flow-matching${PYTHONPATH:+:$PYTHONPATH}"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

TASKS=(G07 G08 G09)
echo "host=$(hostname) task=${TASKS[$SLURM_ARRAY_TASK_ID]} start=$(date)"
python -u -m count_round.eval_reserve --task "${TASKS[$SLURM_ARRAY_TASK_ID]}" --seeds 3,4
echo "done $(date)"
