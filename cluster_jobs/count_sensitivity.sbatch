#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-3
#SBATCH --job-name=count-sensitivity
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-count-sensitivity-%A_%a.out
#SBATCH --signal=B:USR1@600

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

PAIRS=(cap12:G08 cap12:G09 gene_mean:G08 gene_mean:G09)
IFS=: read -r VARIANT TASK <<< "${PAIRS[$SLURM_ARRAY_TASK_ID]}"
echo "host=$(hostname) variant=$VARIANT task=$TASK start=$(date)"
python -u -m count_round.reserves --job sensitivity --variant "$VARIANT" --task "$TASK"
echo "done $(date)"
