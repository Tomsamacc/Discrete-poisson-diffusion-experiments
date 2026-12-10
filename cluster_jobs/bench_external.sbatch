#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-external-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
source "$HOME/venv/itdpdm/bin/activate"
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTHONPATH="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/extra_experiments:/home/tomsama/scratch/Discrete-poisson-diffusion-experiments:/home/tomsama/scratch/count-flow-matching${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

SEEDS_ARG=${SEEDS//:/,}
echo "dataset=${DATASET} seeds=${SEEDS_ARG} host=$(hostname) start=$(date)"
python -u -m bench.train_external_counts \
  --dataset "$DATASET" \
  --seeds "$SEEDS_ARG" \
  --steps "${STEPS:-10000}"
echo "done $(date)"
