#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-later-train-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
source "$HOME/venv/itdpdm/bin/activate"
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

echo "datasets=${DATASETS} seeds=${SEEDS:-0:1:2} host=$(hostname) start=$(date)"
# Slurm --export splits on commas, so lists use colons.
IFS=':' read -r -a DATASET_ARR <<< "${DATASETS}"
IFS=':' read -r -a SEED_ARR <<< "${SEEDS:-0:1:2}"
SEEDS_ARG=$(IFS=,; echo "${SEED_ARR[*]}")
for name in "${DATASET_ARR[@]}"; do
  echo "run dataset=${name} seeds=${SEEDS_ARG}"
  python -u -m bench.train_count_matrix \
    --dataset "$name" \
    --seeds "$SEEDS_ARG" \
    --steps "${STEPS:-20000}" \
    --batch "${BATCH:-64}" \
    --samples "${SAMPLES:-512}"
done
echo "done $(date)"
