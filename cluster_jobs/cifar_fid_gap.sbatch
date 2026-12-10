#!/bin/bash
#SBATCH --job-name=cifar-fid-gap
#SBATCH --array=0-71
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-fid-gap-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

mapfile -t LINES < cifar/fid_gap_tasks.txt
LINE="${LINES[$SLURM_ARRAY_TASK_ID]}"
IFS='|' read -r CKPT STEPS N DECODER KERNELS OUTPUT <<< "$LINE"
echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} ckpt=${CKPT} T=${STEPS} n=${N} decoder=${DECODER} start=$(date)"
python -u -m bench.cifar_fid10k \
  --checkpoint "$CKPT" \
  --steps "$STEPS" \
  --n "$N" \
  --batch 16 \
  --gamma-max 100 \
  --power 2 \
  --sample-seed 10000 \
  --kernels "$KERNELS" \
  --decoder "$DECODER" \
  --output "$OUTPUT"
echo "done task=${SLURM_ARRAY_TASK_ID} $(date)"
