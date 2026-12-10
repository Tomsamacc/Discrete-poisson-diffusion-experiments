#!/bin/bash
#SBATCH --job-name=cifar-lowsnr
#SBATCH --array=0-9
#SBATCH --account=def-jcgroup
#SBATCH --time=08:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-lowsnr-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

mapfile -t LINES < cifar/lowsnr_401_tasks.txt
LINE="${LINES[$SLURM_ARRAY_TASK_ID]}"
IFS='|' read -r CKPT TAG <<< "$LINE"
OUT="runs/audited_v1/cifar_lowsnr_401/${TAG}.json"
echo "host=$(hostname) tag=${TAG} start=$(date)"
python -u cifar/lowsnr_401.py --checkpoint "$CKPT" --output "$OUT"
echo "done ${TAG} $(date)"
