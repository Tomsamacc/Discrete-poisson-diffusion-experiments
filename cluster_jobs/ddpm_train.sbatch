#!/bin/bash
#SBATCH --job-name=ddpm-train
#SBATCH --array=0-1
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-ddpm-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

DATASETS=(
  /home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz
  /home/tomsama/scratch/itdpdm/datasets/cifar100/split_80_20.npz
)
OUTS=(
  /home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar/ddpm/g100/s0
  /home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar100/ddpm/g100/s0
)
i="$SLURM_ARRAY_TASK_ID"
echo "host=$(hostname) date=$(date) index=${i}"
python -u cifar/ddpm_train.py \
  --data "${DATASETS[$i]}" \
  --out "${OUTS[$i]}" \
  --lbd 100 --power 2 --steps 100 \
  --epochs 600 --patience 10 --val-every 5 \
  --batch-size 64 --lr 2e-5 --seed 0
python -u cifar/psnr_path.py "${OUTS[$i]}/best_ema.pt" "${DATASETS[$i]}" 100
echo "done at $(date)"
