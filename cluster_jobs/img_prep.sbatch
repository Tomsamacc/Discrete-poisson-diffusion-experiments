#!/bin/bash
#SBATCH --job-name=img-prep
#SBATCH --account=def-jcgroup
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-img-prep-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
DATA="${DATA:?}"
echo "host=$(hostname) date=$(date) data=${DATA}"

if [ "$DATA" = "tiny" ]; then
  DEST=/home/tomsama/scratch/itdpdm/datasets/tinyimagenet
  mkdir -p "$DEST"
  if [ ! -f "$DEST/tiny-imagenet-200.zip" ]; then
    wget -c -O "$DEST/tiny-imagenet-200.zip" http://cs231n.stanford.edu/tiny-imagenet-200.zip
  fi
  python -u cifar/prepare_img64.py tiny
fi

if [ "$DATA" = "celeba" ]; then
  DEST=/home/tomsama/scratch/itdpdm/datasets/celeba64
  mkdir -p "$DEST"
  python -m pip install --user gdown
  if [ ! -s "$DEST/img_align_celeba.zip" ]; then
    python -m gdown "https://drive.google.com/uc?id=0B7EVK8r0v71pZjFTYXZWM3FlRnM" -O "$DEST/img_align_celeba.zip"
  fi
  if [ ! -s "$DEST/list_eval_partition.txt" ]; then
    python -m gdown "https://drive.google.com/uc?id=0B7EVK8r0v71pY0NSMzRuSXJEVkk" -O "$DEST/list_eval_partition.txt"
  fi
  python -u cifar/prepare_img64.py celeba
fi
echo "done at $(date)"
