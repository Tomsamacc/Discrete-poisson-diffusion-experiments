#!/bin/bash
#SBATCH --job-name=cifar-invariance
#SBATCH --account=def-jcgroup
#SBATCH --time=04:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-invariance-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

ROOT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments"
MEAN="$ROOT/experiments/cifar/gmax/lbd100/s0/a0_bounded/best_ema.pt"
OUT="$ROOT/runs/audited_v1/cifar_mean_invariance"
echo "host=$(hostname) start=$(date)"
python -u cifar/mean_invariance.py --mean "$MEAN" \
  --three-head "$ROOT/experiments/cifar/head_ablation/s0/r2_frozen_m23/best_ema.pt" \
  --steps 20 --n 32 --seed 10000 --output "$OUT/frozen_m23_T20.json"
python -u cifar/mean_invariance.py --mean "$MEAN" \
  --three-head "$ROOT/experiments/cifar/head_ablation/s0/r3_joint/best_ema.pt" \
  --steps 20 --n 32 --seed 10000 --output "$OUT/joint_T20.json"
python -u cifar/mean_invariance.py --mean "$MEAN" \
  --three-head "$ROOT/experiments/cifar/tier1/s0/m23_moment/best_ema.pt" \
  --steps 20 --n 32 --seed 10000 --output "$OUT/tier1_m23_moment_T20.json"
echo "done $(date)"
