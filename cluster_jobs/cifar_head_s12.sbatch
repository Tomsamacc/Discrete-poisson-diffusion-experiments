#!/bin/bash
# Same 16-epoch head ablation as seed 0, for mean seeds 1 and 2.
#SBATCH --job-name=cifar-head-s12
#SBATCH --array=1-2
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-head-s12-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

SEED="$SLURM_ARRAY_TASK_ID"
ROOT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments"
INIT="$ROOT/experiments/cifar/gmax/lbd100/s${SEED}/a0_bounded/best_ema.pt"
echo "host=$(hostname) seed=${SEED} start=$(date)"
for index in 0 1 2; do
  python -u cifar/train.py --group head_ablation --index "$index" \
    --epochs 16 --patience 1000 --val-every 5 \
    --batch-size 64 --lr 2e-5 --lbd 100 --seed "$SEED" \
    --init "$INIT" \
    --out-root "$ROOT/experiments/cifar/head_ablation"
done
BASE="$ROOT/experiments/cifar/head_ablation/s${SEED}"
for name in r1_mean_continue r2_frozen_m23 r3_joint; do
  CKPT="$BASE/$name/best_ema.pt"
  python -u cifar/lowsnr_401.py --checkpoint "$CKPT" \
    --output "$ROOT/runs/audited_v1/cifar_lowsnr_401/head_s${SEED}_${name}.json"
  if [[ "$name" == "r1_mean_continue" ]]; then K=poisson; else K=poisson,nb,twopois; fi
  python -u -m bench.cifar_fid10k --checkpoint "$CKPT" --steps 100 --n 10000 \
    --kernels "$K" --gamma-max 100 --power 2 --sample-seed 10000 \
    --decoder terminal_mean --output "$ROOT/runs/audited_v1/b2_cifar_fid10k"
  python -u -m bench.cifar_fid10k --checkpoint "$CKPT" --steps 100 --n 10000 \
    --kernels "$K" --gamma-max 100 --power 2 --sample-seed 10000 \
    --decoder raw --output "$ROOT/runs/audited_v1/b4_cifar_draw_fid10k"
done
echo "done seed=${SEED} $(date)"
