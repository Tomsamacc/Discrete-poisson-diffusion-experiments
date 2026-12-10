#!/bin/bash
# Continue the lbd=100 mean models to 600 epochs. Old checkpoints stay put.
#SBATCH --job-name=cifar-e600
#SBATCH --array=0-2
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-e600-%A_%a.out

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
SRC="$ROOT/experiments/cifar/gmax/lbd100/s${SEED}/a0_bounded"
DST="$ROOT/experiments/cifar/protocol600/lbd100/s${SEED}/a0_bounded"
mkdir -p "$DST"
if [[ ! -f "$DST/latest.pt" ]]; then
  cp -a "$SRC/latest.pt" "$DST/latest.pt"
  cp -a "$SRC/history.json" "$DST/history.json"
fi
echo "host=$(hostname) seed=${SEED} start=$(date)"
python -u cifar/train.py --group ab --index 1 \
  --epochs 600 --patience 10000 --val-every 5 \
  --batch-size 64 --lr 2e-5 --lbd 100 --seed "$SEED" \
  --out-root "$ROOT/experiments/cifar/protocol600/lbd100"
CKPT="$DST/best_ema.pt"
python -u cifar/lowsnr_401.py --checkpoint "$CKPT" \
  --output "$ROOT/runs/audited_v1/cifar_lowsnr_401/protocol600_s${SEED}.json"
for N in 10000 50000; do
  if [[ "$N" == "50000" ]]; then OUT=runs/audited_v1/b3_cifar_fid50k; else OUT=runs/audited_v1/b2_cifar_fid10k; fi
  for T in 20 100; do
    python -u -m bench.cifar_fid10k --checkpoint "$CKPT" --steps "$T" --n "$N" \
      --kernels poisson --gamma-max 100 --power 2 --sample-seed 10000 \
      --decoder terminal_mean --output "$ROOT/$OUT"
  done
done
echo "done seed=${SEED} $(date)"
