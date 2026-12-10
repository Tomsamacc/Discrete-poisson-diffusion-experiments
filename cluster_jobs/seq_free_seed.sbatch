#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-seq-free-s%j.out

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
C10="/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz"
SEED="${SEED:?set SEED}"

for i in $(seq 0 8); do
  echo "cifar10 free index=$i seed=$SEED at $(date)"
  python -u cifar/train.py --group free --index "$i" \
    --epochs 200 --patience 10 --val-every 5 \
    --batch-size 64 --lr 2e-5 --lbd 100 --seed "$SEED" \
    --data "$C10" --out-root "$ROOT/experiments/cifar/free"
done
echo "free seed=$SEED finished at $(date)"
