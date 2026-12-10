#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=cifar-mean-ablate
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-cifar-mean-ablate-%j.out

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

echo "head ablation start $(date)"
for index in 0 1 2; do
  python -u cifar/train.py --group head_ablation --index "$index" \
    --epochs 16 --patience 1000 --val-every 5 \
    --batch-size 64 --lr 2e-5 --lbd 100 --seed 0 \
    --out-root "$ROOT/experiments/cifar/head_ablation"
done

echo "independent mean seeds start $(date)"
for seed in 1 2; do
  python -u cifar/train.py --group ab --index 1 \
    --epochs 600 --patience 10 --val-every 5 \
    --batch-size 64 --lr 2e-5 --lbd 100 --seed "$seed" \
    --out-root "$ROOT/experiments/cifar/gmax/lbd100"
done
echo "done $(date)"
