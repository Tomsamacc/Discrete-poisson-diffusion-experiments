#!/bin/bash
#SBATCH --job-name=seq-free
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-seq-free-%j.out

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
C100="/home/tomsama/scratch/itdpdm/datasets/cifar100/split_80_20.npz"

again() {
  echo "walltime, resubmit free chain at $(date)"
  sbatch "$ROOT/cluster_jobs/seq_free.sbatch"
}
trap again TERM

for i in $(seq 0 8); do
  echo "cifar10 free $i at $(date)"
  python -u cifar/train.py --group free --index "$i" \
    --epochs 200 --patience 10 --val-every 5 \
    --batch-size 64 --lr 2e-5 --lbd 100 --seed 0 \
    --data "$C10" --out-root "$ROOT/experiments/cifar/free"
  NAME=$(python -c "from cifar.variants import cifar_free_rows; print(cifar_free_rows()[$i]['name'])")
  python -u cifar/c10_fid10k.py "$ROOT/experiments/cifar/free/s0/$NAME" 100 2 100
done
export C100_GAMMA=100
for i in $(seq 0 8); do
  echo "cifar100 free $i at $(date)"
  python -u cifar/train.py --group c100free --index "$i" \
    --epochs 200 --patience 10 --val-every 5 \
    --batch-size 64 --lr 2e-5 --lbd 100 --seed 0 \
    --data "$C100" --out-root "$ROOT/experiments/cifar100/g100/free"
  python -u cifar/c100_eval.py free 100 "$i"
done
trap - TERM
echo "all free steps finished at $(date)"
