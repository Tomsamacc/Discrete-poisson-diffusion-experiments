#!/bin/bash
#SBATCH --job-name=c100-matchhi
#SBATCH --array=0-3
#SBATCH --account=def-jcgroup
#SBATCH --time=2-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-c100-matchhi-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

GAMMAS=(200 200 400 400)
POWERS=(2 3 2 3)
TAGS=(trainp2 trainp3 trainp2 trainp3)
i="$SLURM_ARRAY_TASK_ID"
G="${GAMMAS[$i]}"
P="${POWERS[$i]}"
TAG="${TAGS[$i]}"
OUT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/cifar100/g${G}_${TAG}"
echo "host=$(hostname) date=$(date) gamma=${G} power=${P}"
python -u cifar/train.py \
  --group ab --index 1 \
  --epochs 600 --patience 10 --val-every 5 \
  --batch-size 64 --lr 2e-5 --lbd "${G}" --seed 0 \
  --train-gamma power --train-power "${P}" --train-steps 100 \
  --data /home/tomsama/scratch/itdpdm/datasets/cifar100/split_80_20.npz \
  --out-root "${OUT}"
python -u - << PY
from cifar.c100_eval import eval_run
g = ${G}
p = ${P}
if g == 200 and p == 2:
    sched = [(2, 100), (2, 200)]
elif g == 200 and p == 3:
    sched = [(3, 100), (3, 300)]
elif g == 400 and p == 2:
    sched = [(2, 100), (2, 400)]
else:
    sched = [(3, 100), (3, 600)]
eval_run("${OUT}/s0/a0_bounded", g, sched)
PY
echo "done at $(date)"
