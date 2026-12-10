#!/bin/bash
#SBATCH --job-name=img64
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-img64-%x-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

DATA="${DATA:?}"
MODE="${MODE:?}"
GAMMA="${GAMMA:-100}"
export IMG_DATA="$DATA"
export IMG_GAMMA="$GAMMA"
export IMG_SIZE=64
ROOT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/${DATA}"
SPLIT="/home/tomsama/scratch/itdpdm/datasets/${DATA}/split_80_20.npz"
if [ "$DATA" = "tiny" ]; then
  SPLIT="/home/tomsama/scratch/itdpdm/datasets/tinyimagenet/split_80_20.npz"
fi
if [ "$DATA" = "celeba" ]; then
  SPLIT="/home/tomsama/scratch/itdpdm/datasets/celeba64/split_80_20.npz"
fi
IDX="${SLURM_ARRAY_TASK_ID:-0}"
echo "host=$(hostname) date=$(date) data=${DATA} mode=${MODE} gamma=${GAMMA} index=${IDX}"

case "$MODE" in
  a0)
    OUT="${ROOT}/g${GAMMA}"
    python -u cifar/train.py --group ab --index 1 \
      --epochs 600 --patience 10 --val-every 5 \
      --batch-size 16 --lr 2e-5 --lbd "${GAMMA}" --seed 0 \
      --data "$SPLIT" --out-root "$OUT"
    python -u cifar/img_eval.py "$DATA" a0 "$GAMMA" 0
    ;;
  match)
    TAG="${MATCH_TAG:?}"
    POW="${MATCH_POWER:?}"
    KIND="${MATCH_KIND:-power}"
    OUT="${ROOT}/g${GAMMA}_${TAG}"
    python -u cifar/train.py --group ab --index 1 \
      --epochs 600 --patience 10 --val-every 5 \
      --batch-size 16 --lr 2e-5 --lbd "${GAMMA}" --seed 0 \
      --train-gamma "$KIND" --train-power "$POW" --train-steps 100 \
      --data "$SPLIT" --out-root "$OUT"
    export MATCH_TAG MATCH_POWER
    python -u cifar/img_eval.py "$DATA" "${MATCH_EVAL:-match}" "$GAMMA" 0
    ;;
  head|open|link|l1|sg|matchh)
    declare -A LEAF=([head]=heads [open]=openm1 [link]=link [l1]=m1l1 [sg]=vssg [matchh]=matchh)
    declare -A GRP=([head]=imghead [open]=imgopen [link]=imglink [l1]=imgl1 [sg]=imgsg [matchh]=imgmatchh)
    if [ "$MODE" = "matchh" ]; then
      OUT="${ROOT}/g100_trainp3/matchh"
      EXTRA=(--train-gamma power --train-power 3 --train-steps 100 --lbd 100)
    else
      OUT="${ROOT}/g${GAMMA}/${LEAF[$MODE]}"
      EXTRA=(--lbd "${GAMMA}")
    fi
    python -u cifar/train.py --group "${GRP[$MODE]}" --index "$IDX" \
      --epochs 200 --patience 10 --val-every 5 \
      --batch-size 16 --lr 2e-5 --seed 0 \
      --data "$SPLIT" --out-root "$OUT" "${EXTRA[@]}"
    python -u cifar/img_eval.py "$DATA" "$MODE" "$GAMMA" "$IDX"
    ;;
  *)
    echo "unknown mode ${MODE}" >&2
    exit 1
    ;;
esac
echo "done at $(date)"
