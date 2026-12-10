#!/bin/bash
#SBATCH --job-name=seq-img
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-seq-%x-%j.out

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
SHARD="${SHARD:?}"
SCRIPT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/img64.sbatch"

again() {
  echo "walltime, resubmit ${DATA} ${SHARD} at $(date)"
  sbatch --export=ALL,DATA="$DATA",SHARD="$SHARD" --job-name="seq-${DATA}-${SHARD}" \
    /home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/seq_img.sbatch
}
trap again TERM

one() {
  echo "begin $* at $(date)"
  env "$@" bash "$SCRIPT"
  echo "end $* at $(date)"
}

eq_img() {
  local split tag mode power
  if [ "$DATA" = "tiny" ]; then
    split="/home/tomsama/scratch/itdpdm/datasets/tinyimagenet/split_80_20.npz"
  else
    split="/home/tomsama/scratch/itdpdm/datasets/celeba64/split_80_20.npz"
  fi
  local root="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/${DATA}/g100"
  while IFS=' ' read -r tag mode power; do
    for i in $(seq 0 8); do
      echo "eq ${DATA} ${tag} ${i} at $(date)"
      IMG_DATA="$DATA" IMG_GAMMA=100 IMG_SIZE=64 python -u cifar/train.py \
        --group imgeq --index "$i" \
        --epochs 200 --patience 10 --val-every 5 \
        --batch-size 16 --lr 2e-5 --lbd 100 --seed 0 \
        --train-gamma "$mode" --train-power "$power" --train-steps 100 \
        --data "$split" --out-root "$root/$tag"
      IMG_DATA="$DATA" IMG_GAMMA=100 EQ_TAG="$tag" EVAL_POWER="$power" \
        python -u cifar/img_eval.py "$DATA" eq 100 "$i"
    done
  done << 'EOF'
u1 uniform 1
u2 power 2
u3 power 3
disc3 discrete 3
EOF
}

case "$SHARD" in
  g100)
    one DATA="$DATA" MODE=a0 GAMMA=100
    eq_img
    for i in $(seq 0 8); do
      one DATA="$DATA" MODE=head GAMMA=100 SLURM_ARRAY_TASK_ID="$i"
    done
    for i in $(seq 0 4); do
      one DATA="$DATA" MODE=open GAMMA=100 SLURM_ARRAY_TASK_ID="$i"
    done
    for i in $(seq 0 26); do
      one DATA="$DATA" MODE=link GAMMA=100 SLURM_ARRAY_TASK_ID="$i"
    done
    one DATA="$DATA" MODE=l1 GAMMA=100 SLURM_ARRAY_TASK_ID=0
    for i in $(seq 0 7); do
      one DATA="$DATA" MODE=sg GAMMA=100 SLURM_ARRAY_TASK_ID="$i"
    done
    ;;
  ghigh)
    one DATA="$DATA" MODE=a0 GAMMA=200
    one DATA="$DATA" MODE=a0 GAMMA=400
    one DATA="$DATA" MODE=a0 GAMMA=800
    for g in 200 400; do
      for i in $(seq 0 8); do
        one DATA="$DATA" MODE=head GAMMA="$g" SLURM_ARRAY_TASK_ID="$i"
      done
    done
    ;;
  match)
    one DATA="$DATA" MODE=match GAMMA=100 MATCH_TAG=trainp2 MATCH_POWER=2 MATCH_KIND=power MATCH_EVAL=match
    one DATA="$DATA" MODE=match GAMMA=100 MATCH_TAG=trainp3 MATCH_POWER=3 MATCH_KIND=power MATCH_EVAL=match
    one DATA="$DATA" MODE=match GAMMA=100 MATCH_TAG=disc3 MATCH_POWER=3 MATCH_KIND=discrete MATCH_EVAL=match
    one DATA="$DATA" MODE=match GAMMA=200 MATCH_TAG=trainp2 MATCH_POWER=2 MATCH_KIND=power MATCH_EVAL=matchhi
    one DATA="$DATA" MODE=match GAMMA=200 MATCH_TAG=trainp3 MATCH_POWER=3 MATCH_KIND=power MATCH_EVAL=matchhi
    one DATA="$DATA" MODE=match GAMMA=400 MATCH_TAG=trainp2 MATCH_POWER=2 MATCH_KIND=power MATCH_EVAL=matchhi
    one DATA="$DATA" MODE=match GAMMA=400 MATCH_TAG=trainp3 MATCH_POWER=3 MATCH_KIND=power MATCH_EVAL=matchhi
    for i in $(seq 0 3); do
      one DATA="$DATA" MODE=matchh GAMMA=100 SLURM_ARRAY_TASK_ID="$i"
    done
    ;;
  *)
    echo "unknown shard ${SHARD}" >&2
    exit 1
    ;;
esac
trap - TERM
echo "all ${DATA} ${SHARD} steps finished at $(date)"
