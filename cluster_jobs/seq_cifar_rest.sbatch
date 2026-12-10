#!/bin/bash
#SBATCH --job-name=seq-cifar-rest
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:SIGUSR1@180
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-seq-cifar-rest-%j.out

set -euo pipefail
set -m
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
ROOT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments"
DONE=0
sent=0
kid=""

again() {
  if [[ "$DONE" == 1 || "$sent" == 1 ]]; then
    return
  fi
  sent=1
  echo "walltime, resubmit cifar rest at $(date)"
  sbatch --dependency=afterany:"${SLURM_JOB_ID}" "$ROOT/cluster_jobs/seq_cifar_rest.sbatch" || true
  if [[ -n "$kid" ]]; then
    kill -TERM -- -"$kid" 2>/dev/null || true
  fi
  exit 0
}
trap again USR1 TERM

module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"

run() {
  echo "begin $* at $(date)"
  "$@" &
  kid=$!
  set +e
  wait "$kid"
  local status=$?
  set -e
  kid=""
  if [[ "$status" -gt 128 ]]; then
    again
    exit 0
  fi
  if [[ "$status" -ne 0 ]]; then
    echo "failed ${status}: $* at $(date)"
    exit "$status"
  fi
  echo "end $* at $(date)"
}

one() {
  local script="$1"
  shift
  run env "$@" bash "$script"
}

for i in 1 2 3; do
  one "$ROOT/cluster_jobs/cifar100_matchh.sbatch" SLURM_ARRAY_TASK_ID="$i"
done
for i in 0 1 2 3; do
  one "$ROOT/cluster_jobs/cifar100_matchhi.sbatch" SLURM_ARRAY_TASK_ID="$i"
done
for i in 0 1; do
  one "$ROOT/cluster_jobs/cifar_fid10k.sbatch" SLURM_ARRAY_TASK_ID="$i"
done
for i in 0 1; do
  if [[ "$i" == 0 ]]; then
    mark="$ROOT/experiments/cifar/gmax/lbd100/s0/a0_bounded/psnr_snr1.json"
  else
    mark="$ROOT/experiments/cifar100/g100/s0/a0_bounded/psnr_snr1.json"
  fi
  if [[ -f "$mark" ]]; then
    echo "skip psnr $i at $(date)"
    continue
  fi
  one "$ROOT/cluster_jobs/psnr_snr1.sbatch" SLURM_ARRAY_TASK_ID="$i"
done

eq_cifar() {
  local group="$1" data="$2" out="$3" tag="$4" mode="$5" power="$6" evalkind="$7"
  local i name
  for i in $(seq 0 8); do
    echo "eq ${group} ${tag} ${i} at $(date)"
    run python -u cifar/train.py --group "$group" --index "$i" \
      --epochs 200 --patience 10 --val-every 5 \
      --batch-size 64 --lr 2e-5 --lbd 100 --seed 0 \
      --train-gamma "$mode" --train-power "$power" --train-steps 100 \
      --data "$data" --out-root "$out/$tag"
    if [[ "$evalkind" == "c10" ]]; then
      name=$(C100_GAMMA=100 python -c "from cifar.variants import cifar_eq_rows; print(cifar_eq_rows()[$i]['name'])")
      run python -u cifar/c10_fid10k.py "$out/$tag/s0/$name" 100 "$power" 100
    else
      run env C100_GAMMA=100 python -u cifar/c100_eval.py eq 100 "$i" "$power" "$tag"
    fi
  done
}

C10="/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz"
C100="/home/tomsama/scratch/itdpdm/datasets/cifar100/split_80_20.npz"
eq_cifar eq "$C10" "$ROOT/experiments/cifar/eq" u1 uniform 1 c10
eq_cifar eq "$C10" "$ROOT/experiments/cifar/eq" u2 power 2 c10
eq_cifar eq "$C10" "$ROOT/experiments/cifar/eq" u3 power 3 c10
eq_cifar eq "$C10" "$ROOT/experiments/cifar/eq" disc3 discrete 3 c10
eq_cifar c100eq "$C100" "$ROOT/experiments/cifar100/g100" u1 uniform 1 c100
eq_cifar c100eq "$C100" "$ROOT/experiments/cifar100/g100" u2 power 2 c100
eq_cifar c100eq "$C100" "$ROOT/experiments/cifar100/g100" u3 power 3 c100
eq_cifar c100eq "$C100" "$ROOT/experiments/cifar100/g100" disc3 discrete 3 c100
DONE=1
trap - USR1 TERM
echo "cifar rest finished at $(date)"
