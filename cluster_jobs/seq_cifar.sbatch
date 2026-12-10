#!/bin/bash
#SBATCH --job-name=seq-cifar
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-seq-cifar-%j.out

set -euo pipefail
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
ROOT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments"

again() {
  echo "walltime, resubmit cifar chain at $(date)"
  sbatch "$ROOT/cluster_jobs/seq_cifar.sbatch"
}
trap again TERM

one() {
  local script="$1"
  shift
  echo "begin ${script} $* at $(date)"
  env "$@" bash "$script"
  echo "end ${script} at $(date)"
}

one "$ROOT/cluster_jobs/cifar_m1l1.sbatch"
one "$ROOT/cluster_jobs/cifar100_m1l1.sbatch" GAMMA=100
for i in $(seq 0 7); do
  one "$ROOT/cluster_jobs/cifar_vssg.sbatch" SLURM_ARRAY_TASK_ID="$i"
done
for i in $(seq 0 7); do
  one "$ROOT/cluster_jobs/cifar100_vssg.sbatch" GAMMA=100 SLURM_ARRAY_TASK_ID="$i"
done
for i in $(seq 0 3); do
  one "$ROOT/cluster_jobs/cifar100_matchh.sbatch" SLURM_ARRAY_TASK_ID="$i"
done
for i in $(seq 0 3); do
  one "$ROOT/cluster_jobs/cifar100_matchhi.sbatch" SLURM_ARRAY_TASK_ID="$i"
done
for i in $(seq 0 1); do
  one "$ROOT/cluster_jobs/cifar_fid10k.sbatch" SLURM_ARRAY_TASK_ID="$i"
done
for i in $(seq 0 1); do
  one "$ROOT/cluster_jobs/psnr_snr1.sbatch" SLURM_ARRAY_TASK_ID="$i"
done
eq_cifar() {
  local group="$1" data="$2" out="$3" tag="$4" mode="$5" power="$6" evalkind="$7"
  for i in $(seq 0 8); do
    echo "eq ${group} ${tag} ${i} at $(date)"
    python -u cifar/train.py --group "$group" --index "$i" \
      --epochs 200 --patience 10 --val-every 5 \
      --batch-size 64 --lr 2e-5 --lbd 100 --seed 0 \
      --train-gamma "$mode" --train-power "$power" --train-steps 100 \
      --data "$data" --out-root "$out/$tag"
    if [ "$evalkind" = "c10" ]; then
      NAME=$(C100_GAMMA=100 python -c "from cifar.variants import cifar_eq_rows; print(cifar_eq_rows()[$i]['name'])")
      python -u cifar/c10_fid10k.py "$out/$tag/s0/$NAME" 100 "$power" 100
    else
      C100_GAMMA=100 python -u cifar/c100_eval.py eq 100 "$i" "$power" "$tag"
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
trap - TERM
echo "all cifar steps finished at $(date)"
