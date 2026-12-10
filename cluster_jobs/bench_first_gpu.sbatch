#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-bench-first-gpu-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
source "$HOME/venv/itdpdm/bin/activate"
export PATH="${CUDA_HOME}/bin:${PATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

MODE="${MODE:-profile}"
CHECKPOINT="${CHECKPOINT:-experiments/cifar/free/s0/m23_moment_free/best_ema.pt}"
POWER="${POWER:-2}"
GAMMA_MAX="${GAMMA_MAX:-100}"
echo "mode=${MODE} T=${STEPS:-na} power=${POWER} ckpt=${CHECKPOINT} tasks=${TASKS:-} host=$(hostname) start=$(date)"
if [[ "$MODE" == "profile" ]]; then
  python -u -m bench.cifar_profile \
    --checkpoint "$CHECKPOINT" \
    --steps "$STEPS" \
    --n "${N:-256}" \
    --batch "${BATCH:-8}" \
    --gamma-max "$GAMMA_MAX" \
    --power "$POWER" \
    --sample-seed 10000 \
    --output "${OUTDIR:-runs/audited_v1/b1_cifar_screen}"
elif [[ "$MODE" == "fid10k" ]]; then
  python -u -m bench.cifar_fid10k \
    --checkpoint "$CHECKPOINT" \
    --steps "$STEPS" \
    --n "${N:-10000}" \
    --batch "${BATCH:-16}" \
    --gamma-max "$GAMMA_MAX" \
    --power "$POWER" \
    --sample-seed 10000 \
    --output "${OUTDIR:-runs/audited_v1/b2_cifar_fid10k}"
elif [[ "$MODE" == "fid_pack" ]]; then
  if [[ -n "${TASKS_FILE:-}" ]]; then
    python -u -m bench.cifar_fid_pack \
      --tasks-file "$TASKS_FILE" \
      --n "${N:-10000}" \
      --batch "${BATCH:-16}" \
      --sample-seed 10000 \
      --decoder "${DECODER:-terminal_mean}" \
      --output "${OUTDIR:-runs/audited_v1/b2_cifar_fid10k}"
  else
    python -u -m bench.cifar_fid_pack \
      --tasks "$TASKS" \
      --n "${N:-10000}" \
      --batch "${BATCH:-16}" \
      --sample-seed 10000 \
      --decoder "${DECODER:-terminal_mean}" \
      --output "${OUTDIR:-runs/audited_v1/b2_cifar_fid10k}"
  fi
elif [[ "$MODE" == "confirm_pack" ]]; then
  python -u -m bench.cifar_fid_pack \
    --tasks-file "$TASKS_FILE" \
    --n "${N:-50000}" \
    --batch "${BATCH:-16}" \
    --sample-seed 10000 \
    --decoder "${DECODER:-terminal_mean}" \
    --output "${OUTDIR:-runs/audited_v1/b3_cifar_fid50k}"
else
  echo "unknown MODE=${MODE}" >&2
  exit 2
fi
echo "mode=${MODE} done=$(date)"
