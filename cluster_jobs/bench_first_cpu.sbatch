#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-bench-first-cpu-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
source "$HOME/venv/itdpdm/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONDONTWRITEBYTECODE=1
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

echo "mode=${MODE} host=$(hostname) start=$(date)"
if [[ "$MODE" == "preflight" ]]; then
  python -u -m bench.inventory --output runs/audited_v1/b0_preflight/inventory.json
  python -u -m bench.selfcheck --output runs/audited_v1/b0_preflight/selfcheck.json
elif [[ "$MODE" == "oracle" ]]; then
  python -u -m bench.oracle_scalar \
    --prior "$PRIOR" \
    --linear-steps "${LINEAR_STEPS:-10,20,50,100,200}" \
    --quadratic-steps "${QUADRATIC_STEPS:-20,100}" \
    --paths "${PATHS:-20000}" \
    --seed "${SEED:-10000}" \
    --output "${OUTDIR:-runs/audited_v1/b1_oracle}"
elif [[ "$MODE" == "oracle_confirm" ]]; then
  python -u -m bench.oracle_scalar \
    --prior "$PRIOR" \
    --linear-steps "${LINEAR_STEPS:-10,20,50,100,200,500}" \
    --quadratic-steps "${QUADRATIC_STEPS:-20,100}" \
    --paths "${PATHS:-200000}" \
    --seed "${SEED:-10000}" \
    --output "${OUTDIR:-runs/audited_v1/b2_oracle_confirm}"
elif [[ "$MODE" == "oracle_errors" ]]; then
  python -u -m bench.oracle_errors \
    --output "${OUTDIR:-runs/audited_v1/a2_oracle_errors}" \
    --rare-output runs/audited_v1/b2_oracle_confirm
  python -u -m bench.export_tables
else
  echo "unknown MODE=${MODE}" >&2
  exit 2
fi
echo "mode=${MODE} done=$(date)"
