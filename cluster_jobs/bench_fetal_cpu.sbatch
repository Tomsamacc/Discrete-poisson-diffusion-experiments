#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-bench-fetal-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
source "$HOME/venv/itdpdm/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONDONTWRITEBYTECODE=1
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

MODE="${MODE:-e0}"
echo "mode=${MODE} host=$(hostname) start=$(date)"
if [[ "$MODE" == "e0" ]]; then
  python -u -m scrna.e0_report
elif [[ "$MODE" == "train_mean" ]]; then
  python -u -m scrna.train_mean ${EXTRA_ARGS:-}
else
  echo "unknown MODE=${MODE}" >&2
  exit 2
fi
echo "mode=${MODE} done=$(date)"
