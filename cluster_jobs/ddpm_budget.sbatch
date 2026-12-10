#!/bin/bash
#SBATCH --job-name=ddpm-budget
#SBATCH --array=0-5
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-ddpm-budget-%A_%a.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

mapfile -t LINES < <(grep -v '^#' cifar/ddpm_budget_tasks.txt | grep -v '^$')
LINE="${LINES[$SLURM_ARRAY_TASK_ID]}"
IFS='|' read -r RUN REF DATASET N STEPS <<< "$LINE"
echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} dataset=${DATASET} steps=${STEPS} nfe=${STEPS} start=$(date)"
python -u extra_experiments/cifar/ddpm_fid.py "$RUN" "$REF" "$DATASET" "$N" "$STEPS"
echo "done task=${SLURM_ARRAY_TASK_ID} $(date)"
