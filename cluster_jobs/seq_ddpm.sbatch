#!/bin/bash
#SBATCH --job-name=seq-ddpm
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-seq-ddpm-%j.out

set -euo pipefail
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
ROOT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments"

again() {
  echo "walltime, resubmit ddpm at $(date)"
  sbatch "$ROOT/cluster_jobs/seq_ddpm.sbatch"
}
trap again TERM

for i in 0 1; do
  echo "ddpm dataset $i at $(date)"
  SLURM_ARRAY_TASK_ID=$i bash "$ROOT/cluster_jobs/ddpm_train.sbatch"
done
trap - TERM
echo "ddpm finished at $(date)"
