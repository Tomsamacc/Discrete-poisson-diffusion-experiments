#!/bin/bash
#SBATCH --job-name=c10-t1000
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-c10-t1000-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
RUN="experiments/cifar/free/s0/m23_moment_free"
echo "cifar10 m23_moment_free gamma 100 T 1000 constant then quadratic at $(date)"
python -u cifar/c10_fid10k.py "$RUN" 100 1 1000
python -u cifar/c10_fid10k.py "$RUN" 100 2 1000
echo "done at $(date)"
