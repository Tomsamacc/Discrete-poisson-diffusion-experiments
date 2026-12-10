#!/bin/bash
#SBATCH --job-name=imagenet-dl
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-imagenet-dl-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
source "$HOME/venv/itdpdm/bin/activate"
DEST=/home/tomsama/scratch/itdpdm/datasets/imagenet1k
mkdir -p "$DEST"
echo "host=$(hostname) date=$(date)"
echo "Archives only. The unpacked training set would exceed the file quota."
python - << 'PY'
import academictorrents as at
dest = "/home/tomsama/scratch/itdpdm/datasets/imagenet1k"
for digest in (
    "a306397ccf9c2ead27155983c254227c0fd938e2",
    "5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5",
):
    print("get", digest, flush=True)
    path = at.get(digest, datastore=dest)
    print("saved", path, flush=True)
PY
find "$DEST" -type f -printf '%s %p\n' | sort -n | tail
echo "done at $(date)"
