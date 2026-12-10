#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=01:00:00
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=dl-small-data
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-dl-small-data-%j.out

# Small plan-15 files only. Hard cap rejects anything over 200 MB.
# Skipped: OneK1K subsampled 1.44 GB, processed 2.55 GB, and the full loom.
set -euo pipefail
MAX=200000000
NEWS_URL='http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz'
NEWS_BYTES=14464277
NEWS_DIR=/home/tomsama/scratch/itdpdm/datasets/bow/20newsgroups
DG_URL='https://stacks.stanford.edu/file/sh696dv4420/dentategyrus_scv.h5ad'
DG_BYTES=86220606
DG_DIR=/home/tomsama/scratch/itdpdm/datasets/scrna/dentate_gyrus

mkdir -p "$NEWS_DIR" "$DG_DIR"
echo "host=$(hostname) start=$(date)"

fetch() {
  local url="$1" dest="$2" expect="$3"
  if [[ -f "$dest" ]] && [[ "$(stat -c%s "$dest")" -eq "$expect" ]]; then
    echo "already_present $dest"
    return
  fi
  wget -c -O "$dest.partial" "$url"
  local sz
  sz=$(stat -c%s "$dest.partial")
  echo "downloaded $dest bytes=$sz"
  if [[ "$sz" -gt "$MAX" || "$sz" -ne "$expect" ]]; then
    echo "refusing $dest size=$sz expected=$expect cap=$MAX" >&2
    exit 2
  fi
  mv -f "$dest.partial" "$dest"
}

fetch "$NEWS_URL" "$NEWS_DIR/20news-bydate.tar.gz" "$NEWS_BYTES"
tar -xzf "$NEWS_DIR/20news-bydate.tar.gz" -C "$NEWS_DIR"
fetch "$DG_URL" "$DG_DIR/dentategyrus_scv.h5ad" "$DG_BYTES"
echo "done $(date)"
ls -lh "$NEWS_DIR/20news-bydate.tar.gz" "$DG_DIR/dentategyrus_scv.h5ad"
