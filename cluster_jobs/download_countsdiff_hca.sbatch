#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=cpubase_bycore_b4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=dl-countsdiff-hca
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-dl-countsdiff-%j.out

set -euo pipefail
WORKDIR=/home/tomsama/scratch/ext/zenodo_countsdiff
DESTDIR=/home/tomsama/scratch/itdpdm/datasets/scrna
TAR="$WORKDIR/countsdiff_data.tar.gz"
URL='https://zenodo.org/records/20882786/files/countsdiff_data.tar.gz?download=1'
EXPECTED_MIN=17000000000

mkdir -p "$WORKDIR" "$DESTDIR"
cd "$WORKDIR"
echo "host=$(hostname) start=$(date)"
echo "downloading $URL"

wget -c -O "$TAR" "$URL"
SZ=$(stat -c%s "$TAR")
echo "downloaded_bytes=$SZ at=$(date)"
if [[ "$SZ" -lt "$EXPECTED_MIN" ]]; then
  echo "incomplete download size=$SZ" >&2
  exit 2
fi

echo "listing archive for filtered_hca_data.hdf5"
MEM=$(tar -tzf "$TAR" | grep -F 'filtered_hca_data.hdf5' | head -1)
if [[ -z "${MEM}" ]]; then
  echo "filtered_hca_data.hdf5 not found in archive" >&2
  exit 3
fi
echo "extracting $MEM"
tar -xzf "$TAR" -C "$WORKDIR" -- "$MEM"
FOUND=$(find "$WORKDIR" -name filtered_hca_data.hdf5 | head -1)
if [[ -z "${FOUND}" ]]; then
  echo "extract failed" >&2
  exit 4
fi
cp -f "$FOUND" "$DESTDIR/filtered_hca_data.hdf5"
ls -lh "$DESTDIR/filtered_hca_data.hdf5"
echo "removing tar to free space"
rm -f "$TAR"
echo "done=$(date)"
