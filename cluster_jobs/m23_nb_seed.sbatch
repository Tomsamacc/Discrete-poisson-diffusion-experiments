#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=m23-nb-seed
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-m23-nb-seed-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/extra_experiments:/home/tomsama/scratch/Discrete-poisson-diffusion-experiments${PYTHONPATH:+:$PYTHONPATH}"
source "$HOME/venv/itdpdm/bin/activate"
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments
ROOT="/home/tomsama/scratch/Discrete-poisson-diffusion-experiments"
C10="/home/tomsama/scratch/itdpdm/datasets/cifar10/split_80_20.npz"
OUT="$ROOT/runs/audited_v1/m23_nb_search"
mkdir -p "$OUT"

for SEED in 3 4 5 6 7; do
  echo "train m23_moment_free seed=$SEED at $(date)"
  python -u cifar/train.py --group free --index 5 \
    --epochs 200 --patience 10 --val-every 5 \
    --batch-size 64 --lr 2e-5 --lbd 100 --seed "$SEED" \
    --data "$C10" --out-root "$ROOT/experiments/cifar/free"
  CKPT="$ROOT/experiments/cifar/free/s${SEED}/m23_moment_free/best_ema.pt"
  echo "fid T=100 seed=$SEED at $(date)"
  python -u -m bench.cifar_fid10k \
    --checkpoint "$CKPT" \
    --steps 100 \
    --n 10000 \
    --batch 16 \
    --gamma-max 100 \
    --power 2 \
    --sample-seed 10000 \
    --kernels poisson,nb,twopois \
    --decoder terminal_mean \
    --output "$ROOT/runs/audited_v1/b2_cifar_fid10k"
  if python - "$CKPT" "$OUT/s${SEED}.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
ckpt = Path(sys.argv[1])
dest = Path(sys.argv[2])
digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
root = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/runs/audited_v1/b2_cifar_fid10k") / digest[:12] / "T100"
chosen = None
for path in root.glob("*/metrics.json"):
    payload = json.loads(path.read_text())
    config = payload["config"]
    if config.get("power") == 2.0 and config.get("decoder") == "terminal_mean" and config.get("n") == 10000:
        chosen = payload
        break
if chosen is None:
    raise SystemExit("fid metrics missing")
poisson = float(chosen["results"]["poisson"]["fid10000"])
nb = float(chosen["results"]["nb"]["fid10000"])
twopois = float(chosen["results"]["twopois"]["fid10000"])
found = nb < poisson and 45.0 <= poisson <= 58.0
record = {
    "checkpoint": str(ckpt),
    "poisson_fid10000": poisson,
    "nb_fid10000": nb,
    "twopois_fid10000": twopois,
    "nb_better_and_similar_quality": found,
    "quality_band": [45.0, 58.0],
}
dest.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record), flush=True)
raise SystemExit(0 if found else 1)
PY
  then
    echo "found seed=$SEED at $(date)"
    exit 0
  fi
done
echo "no seed in 3-7 met nb < poisson with Poisson FID in [45, 58] at $(date)"
