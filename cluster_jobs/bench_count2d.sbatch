#!/bin/bash
#SBATCH --account=def-jcgroup
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpubase_bygpu_b4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/cluster_jobs/slurm-bench-count2d-%j.out

set -euo pipefail
module purge
module load StdEnv/2023 gcc
module load scipy-stack/2025a
module load cuda/12.9
source "$HOME/venv/itdpdm/bin/activate"
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTHONPATH="/home/tomsama/scratch/count-flow-matching:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONDONTWRITEBYTECODE=1
cd /home/tomsama/scratch/Discrete-poisson-diffusion-experiments

MODE="${MODE:-ours}"
SEED="${SEED:-0}"
echo "mode=${MODE} seed=${SEED} host=$(hostname) start=$(date)"

if [[ "$MODE" == "ours" ]]; then
  python -u -m bench.count2d_run \
    --seed "$SEED" \
    --train-steps "${TRAIN_STEPS:-20000}" \
    --sample-steps "${SAMPLE_STEPS:-100}" \
    --samples "${SAMPLES:-2000}" \
    --output runs/audited_v1/c1_countfm_toy
elif [[ "$MODE" == "countfm" ]]; then
  OUT="runs/audited_v1/c1_countfm_toy/countfm_s${SEED}"
  mkdir -p "$OUT"
  python -u -m bench.run_countfm_job \
    --data /home/tomsama/scratch/itdpdm/datasets/countfm_toy/data.npz \
    --out "$OUT" \
    --epochs "${EPOCHS:-20000}" \
    --samples "${SAMPLES:-2000}" \
    --sample-steps "${SAMPLE_STEPS:-1000}" \
    --seed "$SEED"
elif [[ "$MODE" == "fetal_e0" ]]; then
  python -u -m scrna.e0_report
elif [[ "$MODE" == "fetal_train_mean" ]]; then
  python -u -m scrna.train_mean --input "${INPUT:-log1p}" --epochs "${EPOCHS:-40}" --seed "${SEED:-0}"
elif [[ "$MODE" == "fetal_bundle" ]]; then
  python -u -m scrna.train_mean --input z_over_lambda --epochs "${EPOCHS:-40}" --seed "${SEED:-0}"
  for STEPS in ${EVAL_STEPS:-20 50 100 200}; do
    echo "sample_eval log1p T=${STEPS}"
    python -u -m scrna.sample_eval --input log1p --n "${SAMPLES:-5000}" --steps "$STEPS"
    mv -f experiments/scrna/fetus/pilot200/log1p/sample_eval.json \
      "experiments/scrna/fetus/pilot200/log1p/sample_eval_T${STEPS}.json"
    echo "sample_eval z_over_lambda T=${STEPS}"
    python -u -m scrna.sample_eval --input z_over_lambda --n "${SAMPLES:-5000}" --steps "$STEPS"
    mv -f experiments/scrna/fetus/pilot200/z_over_lambda/sample_eval.json \
      "experiments/scrna/fetus/pilot200/z_over_lambda/sample_eval_T${STEPS}.json"
  done
elif [[ "$MODE" == "c_nfe_pack" ]]; then
  for SEED_I in ${SEEDS:-0 1 2}; do
    for STEPS in ${SAMPLE_STEPS_LIST:-50 500}; do
      echo "ours seed=${SEED_I} T=${STEPS}"
      python -u -m bench.count2d_run \
        --seed "$SEED_I" \
        --train-steps "${TRAIN_STEPS:-20000}" \
        --sample-steps "$STEPS" \
        --samples "${SAMPLES:-2000}" \
        --output runs/audited_v1/c1_countfm_toy
    done
  done
elif [[ "$MODE" == "matched" ]]; then
  python -u -m bench.count2d_matched --method "$METHOD"
elif [[ "$MODE" == "fetal_higher" ]]; then
  python -u -m bench.fetal_higher \
    --inputs "${INPUTS:-log1p,z_over_lambda}" \
    --steps "${TRAIN_STEPS:-10000}" \
    --sample-steps "${SAMPLE_STEPS_LIST:-50,100}" \
    --samples "${SAMPLES:-5000}" \
    --seed "${SEED:-0}"
elif [[ "$MODE" == "countfm_nfe_pack" ]]; then
  for SEED_I in ${SEEDS:-0}; do
    for STEPS in ${SAMPLE_STEPS_LIST:-100 200 500}; do
      OUT="runs/audited_v1/c1_countfm_toy/countfm_s${SEED_I}_T${STEPS}"
      echo "countfm seed=${SEED_I} T=${STEPS}"
      python -u -m bench.run_countfm_job \
        --data /home/tomsama/scratch/itdpdm/datasets/countfm_toy/data.npz \
        --out "$OUT" \
        --epochs "${EPOCHS:-20000}" \
        --samples "${SAMPLES:-2000}" \
        --sample-steps "$STEPS" \
        --seed "$SEED_I"
    done
  done
else
  echo "unknown MODE=${MODE}" >&2
  exit 2
fi
echo "mode=${MODE} done=$(date)"
