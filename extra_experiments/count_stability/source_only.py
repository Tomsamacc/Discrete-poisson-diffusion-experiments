"""Independent Poisson source, with no network and no training."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from count_stability.metrics import evaluate_counts


TRAIN = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later/20newsgroups/x_train.npz")
TEST = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later/20newsgroups/x_test.npz")
OUT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/runs/audited_v1/countfm_source_pilot/20newsgroups/s0")


def sparsity(samples):
    values = np.asarray(samples)
    nnz = (values > 0).sum(axis=1)
    return {
        "total_mean": float(values.sum(axis=1).mean()),
        "total_p50": float(np.median(values.sum(axis=1))),
        "nnz_mean": float(nnz.mean()),
        "nnz_p50": float(np.median(nnz)),
        "zero_fraction": float((values == 0).mean()),
    }


def evaluate_source(n=256, seed=20261201):
    train = sparse.load_npz(TRAIN).tocsr()
    test = sparse.load_npz(TEST).tocsr()
    lam = np.asarray(train.mean(axis=0)).ravel().astype(np.float64)
    rng = np.random.default_rng(seed)
    source = rng.poisson(lam, size=(int(n), lam.size)).astype(np.float64)
    ref_index = np.sort(rng.choice(test.shape[0], size=int(n), replace=False))
    reference = np.asarray(test[ref_index].todense(), dtype=np.float64)
    metrics = evaluate_counts(source, reference, subset=min(256, n))
    payload = {
        "source": "independent_poisson",
        "network": None,
        "lambda_definition": "E_train[X_j], uniform over training documents",
        "lambda_sum": float(lam.sum()),
        "lambda_p50": float(np.median(lam)),
        "n": int(n),
        "seed": int(seed),
        "source_sparsity": sparsity(source),
        "reference_sparsity": sparsity(reference),
        "joint": {
            "library_w1": metrics["library_w1"],
            "sliced_w1": metrics["sliced_w1"],
            "mmd_status": metrics["mmd_status"],
            "mmd_standardized_bandwidth": metrics.get("mmd_standardized_bandwidth"),
            "mmd_raw_reference_bandwidth": metrics.get("mmd_raw_reference_bandwidth"),
            "bandwidth_rule_standardized": metrics.get("bandwidth_rule_standardized"),
            "bandwidth_rule_raw_reference": metrics.get("bandwidth_rule_raw_reference"),
            "gene_mean_mae": metrics["gene_mean_mae"],
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    array_path = OUT / "source_only_poisson_n256.npy"
    np.save(array_path, source.astype(np.float32))
    payload["samples"] = str(array_path)
    (OUT / "source_only.json").write_text(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    print(json.dumps(evaluate_source(), indent=2))
