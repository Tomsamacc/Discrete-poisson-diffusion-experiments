import json
import sys
from pathlib import Path

import h5py
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

DATA = Path("/home/tomsama/scratch/itdpdm/datasets/scrna/filtered_hca_data.hdf5")
OUT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments/experiments/scrna/fetus/pilot200")
N_GENES = 200


def _counts(group):
    x = np.asarray(group["counts"])
    return x.astype(np.float64)


def _quantile(x, q):
    if x.size == 0:
        return None
    return float(np.quantile(x, q))


def main():
    if not DATA.is_file():
        raise SystemExit(
            "missing "
            + str(DATA)
            + " ; download CountsDiff Zenodo record 20882786 and extract data/dnadiff/filtered_hca_data.hdf5"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(DATA, "r") as f:
        genes = np.asarray(f["gene_names"]).astype(str)
        train = _counts(f["train"])
        val = _counts(f["val"])
        test = _counts(f["test"])
    report = {
        "source": str(DATA),
        "n_genes_file": int(train.shape[1]),
        "n_train": int(train.shape[0]),
        "n_val": int(val.shape[0]),
        "n_test": int(test.shape[0]),
        "train_min": float(train.min()),
        "train_max": float(train.max()),
        "integer_gap": float(np.max(np.abs(train - np.rint(train)))),
        "zero_fraction_train": float((train == 0).mean()),
        "zero_fraction_test": float((test == 0).mean()),
    }
    if report["train_min"] < -1e-8 or report["integer_gap"] > 1e-4:
        raise SystemExit(f"train counts are not nonnegative integers: {report}")
    lib = train.sum(1)
    report["library_size"] = {
        "mean": float(lib.mean()),
        "q05": _quantile(lib, 0.05),
        "q50": _quantile(lib, 0.50),
        "q95": _quantile(lib, 0.95),
        "q99": _quantile(lib, 0.99),
    }
    mean = train.mean(0)
    var = train.var(0)
    report["gene_mean_q50"] = _quantile(mean, 0.5)
    report["gene_var_over_mean_q50"] = _quantile(var / np.maximum(mean, 1e-8), 0.5)
    nz = train[train > 0]
    s = float(np.quantile(nz, 0.99))
    report["s_q99"] = s
    report["s_q95"] = float(np.quantile(nz, 0.95))
    report["s_q999"] = float(np.quantile(nz, 0.999))
    report["nonzero_count_q50"] = _quantile(nz, 0.5)
    y = train / s
    y_nz = y[train > 0]
    report["nonzero_Y_q50"] = _quantile(y_nz, 0.5)
    med = report["nonzero_Y_q50"]
    report["lambda_max_for_median_count_10"] = None if not med else float(10.0 / med)
    cv = np.sqrt(var + 1e-12) / (mean + 1e-8)
    n_keep = min(N_GENES, train.shape[1])
    keep = np.argsort(cv)[-n_keep:]
    keep.sort()
    report["n_genes_pilot"] = int(n_keep)
    report["gene_names"] = genes[keep].tolist()
    np.savez(
        OUT / "data.npz",
        x_train=train[:, keep].astype(np.float32),
        x_val=val[:, keep].astype(np.float32),
        x_test=test[:, keep].astype(np.float32),
        s=np.float32(s),
        gene_index=keep.astype(np.int64),
    )
    (OUT / "e0_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k != "gene_names"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
