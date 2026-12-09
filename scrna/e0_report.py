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
CHUNK = 65536


def _quantile(x, q):
    if x.size == 0:
        return None
    return float(np.quantile(x, q))


def _counted_quantile(counts, q):
    """Quantile of a value-to-frequency map. Each observed nonzero counts once."""
    if not counts:
        return None
    total = sum(int(count) for count in counts.values())
    if total <= 0:
        return None
    target = float(q) * float(total)
    seen = 0
    for value, count in sorted(counts.items()):
        seen += int(count)
        if seen >= target:
            return float(value)
    return float(max(counts))


def _accumulate_train(dset):
    n, g = dset.shape
    sum1 = np.zeros(g, dtype=np.float64)
    sum2 = np.zeros(g, dtype=np.float64)
    zero = np.zeros(g, dtype=np.float64)
    lib = np.empty(n, dtype=np.float32)
    train_min = np.inf
    train_max = -np.inf
    gap = 0.0
    nonzero_counts = {}
    seen = 0
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        raw = np.asarray(dset[start:stop])
        if np.issubdtype(raw.dtype, np.floating):
            gap = max(gap, float(np.max(np.abs(raw - np.rint(raw)))))
        block = np.asarray(raw, dtype=np.float64)
        train_min = min(train_min, float(block.min()))
        train_max = max(train_max, float(block.max()))
        sum1 += block.sum(0, dtype=np.float64)
        sum2 += np.square(block).sum(0)
        zero += (block == 0).sum(0)
        lib[start:stop] = block.sum(1)
        positive = block[block > 0]
        if positive.size:
            values, counts = np.unique(positive, return_counts=True)
            for value, count in zip(values.tolist(), counts.tolist()):
                nonzero_counts[value] = nonzero_counts.get(value, 0) + int(count)
        seen = stop
        if start % (CHUNK * 8) == 0:
            print(json.dumps({"train_rows": int(seen), "of": int(n)}), flush=True)
    mean = sum1 / float(n)
    var = np.maximum(sum2 / float(n) - np.square(mean), 0.0)
    zero_frac = zero / float(n)
    nz = nonzero_counts
    return {
        "n": n,
        "g": g,
        "mean": mean,
        "var": var,
        "zero_frac": zero_frac,
        "lib": lib,
        "train_min": float(train_min),
        "train_max": float(train_max),
        "integer_gap": float(gap),
        "nz_sample": nz,
    }


def _extract_cols(dset, keep):
    n = dset.shape[0]
    out = np.empty((n, keep.size), dtype=np.float32)
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        block = np.asarray(dset[start:stop], dtype=np.float32)
        out[start:stop] = block[:, keep]
    return out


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
        stats = _accumulate_train(f["train"]["counts"])
        n_val = int(f["val"]["counts"].shape[0])
        n_test = int(f["test"]["counts"].shape[0])
        mean = stats["mean"]
        var = stats["var"]
        nz = stats["nz_sample"]
        s = _counted_quantile(nz, 0.99) or 1.0
        report = {
            "source": str(DATA),
            "n_genes_file": int(stats["g"]),
            "n_train": int(stats["n"]),
            "n_val": n_val,
            "n_test": n_test,
            "train_min": stats["train_min"],
            "train_max": stats["train_max"],
            "integer_gap": stats["integer_gap"],
            "zero_fraction_train": float(stats["zero_frac"].mean()),
            "implementation_id": "audited_v1_stream_e0",
        }
        if report["train_min"] < -1e-8 or report["integer_gap"] > 1e-4:
            raise SystemExit(f"train counts are not nonnegative integers: {report}")
        lib = stats["lib"]
        report["library_size"] = {
            "mean": float(lib.mean()),
            "q05": _quantile(lib, 0.05),
            "q50": _quantile(lib, 0.50),
            "q95": _quantile(lib, 0.95),
            "q99": _quantile(lib, 0.99),
        }
        report["gene_mean_q50"] = _quantile(mean, 0.5)
        report["gene_var_over_mean_q50"] = _quantile(var / np.maximum(mean, 1e-8), 0.5)
        report["s_q99"] = s
        report["s_q95"] = _counted_quantile(nz, 0.95)
        report["s_q999"] = _counted_quantile(nz, 0.999)
        report["nonzero_count_q50"] = _counted_quantile(nz, 0.5)
        report["nonzero_Y_q50"] = None if not s else _counted_quantile(nz, 0.5) / s
        report["scale_method"] = "exact nonzero frequency quantile"
        med = report["nonzero_Y_q50"]
        report["lambda_max_for_median_count_10"] = None if not med else float(10.0 / med)
        cv = np.sqrt(var + 1e-12) / (mean + 1e-8)
        n_keep = min(N_GENES, int(stats["g"]))
        keep = np.argsort(cv)[-n_keep:]
        keep.sort()
        report["n_genes_pilot"] = int(n_keep)
        report["gene_names"] = genes[keep].tolist()
        print(json.dumps({"extracting_genes": int(n_keep)}), flush=True)
        x_train = _extract_cols(f["train"]["counts"], keep)
        x_val = _extract_cols(f["val"]["counts"], keep)
        x_test = _extract_cols(f["test"]["counts"], keep)
    zero_test = float((x_test == 0).mean())
    report["zero_fraction_test"] = zero_test
    np.savez(
        OUT / "data.npz",
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        s=np.float32(s),
        gene_index=keep.astype(np.int64),
    )
    (OUT / "e0_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k != "gene_names"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
