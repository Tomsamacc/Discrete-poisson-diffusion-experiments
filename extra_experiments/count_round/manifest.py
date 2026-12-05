"""Build the fixed splits, scales, corruption bank, and reference rows once."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from bench.common import sha256_file
from bench.count2d_run import median_gamma
from count_round.matrices import log_scales, power_means, signal_scale_dense_or_sparse, take_rows
from count_round.plan import BANK_VIEWS, DATA, PHASE0, REFERENCE_CAP, RUN, SPLIT_SEED, STREAM_SEED
from count_round.store import write_json


def _new_rng():
    return np.random.default_rng(STREAM_SEED)


def _split_indices(n):
    permutation = _new_rng().permutation(int(n))
    n_val = int(round(float(n) * 0.10))
    val = np.sort(permutation[:n_val].astype(np.int64))
    train = np.sort(permutation[n_val:].astype(np.int64))
    return train, val, {
        "split_seed": SPLIT_SEED,
        "stream": "new numpy Generator(20261203) used only for this permutation",
        "n_val_rule": "int(round(0.10 * n_original_train))",
        "n_original": int(n),
        "n_train": int(train.size),
        "n_val": int(val.size),
    }


def _bank(val_matrix, scale, log_c1):
    rng = _new_rng()
    n_val = int(val_matrix.shape[0])
    replace = n_val < BANK_VIEWS
    index = rng.choice(n_val, size=BANK_VIEWS, replace=replace).astype(np.int64)
    u = rng.random(BANK_VIEWS).astype(np.float64)
    gamma = 100.0 * np.maximum(u * u, 1e-6)
    y = take_rows(val_matrix, index).astype(np.float64) / np.asarray(scale, dtype=np.float64)
    z = rng.poisson(np.maximum(gamma[:, None] * y, 0.0)).astype(np.float32)
    c = np.exp(np.asarray(log_c1, dtype=np.float64))
    prior = None
    return {
        "index": index,
        "u": u.astype(np.float32),
        "gamma": gamma.astype(np.float64),
        "z": z,
        "y": y.astype(np.float32),
        "replace": bool(replace),
        "unique_rows": int(np.unique(index).size),
        "c": c,
        "prior_placeholder": prior,
    }


def _reference(n_test):
    n_ref = int(min(REFERENCE_CAP, int(n_test)))
    ids = _new_rng().choice(int(n_test), size=n_ref, replace=False).astype(np.int64)
    return ids, {
        "reference_seed": STREAM_SEED,
        "stream": "new numpy Generator(20261203), independent of the split stream",
        "n_test": int(n_test),
        "n_ref": n_ref,
        "rule": "use all test rows when n_test < 2048; otherwise 2048 ids without replacement",
    }


def _frozen_bandwidth(test_matrix, reference_ids):
    reference = take_rows(test_matrix, reference_ids).astype(np.float64)
    center = reference.mean(0)
    std = np.sqrt(np.maximum(reference.var(0), 1.0))
    standardized = (reference - center) / std
    return {
        "gamma_standardized": float(median_gamma(standardized, seed=2026)),
        "gamma_raw_reference": float(median_gamma(reference, seed=2026)),
        "center_mean": float(center.mean()),
        "std_mean": float(std.mean()),
        "bandwidth_function": "bench.count2d_run.median_gamma",
        "standardization": "reference mean and population std, floor variance at 1",
    }


def _prior_mse(y, prior_y, log_c1):
    c = np.exp(np.asarray(log_c1, dtype=np.float64))
    residual = (np.asarray(y, dtype=np.float64) - np.asarray(prior_y, dtype=np.float64)) / c
    return float(np.mean(residual * residual))


def _gamma_bins(gamma):
    edges = np.asarray([0.0, 1e-4, 0.1, 1.0, 10.0, 100.0], dtype=np.float64)
    bins = np.digitize(gamma, edges, right=True)
    return {
        "edges": edges.tolist(),
        "counts": [int(np.sum(bins == i)) for i in range(1, len(edges) + 1)],
        "min": float(gamma.min()),
        "max": float(gamma.max()),
    }


def _save_common(dest, payload, arrays):
    dest.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(dest / name, value)
    write_json(dest / "meta.json", payload)


def _finish_dataset(name, train, val, test, scale, scale_rule, split_meta, cell_ids=None):
    means, observed = power_means(train, powers=(1, 2, 3, 4, 6))
    if observed["min"] < 0:
        raise RuntimeError(f"{name} has negative counts")
    c_x, log_c = log_scales(means, scale)
    prior_y = means[1] / np.asarray(scale, dtype=np.float64)
    moments_y = {order: means[order] / np.power(scale, order) for order in (1, 2, 3)}
    bank = _bank(val, scale, log_c[1])
    reference_ids, reference_meta = _reference(test.shape[0])
    bandwidth = _frozen_bandwidth(test, reference_ids)
    payload = {
        "dataset": name,
        "scale_rule": scale_rule,
        "split": split_meta,
        "observed": observed,
        "library_mean": float(means[1].sum()),
        "prior_y_mean": float(prior_y.mean()),
        "prior_mse_on_bank": _prior_mse(bank["y"], prior_y, log_c[1]),
        "bank": {
            "views": BANK_VIEWS,
            "replace": bank["replace"],
            "unique_rows": bank["unique_rows"],
            "gamma": _gamma_bins(bank["gamma"]),
            "stream": "new numpy Generator(20261203), independent of split and reference",
            "z_dtype": "float32",
            "selection_rows_include_gamma0": False,
        },
        "reference": reference_meta,
        "bandwidth": bandwidth,
        "c_definition": "c_X=max(1, sqrt(E_train[X^(2r)])), c_Y=c_X/s^r",
        "paths": {},
    }
    arrays = {
        "scale.npy": np.asarray(scale, dtype=np.float64),
        "mean_x.npy": means[1],
        "mean_x2.npy": means[2],
        "mean_x4.npy": means[4],
        "mean_x6.npy": means[6],
        "prior_y.npy": prior_y,
        "log_c1.npy": log_c[1],
        "log_c2.npy": log_c[2],
        "log_c3.npy": log_c[3],
        "moment_y2.npy": moments_y[2],
        "moment_y3.npy": moments_y[3],
        "bank_index.npy": bank["index"],
        "bank_gamma.npy": bank["gamma"],
        "bank_z.npy": bank["z"],
        "reference_ids.npy": reference_ids,
    }
    if cell_ids is not None:
        arrays["val_cell_ids.npy"] = np.asarray(cell_ids)
    dest = RUN / "manifest" / name
    _save_common(dest, payload, arrays)
    payload["manifest_dir"] = str(dest)
    write_json(dest / "meta.json", payload)
    print({"manifest": name, "train": int(train.shape[0]), "val": int(val.shape[0]), "library": payload["library_mean"]}, flush=True)
    return payload


def build_20news():
    matrix = sparse.load_npz(DATA / "20newsgroups/x_train.npz").tocsr()
    test = sparse.load_npz(DATA / "20newsgroups/x_test.npz").tocsr()
    train_index, val_index, split_meta = _split_indices(matrix.shape[0])
    train = matrix[train_index]
    val = matrix[val_index]
    scale = signal_scale_dense_or_sparse(train)
    payload = _finish_dataset(
        "20newsgroups",
        train,
        val,
        test,
        scale,
        "gene_scale on the new train only: 99th percentile of stored nonzero counts, floor 1",
        split_meta,
    )
    np.save(RUN / "manifest/20newsgroups/train_index.npy", train_index)
    np.save(RUN / "manifest/20newsgroups/val_index.npy", val_index)
    payload["source_sha256"] = {
        "x_train": sha256_file(DATA / "20newsgroups/x_train.npz"),
        "x_test": sha256_file(DATA / "20newsgroups/x_test.npz"),
    }
    payload["test_unchanged"] = True
    write_json(RUN / "manifest/20newsgroups/meta.json", payload)


def build_dentate():
    matrix = np.load(DATA / "dentate_gyrus/x_train.npy")
    test = np.load(DATA / "dentate_gyrus/x_test.npy")
    train_ids = np.load(PHASE0 / "dentate_train_idx.npy")
    identity = json.loads((PHASE0 / "dentate_identity.json").read_text())
    got = hashlib.sha256(train_ids.astype(np.int64).tobytes()).hexdigest()
    if got != identity["train_idx_sha256"]:
        raise RuntimeError("Dentate train index hash does not match the audit")
    cell_ids = np.load(PHASE0 / "dentate_train_cell_ids.npy", allow_pickle=True)
    if len(cell_ids) != matrix.shape[0]:
        raise RuntimeError("Dentate cell ids are not aligned with x_train")
    train_index, val_index, split_meta = _split_indices(matrix.shape[0])
    split_meta["source_protocol"] = "spliced_plus_unspliced_random_80_20"
    split_meta["audited_train_idx_sha256"] = got
    scale = signal_scale_dense_or_sparse(matrix[train_index])
    payload = _finish_dataset(
        "dentate_gyrus",
        matrix[train_index],
        matrix[val_index],
        test,
        scale,
        "gene_scale on the new train only: 99th percentile across cells, including zeros, floor 1",
        split_meta,
        cell_ids=cell_ids[val_index],
    )
    np.save(RUN / "manifest/dentate_gyrus/train_index.npy", train_index)
    np.save(RUN / "manifest/dentate_gyrus/val_index.npy", val_index)
    payload["source_sha256"] = {
        "x_train": sha256_file(DATA / "dentate_gyrus/x_train.npy"),
        "x_test": sha256_file(DATA / "dentate_gyrus/x_test.npy"),
        "cell_ids": sha256_file(PHASE0 / "dentate_train_cell_ids.npy"),
    }
    payload["test_unchanged"] = True
    payload["data_definition"] = "audited spliced+unspliced x_train/x_test, not adata.X"
    write_json(RUN / "manifest/dentate_gyrus/meta.json", payload)


def build_onek():
    train = sparse.load_npz(DATA / "onek1k/x_train.npz").tocsr()
    val = sparse.load_npz(DATA / "onek1k/x_val.npz").tocsr()
    test = sparse.load_npz(DATA / "onek1k/x_test.npz").tocsr()
    scale = np.load(DATA / "onek1k/scale.npy").astype(np.float64)
    split_meta = {
        "protocol": "existing donor-disjoint train/val/test, not reshuffled",
        "split_seed": 20261125,
        "n_train": int(train.shape[0]),
        "n_val": int(val.shape[0]),
        "n_test": int(test.shape[0]),
    }
    payload = _finish_dataset(
        "onek1k",
        train,
        val,
        test,
        scale,
        "existing scale.npy from the donor-disjoint train: 99th percentile of nonzero counts with values clipped at 500 before the histogram",
        split_meta,
    )
    payload["source_sha256"] = {
        "x_train": sha256_file(DATA / "onek1k/x_train.npz"),
        "x_val": sha256_file(DATA / "onek1k/x_val.npz"),
        "x_test": sha256_file(DATA / "onek1k/x_test.npz"),
        "scale": sha256_file(DATA / "onek1k/scale.npy"),
    }
    payload["donor_disjoint_preserved"] = True
    write_json(RUN / "manifest/onek1k/meta.json", payload)


def build_all():
    RUN.mkdir(parents=True, exist_ok=True)
    build_20news()
    build_dentate()
    build_onek()
    print({"manifest_root": str(RUN / "manifest")}, flush=True)


if __name__ == "__main__":
    build_all()
