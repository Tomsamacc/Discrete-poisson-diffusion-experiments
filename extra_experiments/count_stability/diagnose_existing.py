"""Prior-mean check and a fresh T=100 path from the existing 20 Newsgroups checkpoint.

Does not rewrite that checkpoint.
"""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import sparse

from bench.kernels import prepare, sample
from bench.train_count_matrix import MomentMLP, exposure


ROOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments")
DATA = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later")
OUT = ROOT / "runs/audited_v1/count_stability_phase0"
CKPT = ROOT / "runs/audited_v1/e_later/20newsgroups/s0/checkpoint.pt"
DG_H5 = Path("/home/tomsama/scratch/itdpdm/datasets/scrna/dentate_gyrus/dentategyrus_scv.h5ad")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(arr.min()),
        "p50": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def prior_and_rollout():
    train = sparse.load_npz(DATA / "20newsgroups/x_train.npz").tocsr()
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    scale = np.asarray(blob["scale"], dtype=np.float64)
    mean_x = np.asarray(train.mean(axis=0)).ravel()
    library = np.asarray(train.sum(axis=1)).ravel()
    prior_y = mean_x / scale
    model = MomentMLP(int(blob["dim"]), 128)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    with torch.no_grad():
        a1, _, _ = model(torch.zeros(1, int(blob["dim"])), torch.zeros(1))
    a1 = a1.numpy().reshape(-1)
    decoded = a1 * scale
    rollout = []
    z = torch.zeros(2, int(blob["dim"]))
    gammas = exposure(100, 100.0, torch.device("cpu"))
    first_nonfinite = None
    with torch.no_grad():
        for i in range(100):
            h = float(gammas[i + 1] - gammas[i])
            t = (gammas[i].expand(2) / 100.0).clamp(0.0, 1.0)
            pred, _, _ = model(z, t)
            if not bool(torch.isfinite(pred).all()):
                first_nonfinite = i + 1
                rollout.append({"step": i + 1, "finite": False})
                break
            prepared = prepare("poisson", pred, policy="fallback", max_shape=1e8)
            increment = sample(prepared, h).to(dtype=z.dtype)
            z = z + increment
            decoded_now = pred * torch.as_tensor(scale)
            rollout.append({
                "step": i + 1,
                "finite": bool(torch.isfinite(z).all()),
                "h": h,
                "a1_max": float(pred.max()),
                "a1_p50": float(pred.median()),
                "z_max": float(z.max()) if bool(torch.isfinite(z).all()) else None,
                "decoded_total_p50": float(decoded_now.sum(1).median()),
                "decoded_nnz_mean": float((decoded_now > 0.5).double().sum(1).mean()),
            })
            if not rollout[-1]["finite"]:
                first_nonfinite = i + 1
                break
    dest = OUT / "samples" / "ours_20newsgroups_s0_poisson_T100_n2_summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint": str(CKPT),
        "training_weights": "uniform over the 11314 training documents, matching randint in train_one",
        "train_library": quantiles(library),
        "prior_x": quantiles(mean_x),
        "prior_y": quantiles(prior_y),
        "initial_a1": quantiles(a1),
        "initial_abs_error_vs_prior_y": quantiles(np.abs(a1 - prior_y)),
        "initial_decoded_total": float(decoded.sum()),
        "prior_decoded_total": float(mean_x.sum()),
        "initial_over_prior_total_ratio": float(decoded.sum() / mean_x.sum()),
        "t100_steps_completed": len(rollout),
        "t100_first_nonfinite_step": first_nonfinite,
        "t100_trace": rollout,
        "note": "T=100 n=2 is a new localization path from this checkpoint. The original T=100 n=512 arrays were not saved.",
    }
    dest.write_text(json.dumps(summary, indent=2))
    return summary


def dentate_identity():
    train_path = DATA / "dentate_gyrus/x_train.npy"
    test_path = DATA / "dentate_gyrus/x_test.npy"
    with h5py.File(DG_H5, "r") as handle:
        n_cells = int(handle["obs"].shape[0])
        obs = handle["obs"]
        obs_keys = sorted(obs.keys()) if isinstance(obs, h5py.Group) else list(obs.dtype.names or [])
        index_name = None
        index_values = None
        for key in ("_index", "index", "cell_id", "barcode"):
            if key in obs_keys:
                index_name = key
                raw = np.asarray(obs[key][:])
                index_values = np.asarray([
                    x.decode() if isinstance(x, bytes) else str(x) for x in raw.tolist()
                ])
                break
    rng = np.random.default_rng(20261125)
    order = rng.permutation(n_cells)
    train_idx = np.sort(order[:2344])
    test_idx = np.sort(order[2344:])
    stored = np.load(train_path, mmap_mode="r")
    identity = {
        "source_h5ad": str(DG_H5),
        "source_h5ad_sha256": sha256_file(DG_H5),
        "x_train_sha256": sha256_file(train_path),
        "x_test_sha256": sha256_file(test_path),
        "x_train_shape": list(stored.shape),
        "split_seed": 20261125,
        "train_idx_sha256": hashlib.sha256(train_idx.astype(np.int64).tobytes()).hexdigest(),
        "test_idx_sha256": hashlib.sha256(test_idx.astype(np.int64).tobytes()).hexdigest(),
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "obs_keys": obs_keys,
        "cell_index_field": index_name,
        "protocol": "spliced_plus_unspliced_random_80_20",
    }
    np.save(OUT / "dentate_train_idx.npy", train_idx)
    np.save(OUT / "dentate_test_idx.npy", test_idx)
    if index_values is not None:
        np.save(OUT / "dentate_train_cell_ids.npy", index_values[train_idx])
        identity["train_cell_ids_saved"] = True
        identity["train_cell_ids_sha256"] = hashlib.sha256("\n".join(index_values[train_idx]).encode()).hexdigest()
    else:
        identity["train_cell_ids_saved"] = False
        identity["cell_id_note"] = "No obs index/cell_id/barcode field. Row indices into the h5ad are the stable IDs."
    (OUT / "dentate_identity.json").write_text(json.dumps(identity, indent=2))
    return identity


def main():
    prior = prior_and_rollout()
    identity = dentate_identity()
    print(json.dumps({
        "train_library_mean": prior["train_library"]["mean"],
        "initial_decoded_total": prior["initial_decoded_total"],
        "prior_decoded_total": prior["prior_decoded_total"],
        "ratio": prior["initial_over_prior_total_ratio"],
        "initial_abs_error_mean": prior["initial_abs_error_vs_prior_y"]["mean"],
        "t100_steps": prior["t100_steps_completed"],
        "t100_first_nonfinite": prior["t100_first_nonfinite_step"],
        "dentate_train_sha": identity["x_train_sha256"],
        "dentate_cell_ids": identity["train_cell_ids_saved"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
