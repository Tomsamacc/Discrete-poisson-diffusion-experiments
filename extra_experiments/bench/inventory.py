import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bench.common import ROOT, atomic_json, environment_identity, git_identity, sha256_file


DATA_ROOT = Path("/home/tomsama/scratch/itdpdm/datasets")
REF_ROOT = Path("/home/tomsama/scratch/itdpdm/refs")


def asset(path):
    path = Path(path)
    rec = {"path": str(path), "exists": path.is_file()}
    if rec["exists"]:
        rec["bytes"] = path.stat().st_size
        rec["sha256"] = sha256_file(path)
    return rec


def array_digest(x):
    x = np.ascontiguousarray(x)
    return hashlib.sha256(x.tobytes()).hexdigest()


def npz_manifest(path):
    rec = asset(path)
    if not rec["exists"]:
        return rec
    blob = np.load(path)
    arrays = {}
    for key in blob.files:
        x = np.asarray(blob[key])
        item = {
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "sha256": array_digest(x),
        }
        if np.issubdtype(x.dtype, np.number) and x.size:
            item["min"] = float(np.nanmin(x))
            item["max"] = float(np.nanmax(x))
        arrays[key] = item
    rec["arrays"] = arrays
    return rec


def image_rows(x):
    x = np.asarray(x)
    if x.ndim != 4:
        return set()
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest() for row in x}


def split_overlap(split_path, official_path):
    if not Path(split_path).is_file() or not Path(official_path).is_file():
        return None
    split = np.load(split_path)
    official = np.load(official_path)
    test_key = "x_test" if "x_test" in official.files else None
    if test_key is None:
        return {"error": f"official keys {official.files}"}
    test = image_rows(official[test_key])
    out = {"official_test_n": len(test)}
    for key in ("x_train", "x_test"):
        if key in split.files:
            rows = image_rows(split[key])
            out[key + "_n"] = len(rows)
            out[key + "_official_test_overlap"] = len(rows & test)
    return out


def checkpoint(path):
    rec = asset(path)
    if not rec["exists"]:
        return rec
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        state = blob.get("ema") or blob.get("model") or {}
        rec["epoch"] = blob.get("epoch")
        rec["val"] = blob.get("val")
        rec["spec"] = blob.get("spec")
        rec["state_tensors"] = len(state)
        rec["state_parameters"] = int(sum(v.numel() for v in state.values() if torch.is_tensor(v)))
    except Exception as exc:
        rec["load_error"] = f"{type(exc).__name__}:{exc}"
    run = Path(path).parent / "run.json"
    if run.is_file():
        rec["run_json_sha256"] = sha256_file(run)
        rec["run"] = json.loads(run.read_text())
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ROOT / "runs/audited_v1/b0_preflight/inventory.json"))
    args = p.parse_args()
    split = DATA_ROOT / "cifar10/split_80_20.npz"
    official = DATA_ROOT / "cifar10/official_split.npz"
    checkpoints = {
        "cifar_joint": ROOT / "experiments/cifar/free/s0/m23_moment_free/best_ema.pt",
        "cifar_base": ROOT / "experiments/cifar/gmax/lbd100/s0/a0_bounded/best_ema.pt",
        "cifar_tier1_m23": ROOT / "experiments/cifar/tier1/s0/m23_moment/best_ema.pt",
        "cifar_tier1_mix": ROOT / "experiments/cifar/tier1/s0/mix_ratio_b05/best_ema.pt",
        "cifar_focus_c2": ROOT / "experiments/cifar/focus/s0/c2_frozen_m23_rkl/best_ema.pt",
        "cifar_focus_c4": ROOT / "experiments/cifar/focus/s0/c4_frozen_m23_mkl/best_ema.pt",
        "scrna_log1p": ROOT / "experiments/scrna/fetus/pilot200/log1p/best.pt",
        "scrna_z_over_lambda": ROOT / "experiments/scrna/fetus/pilot200/z_over_lambda/best.pt",
    }
    payload = {
        "schema_version": 1,
        "implementation_id": "audited_v1",
        "environment": environment_identity(),
        "git": git_identity(full=True),
        "datasets": {
            "cifar_split": npz_manifest(split),
            "cifar_official": npz_manifest(official),
            "cifar_overlap": split_overlap(split, official),
            "scrna_hdf5": asset(DATA_ROOT / "scrna/filtered_hca_data.hdf5"),
            "scrna_pilot": npz_manifest(ROOT / "experiments/scrna/fetus/pilot200/data.npz"),
        },
        "references": {
            "inception": asset(REF_ROOT / "weights-inception-2015-12-05-6726825d.pth"),
            "cifar_fid": npz_manifest(ROOT / "experiments/cifar/focus/screen/cifar10_train_inception.npz"),
        },
        "checkpoints": {name: checkpoint(path) for name, path in checkpoints.items()},
        "external": {
            "count_fm": str(ROOT.parent / "count-flow-matching"),
            "count_fm_exists": (ROOT.parent / "count-flow-matching").is_dir(),
        },
    }
    atomic_json(args.output, payload)
    print(json.dumps({"output": args.output, "dirty": payload["git"]["dirty"], "cuda": payload["environment"]["cuda"]}, sort_keys=True))


if __name__ == "__main__":
    main()
