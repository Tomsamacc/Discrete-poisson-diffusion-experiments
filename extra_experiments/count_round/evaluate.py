"""Shared-reference metrics. Bandwidths come from the manifest and are not refit."""

import numpy as np

from count_stability.metrics import evaluate_counts
from count_round.store import write_json


def output_stats(continuous, rounded):
    continuous = np.asarray(continuous, dtype=np.float64)
    rounded = np.asarray(rounded)
    rounded_nnz = (rounded > 0).sum(1)
    return {
        "n": int(rounded.shape[0]),
        "continuous_total_mean": float(continuous.sum(1).mean()),
        "continuous_total_p50": float(np.median(continuous.sum(1))),
        "continuous_nnz_gt_0_mean": float((continuous > 0).sum(1).mean()),
        "continuous_nnz_gt_0p5_mean": float((continuous > 0.5).sum(1).mean()),
        "continuous_nnz_gt_0p5_p50": float(np.median((continuous > 0.5).sum(1))),
        "rounded_total_mean": float(rounded.sum(1).mean()),
        "rounded_total_p50": float(np.median(rounded.sum(1))),
        "rounded_nnz_mean": float(rounded_nnz.mean()),
        "rounded_nnz_p50": float(np.median(rounded_nnz)),
        "coordinate_variance_mean": float(rounded.var(0).mean()) if rounded.shape[0] > 1 else None,
        "duplicate_row_fraction": _duplicate_fraction(rounded),
    }


def _duplicate_fraction(samples):
    array = np.ascontiguousarray(np.asarray(samples))
    if array.shape[0] <= 1:
        return 0.0
    void = array.view(np.dtype((np.void, array.dtype.itemsize * array.shape[1]))).reshape(-1)
    unique = np.unique(void).size
    return float(1.0 - unique / array.shape[0])


def write_eval(directory, continuous, rounded, failed, reference, reference_ids, bandwidth, trace, validity):
    directory.mkdir(parents=True, exist_ok=True)
    continuous = np.asarray(continuous, dtype=np.float64)
    rounded = np.asarray(rounded)
    failed = np.asarray(failed, dtype=bool)
    np.save(directory / "samples_continuous.npy", continuous)
    np.save(directory / "samples_rounded.npy", rounded.astype(np.int64, copy=False))
    np.save(directory / "reference_ids.npy", np.asarray(reference_ids))
    np.save(directory / "failed_paths.npy", failed)
    gammas = {
        "gamma_standardized": bandwidth["gamma_standardized"],
        "gamma_raw": bandwidth["gamma_raw_reference"],
    }
    valid = ~failed
    failure_count = int(failed.sum())
    requested = int(rounded.shape[0])
    qualifies = failure_count == 0
    if qualifies:
        full = evaluate_counts(rounded, reference, gamma_standardized=gammas["gamma_standardized"], gamma_raw=gammas["gamma_raw"])
        full["population"] = "all_requested_paths"
    else:
        full = {
            "population": "all_requested_paths",
            "status": "failed_sampling",
            "note": "Failed paths are not filled in and are not a main-result sample.",
        }
    full["failure_fraction"] = float(failed.mean()) if requested else 1.0
    full["failure_count"] = failure_count
    full["requested_n"] = requested
    if int(valid.sum()) >= 2:
        conditional = evaluate_counts(
            rounded[valid],
            reference,
            gamma_standardized=gammas["gamma_standardized"],
            gamma_raw=gammas["gamma_raw"],
            freeze_reference=True,
        )
        conditional["population"] = "paths_without_numeric_failure"
        conditional["note"] = "Conditioning on success is not the unconditional sampler distribution."
    else:
        conditional = {"population": "paths_without_numeric_failure", "status": "too_few_valid_paths"}
    write_json(directory / "metrics.json", {
        "all_paths": full,
        "valid_paths": conditional,
        "decoder": output_stats(continuous[valid] if int(valid.sum()) else continuous[:0], rounded[valid] if int(valid.sum()) else rounded[:0]),
        "qualifies_for_main_result": qualifies,
        "implementation_id": "audit_fix_v1",
    })
    write_json(directory / "nfe_trace.json", trace)
    write_json(directory / "validity.json", validity)
    write_json(directory / "completed.json", {
        "status": "completed" if qualifies else "failed_sampling",
        "qualifies_for_main_result": qualifies,
        "n": requested,
        "failure_count": failure_count,
        "implementation_id": "audit_fix_v1",
    })
