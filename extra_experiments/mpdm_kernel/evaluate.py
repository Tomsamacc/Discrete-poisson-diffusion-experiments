"""Same-checkpoint kernel evaluation. Finished files are skipped."""

import json
from pathlib import Path

import numpy as np
import torch

from mpdm_kernel.analytic import sample_mixture
from mpdm_kernel.grids import shifted_log_100_v1
from mpdm_kernel.io import write_json
from mpdm_kernel.metrics import clipped_image_metrics, wasserstein2
from mpdm_kernel.models import ToyMoments
from mpdm_kernel.sample import rollout
from mpdm_kernel.spec import DENOISE_A, KERNELS, RUN


def _stage_checkpoint(root, explicit=None):
    """Use the highest finished moment stage. m3 is not required for Poisson or NB."""
    if explicit is not None:
        path = Path(explicit)
        order = 3
        if path.is_file():
            blob = torch.load(path, map_location="cpu", weights_only=False)
            order = int(blob.get("order", 3 if "m3" in path.name else 2 if "m2" in path.name else 1))
        return path, ("poisson", "nb", "twopois")[: max(order, 1)]
    for order, name in ((3, "checkpoint_m3.pt"), (2, "checkpoint_m2.pt"), (1, "checkpoint_m1.pt"), (1, "checkpoint_mean.pt")):
        path = Path(root) / name
        if path.is_file():
            return path, ("poisson", "nb", "twopois")[:order]
    return None, ()


def _file_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _current_eval(marker, identity):
    if not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text())
    except json.JSONDecodeError:
        return False
    if record.get("implementation_id") != identity["implementation_id"]:
        return False
    if record.get("checkpoint_sha256") != identity["checkpoint_sha256"]:
        return False
    if record.get("manifest_sha256") != identity.get("manifest_sha256"):
        return False
    if not record.get("qualifies_for_main_result") and record.get("status") != "failed_sampling":
        return False
    for name in ("state", "last", "terminal"):
        path = marker.parent / f"{name}.json"
        if not path.is_file() or path.stat().st_size < 20:
            return False
        payload = json.loads(path.read_text())
        if payload.get("checkpoint_sha256") != identity["checkpoint_sha256"]:
            return False
    return True


def _keep_previous_marker(marker):
    if not marker.is_file():
        return
    record = json.loads(marker.read_text())
    if record.get("implementation_id") == "audit_fix_v4":
        return
    legacy = marker.parent.with_name(marker.parent.name + "_legacy_" + str(record.get("implementation_id", "unknown")))
    if not legacy.exists():
        marker.parent.rename(legacy)


def _aggregate_rollouts(summaries):
    out = {"n_rollouts": len(summaries)}
    for key in ("failure_count", "limit", "infeasible", "float_fix", "forward_calls"):
        out[key] = int(sum(int(item.get(key, 0)) for item in summaries))
    for key in ("transition_seconds", "terminal_seconds"):
        out[key] = float(sum(float(item.get(key, 0.0)) for item in summaries))
    errors = [float(item.get("max_abs_mean_error", 0.0)) for item in summaries]
    out["max_abs_mean_error"] = max(errors) if errors else 0.0
    if summaries:
        out["forwards_per_path_state"] = summaries[0].get("forwards_per_path_state")
        out["forwards_per_path_terminal"] = summaries[0].get("forwards_per_path_terminal")
    return out


def _summary_numbers(summary):
    return {key: value for key, value in summary.items() if key != "steps"} | {"steps": summary["steps"]}


def evaluate_toy(adapter, device, clock):
    root = RUN / "toy" / adapter
    reference, _component = sample_mixture(np.random.default_rng(1234), 2048)
    finite = np.random.default_rng(1235).poisson(100.0 * reference) / 100.0
    missing = []
    for seed in (0, 1, 2):
        checkpoint, kernels = _stage_checkpoint(root / f"s{seed}")
        if checkpoint is None:
            missing.append(int(seed))
            write_json(root / f"s{seed}" / "eval_status.json", {
                "status": "blocked",
                "reason": "missing_checkpoint",
                "qualifies_for_main_result": False,
            })
            continue
        model = ToyMoments().to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"])
        model.eval()
        for steps in (16, 32, 64, 128, 256, 512):
            for kind in kernels:
                if clock.stop_now():
                    write_json(root / "eval_status.json", {"status": "deferred_walltime", "qualifies_for_main_result": False})
                    return "deferred_walltime"
                destination = root / f"s{seed}" / "eval_audit_fix_v4" / f"N{steps}" / f"{kind}.json"
                if destination.is_file():
                    previous = json.loads(destination.read_text())
                    if previous.get("implementation_id") == "audit_fix_v4" and previous.get("checkpoint_sha256") == _file_sha256(checkpoint):
                        continue
                generator = torch.Generator(device=device)
                generator.manual_seed(10000 + int(steps) + 100 * int(seed) + {"poisson": 1, "nb": 2, "twopois": 3}[kind])
                readouts, failed, summary = rollout(
                    model, kind, shifted_log_100_v1(steps), 2048, (2,), adapter, generator, device=device
                )
                terminal = readouts["terminal"].detach().cpu().numpy()
                state = readouts["state"].detach().cpu().numpy()
                failed_mask = np.asarray(failed, dtype=bool).reshape(-1)
                finite_rows = np.isfinite(terminal).reshape(terminal.shape[0], -1).all(1) & np.isfinite(state).reshape(state.shape[0], -1).all(1)
                union = failed_mask[: finite_rows.size] | ~finite_rows
                qualifies = bool(union.sum() == 0)
                payload = {
                    "implementation_id": "audit_fix_v4",
                    "checkpoint_sha256": _file_sha256(checkpoint),
                    "requested_n": 2048,
                    "failure_count": int(union.sum()),
                    "failure_fraction": float(union.mean()) if union.size else 1.0,
                    "qualifies_for_main_result": qualifies,
                    "rollout": _summary_numbers(summary),
                    "w2_terminal_vs_prior": None,
                    "w2_state_vs_prior": None,
                    "w2_state_vs_finite_exposure": None,
                }
                if qualifies:
                    payload["w2_terminal_vs_prior"] = wasserstein2(terminal, reference, np.random.default_rng(4), 512)
                    payload["w2_state_vs_prior"] = wasserstein2(state, reference, np.random.default_rng(5), 512)
                    payload["w2_state_vs_finite_exposure"] = wasserstein2(state, finite, np.random.default_rng(6), 512)
                write_json(destination, payload)
                print({"eval_toy": adapter, "seed": seed, "N": steps, "kernel": kind}, flush=True)
    if missing:
        write_json(root / "eval_status.json", {
            "status": "blocked",
            "missing_seeds": missing,
            "reason": "missing_checkpoint",
            "qualifies_for_main_result": False,
        })
        return "blocked"
    write_json(root / "eval_status.json", {"status": "completed", "qualifies_for_main_result": True})
    return "completed"


def evaluate_image(adapter, seed, device, clock, steps=(128,), root=None, checkpoint_path=None, eval_dirname="eval"):
    from mpdm_kernel.models import ImageMoments
    from mpdm_kernel.prepare_brainweb import DATA, load_split

    if not (DATA / "manifest.json").is_file():
        print({"eval_image": "missing_manifest"}, flush=True)
        return "blocked"
    root = DATA.parents[0] / adapter / f"s{seed}" if root is None else Path(root)
    checkpoint, kernels = _stage_checkpoint(root, checkpoint_path)
    if checkpoint is None or not checkpoint.is_file():
        write_json(root / eval_dirname / "blocked.json", {
            "status": "blocked",
            "reason": "missing_checkpoint",
            "checkpoint": str(checkpoint),
            "qualifies_for_main_result": False,
        })
        return "blocked"
    data = load_split(DATA)
    model = ImageMoments(float(data.manifest["train_mean"]), use_checkpoint=True).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"])
    model.eval()
    identity = {
        "implementation_id": "audit_fix_v4",
        "checkpoint_sha256": _file_sha256(checkpoint),
        "manifest_sha256": _file_sha256(DATA / "manifest.json"),
    }
    observations = data.observations
    truth = np.array(data.test)
    for exposure in DENOISE_A:
        observed = observations[f"test_a{int(exposure)}"]
        baseline_path = root / eval_dirname / f"a{int(exposure)}" / "posterior_mean.json"
        if not baseline_path.is_file():
            write_json(baseline_path, _direct_posterior_mean(model, observed, truth, float(exposure), adapter, device))
    for exposure in DENOISE_A:
        observed = observations[f"test_a{int(exposure)}"]
        for number in steps:
            for kind in kernels:
                if clock.stop_now():
                    return "deferred_walltime"
                for readout in ("state", "last", "terminal"):
                    destination = root / eval_dirname / f"a{int(exposure)}" / f"N{number}" / kind / f"{readout}.json"
                    if destination.is_file():
                        continue
                destination_marker = root / eval_dirname / f"a{int(exposure)}" / f"N{number}" / kind / "completed.json"
                if _current_eval(destination_marker, identity):
                    continue
                _keep_previous_marker(destination_marker)
                collected = {name: [] for name in ("state", "last", "terminal")}
                failed_rows = []
                summaries = []
                for image_index in range(observed.shape[0]):
                    for copy_index in range(observed.shape[1]):
                        generator = torch.Generator(device=device)
                        generator.manual_seed(20000 + number + 1000 * image_index + 10 * copy_index + {"poisson": 1, "nb": 2, "twopois": 3}[kind])
                        observation = torch.as_tensor(observed[image_index, copy_index], dtype=torch.float32, device=device).view(1, 1, 256, 256)
                        readouts, failed, summary = rollout(
                            model,
                            kind,
                            shifted_log_100_v1(number),
                            1,
                            (1, 256, 256),
                            adapter,
                            generator,
                            y=observation,
                            exposure=float(exposure),
                            device=device,
                        )
                        failed_rows.append(np.asarray(failed, dtype=bool).reshape(-1))
                        summaries.append(summary)
                        for name in collected:
                            collected[name].append(readouts[name].detach().cpu().numpy())
                aggregate = _aggregate_rollouts(summaries)
                transition = np.concatenate(failed_rows) if failed_rows else np.zeros(0, dtype=bool)
                bundle = np.zeros(transition.shape, dtype=bool)
                readout_ok = True
                for name, pieces in collected.items():
                    estimate = np.concatenate(pieces, axis=0)
                    finite = np.isfinite(estimate).reshape(estimate.shape[0], -1).all(axis=1)
                    if finite.shape != transition.shape:
                        raise RuntimeError(f"readout {name} has {finite.size} rows and the transition mask has {transition.size}")
                    union = np.logical_or(transition, ~finite)
                    bundle = np.logical_or(bundle, union)
                    metrics = clipped_image_metrics(estimate, np.repeat(truth, observed.shape[1], axis=0))
                    metrics["readout_failure_count"] = int((~finite).sum())
                    metrics["transition_failure_count"] = int(transition.sum())
                    metrics["failure_count"] = int(union.sum())
                    metrics["requested_n"] = int(finite.size)
                    metrics["qualifies_for_main_result"] = bool(union.sum() == 0)
                    metrics["checkpoint_sha256"] = identity["checkpoint_sha256"]
                    metrics["rollout"] = aggregate
                    readout_ok = readout_ok and bool(metrics["qualifies_for_main_result"])
                    write_json(root / eval_dirname / f"a{int(exposure)}" / f"N{number}" / kind / f"{name}.json", metrics)
                qualifies = readout_ok and int(bundle.sum()) == 0
                write_json(destination_marker, {
                    "status": "completed" if qualifies else "failed_sampling",
                    "qualifies_for_main_result": qualifies,
                    "failure_count": int(bundle.sum()),
                    "transition_failure_count": int(transition.sum()),
                    "n": int(observed.shape[0] * observed.shape[1]),
                    **identity,
                })
                print({"eval_image": adapter, "seed": seed, "a": exposure, "N": number, "kernel": kind}, flush=True)
    return "completed"


def _direct_posterior_mean(model, observed, truth, exposure, adapter, device):
    """One denoiser call on each stored observation. This is not a rollout sample."""
    estimates = []
    with torch.no_grad():
        for image_index in range(observed.shape[0]):
            for copy_index in range(observed.shape[1]):
                observation = torch.as_tensor(observed[image_index, copy_index], dtype=torch.float32, device=device).view(1, 1, 256, 256)
                gamma = torch.full((1,), float(exposure), device=device)
                mapped = model.moments(observation, gamma, adapter)
                estimates.append(mapped["m1"].detach().cpu().numpy())
    estimate = np.concatenate(estimates, axis=0)
    metrics = clipped_image_metrics(estimate, np.repeat(truth, observed.shape[1], axis=0))
    metrics.update({
        "baseline": "direct_posterior_mean",
        "exposure": float(exposure),
        "same_observation_as_rollout": True,
        "population": "full_requested_observation_set",
    })
    return metrics
