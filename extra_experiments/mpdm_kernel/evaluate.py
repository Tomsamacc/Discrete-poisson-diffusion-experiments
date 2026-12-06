"""Same-checkpoint kernel evaluation. Finished files are skipped."""

import json

import numpy as np
import torch

from mpdm_kernel.analytic import sample_mixture
from mpdm_kernel.grids import shifted_log_100_v1
from mpdm_kernel.io import write_json
from mpdm_kernel.metrics import clipped_image_metrics, wasserstein2
from mpdm_kernel.models import ToyMoments
from mpdm_kernel.sample import rollout
from mpdm_kernel.spec import DENOISE_A, KERNELS, RUN


def _current_eval(marker):
    if not marker.is_file():
        return False
    record = json.loads(marker.read_text())
    if record.get("implementation_id") != "audit_fix_v3":
        return False
    return all((marker.parent / f"{name}.json").is_file() for name in ("state", "last", "terminal"))


def _keep_previous_marker(marker):
    if not marker.is_file():
        return
    record = json.loads(marker.read_text())
    if record.get("implementation_id") == "audit_fix_v3":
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
    for seed in (0, 1, 2):
        checkpoint = root / f"s{seed}" / "checkpoint_m3.pt"
        if not checkpoint.is_file():
            continue
        model = ToyMoments().to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"])
        model.eval()
        for steps in (16, 32, 64, 128, 256, 512):
            for kind in KERNELS:
                if clock.stop_now():
                    return
                destination = root / f"s{seed}" / "eval" / f"N{steps}" / f"{kind}.json"
                if destination.is_file():
                    continue
                generator = torch.Generator(device=device)
                generator.manual_seed(10000 + int(steps) + 100 * int(seed) + {"poisson": 1, "nb": 2, "twopois": 3}[kind])
                readouts, failed, summary = rollout(
                    model, kind, shifted_log_100_v1(steps), 2048, (2,), adapter, generator, device=device
                )
                terminal = readouts["terminal"].detach().cpu().numpy()
                state = readouts["state"].detach().cpu().numpy()
                write_json(destination, {
                    "w2_terminal_vs_prior": wasserstein2(terminal, reference, np.random.default_rng(4), 512),
                    "w2_state_vs_prior": wasserstein2(state, reference, np.random.default_rng(5), 512),
                    "w2_state_vs_finite_exposure": wasserstein2(state, finite, np.random.default_rng(6), 512),
                    "failure_fraction": float(failed.mean()),
                    "rollout": _summary_numbers(summary),
                    "n": 2048,
                })
                print({"eval_toy": adapter, "seed": seed, "N": steps, "kernel": kind}, flush=True)


def evaluate_image(adapter, seed, device, clock, steps=(128,)):
    from mpdm_kernel.models import ImageMoments
    from mpdm_kernel.prepare_brainweb import DATA, load_split

    if not (DATA / "manifest.json").is_file():
        print({"eval_image": "missing_manifest"}, flush=True)
        return
    root = DATA.parents[0] / adapter / f"s{seed}"
    checkpoint = root / "checkpoint_m3.pt"
    if not checkpoint.is_file():
        return
    data = load_split(DATA)
    model = ImageMoments(float(data.manifest["train_mean"]), use_checkpoint=True).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"])
    model.eval()
    observations = data.observations
    for exposure in DENOISE_A:
        observed = observations[f"test_a{int(exposure)}"]
        truth = np.array(data.test)
        for number in steps:
            for kind in KERNELS:
                if clock.stop_now():
                    return
                for readout in ("state", "last", "terminal"):
                    destination = root / "eval" / f"a{int(exposure)}" / f"N{number}" / kind / f"{readout}.json"
                    if destination.is_file():
                        continue
                destination_marker = root / "eval" / f"a{int(exposure)}" / f"N{number}" / kind / "completed.json"
                if _current_eval(destination_marker):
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
                readout_ok = True
                union_count = int(transition.sum())
                for name, pieces in collected.items():
                    estimate = np.concatenate(pieces, axis=0)
                    finite = np.isfinite(estimate).reshape(estimate.shape[0], -1).all(axis=1)
                    union = np.logical_or(transition[: finite.size], ~finite)
                    metrics = clipped_image_metrics(estimate, np.repeat(truth, observed.shape[1], axis=0))
                    metrics["readout_failure_count"] = int((~finite).sum())
                    metrics["transition_failure_count"] = int(transition.sum())
                    metrics["failure_count"] = int(union.sum())
                    metrics["requested_n"] = int(finite.size)
                    metrics["qualifies_for_main_result"] = bool(union.sum() == 0)
                    metrics["rollout"] = aggregate
                    union_count = int(union.sum())
                    readout_ok = readout_ok and bool(metrics["qualifies_for_main_result"])
                    write_json(root / "eval" / f"a{int(exposure)}" / f"N{number}" / kind / f"{name}.json", metrics)
                qualifies = readout_ok and union_count == 0
                write_json(destination_marker, {
                    "status": "completed" if qualifies else "failed_sampling",
                    "qualifies_for_main_result": qualifies,
                    "failure_count": union_count,
                    "transition_failure_count": int(transition.sum()),
                    "n": int(observed.shape[0] * observed.shape[1]),
                    "implementation_id": "audit_fix_v3",
                })
                print({"eval_image": adapter, "seed": seed, "a": exposure, "N": number, "kernel": kind}, flush=True)
