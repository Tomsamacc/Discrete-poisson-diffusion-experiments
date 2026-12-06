"""One GPU worker for one of G01-G10. Stages resume from scratch checkpoints."""

import argparse
import hashlib
import json
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from bench.common import sha256_file
from count_round.clock import Clock
from count_round.countfm import (
    build_network,
    load_external,
    make_optimizer,
    numeric_cap_check,
    poisson_source,
    sample_paths,
    source_only_array,
    train_countfm,
)
from count_round.data import CountSplit
from count_round.evaluate import output_stats, write_eval
from count_round.model import ProductionMoments, configure_mean
from count_round.plan import (
    BATCH,
    EXTENDED_NFE,
    EXTRA_SEEDS,
    G10_KINDS,
    LR_CANDIDATES,
    MAIN_SEEDS,
    OURS,
    PRIMARY_NFE,
    PRIOR_RATIO,
    ROLLOUT_PATHS,
    ROLLOUT_STEPS,
    RUN,
    TASKS,
    countfm_batch,
    screen_updates,
    task_dataset,
    updates_for,
)
from count_round.sample_ours import generate, rollout
from count_round.store import write_json
from count_round.train import corruption_report, load_best, new_mean_model, start_higher, train_log_c, train_stage
from count_stability.metrics import evaluate_counts


CLOCK = Clock()
DONE = {"completed", "early_stopped"}


def _status(directory):
    path = Path(directory) / "completed.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get("status")


def _done(directory):
    return _status(directory) in DONE


def _defer(directory, reason):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "completed.json", {"status": "deferred_walltime", "reason": reason})


def _fail(directory, reason, detail):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "failure.json", {"status": "failed", "reason": reason, "detail": detail})


def _generator(seed):
    return np.random.default_rng(int(seed))


def _screen(task_dir, data, kind, device):
    chosen = task_dir / "chosen_lr.json"
    if chosen.is_file():
        return json.loads(chosen.read_text())
    formal = updates_for(data.name, BATCH)
    budget = screen_updates(formal)
    scores = []
    for lr in LR_CANDIDATES:
        directory = task_dir / "lr_screen" / f"lr_{lr:.0e}"
        if not _done(directory):
            if not CLOCK.allow_new_trial() and not (directory / "checkpoint_last.pt").is_file():
                _defer(directory, "screen_not_started_after_64h")
                return None
            model, optimizer = new_mean_model(data, kind, device, 0, lr)
            status = train_stage(
                directory, model, optimizer, data, _generator(0), device, CLOCK, budget, "mean_lr_screen"
            )
            if status not in DONE:
                return None
        record = json.loads((directory / "completed.json").read_text())
        scores.append({"lr": float(lr), "score": record.get("best"), "status": record.get("status"), "updates": budget})
    if any(item["score"] is None for item in scores):
        return None
    winner = min(scores, key=lambda item: (item["score"], item["lr"]))
    payload = {"lr": winner["lr"], "scores": scores, "rule": "lowest held-out fixed-scale MSE; tie breaks to the smaller lr"}
    write_json(chosen, payload)
    return payload


def _gate(model, data, device, seed, directory):
    numeric = {}
    for steps in ROLLOUT_STEPS:
        result = rollout(model, data.scale, steps, ROLLOUT_PATHS, 20261203 + int(seed) * 100 + int(steps), device)
        numeric[str(steps)] = {
            "validity_failure_fraction": result["validity_failure_fraction"],
            "validity_failure_count": result["validity_failure_count"],
            "forwards_per_path": result["forwards_per_path"],
            "negative_mean_coordinates": result["negative_mean_coordinates"],
            "fallback_coordinates": result["fallback_coordinates"],
            "decoder": output_stats(result["continuous"], result["rounded"]),
        }
    heldout = corruption_report(model, data, device, data.log_c[1])
    passed = bool(
        heldout["selection_beats_prior"]
        and numeric["20"]["validity_failure_fraction"] == 0.0
        and numeric["100"]["validity_failure_fraction"] == 0.0
        and PRIOR_RATIO[0] <= heldout["prior_total_ratio"] <= PRIOR_RATIO[1]
    )
    payload = {
        "passed": passed,
        "heldout": heldout,
        "rollout": numeric,
        "paths": ROLLOUT_PATHS,
        "implementation_id": "audit_fix_v3",
    }
    write_json(directory / "gate.json", payload)
    return passed


def _probe_mean(model, data, device):
    z = torch.zeros(4, data.dim, device=device)
    t = torch.zeros(4, device=device)
    with torch.no_grad():
        mean, _ = model.predict(z, t)
    return mean.detach().cpu()


def _higher(task_dir, data, kind, seed, lr, device, order, parent, objective="bregman"):
    directory = task_dir / f"s{seed}" / f"m{order}" / objective
    if _done(directory):
        return _status(directory)
    if not CLOCK.allow_new_trial() and not (directory / "checkpoint_last.pt").is_file():
        _defer(directory, "higher_head_not_started")
        return "deferred_walltime"
    model, _optimizer = new_mean_model(data, kind, device, seed, lr)
    resuming = (directory / "checkpoint_last.pt").is_file()
    if not resuming:
        load_best(parent, model, device)
        before = _probe_mean(model, data, device)
        optimizer, report = start_higher(model, data, order, device, lr)
        after = _probe_mean(model, data, device)
        report["mean_abs_change_after_head_init"] = float((before - after).abs().max())
        if report["mean_abs_change_after_head_init"] > 1e-5:
            _fail(directory, "mean_changed_when_higher_head_initialized", report)
            return "failed"
        write_json(directory / "head_init.json", report)
    else:
        optimizer, _report = start_higher(model, data, order, device, lr)
    return train_stage(
        directory,
        model,
        optimizer,
        data,
        _generator(seed + 100 * order),
        device,
        CLOCK,
        updates_for(data.name, BATCH),
        f"m{order}_{objective}",
        order=order,
        objective=objective,
    )


def _eval_ours(model, data, directory, seed, nfes, device, kernels=("poisson", "nb", "twopois")):
    reference = data.reference_counts()
    for nfe in nfes:
        for kernel in kernels:
            dest = Path(directory) / kernel / f"nfe{nfe}"
            if _done(dest):
                continue
            if CLOCK.stop_now():
                _defer(dest, "evaluation_stopped_before_70h")
                return
            started = time.perf_counter()
            result = generate(
                model,
                data.scale,
                2048,
                nfe,
                kernel,
                10000 + int(seed) + int(nfe),
                device,
            )
            result["sample_seconds"] = time.perf_counter() - started
            write_eval(
                dest,
                result["continuous"],
                np.rint(result["rounded"]).astype(np.int32),
                result["failed"],
                reference,
                data.reference_ids,
                data.meta["bandwidth"],
                {key: value for key, value in result.items() if key not in ("continuous", "rounded", "failed")},
                {
                    "failure_count": int(np.sum(result["failed"])),
                    "failure_fraction": float(np.mean(result["failed"])),
                    "definition": "nonfinite mean, negative Poisson draw, decreasing state, or nonfinite state",
                },
            )


def _load_mean(data, kind, seed, lr, checkpoint, device):
    model, _optimizer = new_mean_model(data, kind, device, seed, lr)
    load_best(checkpoint, model, device)
    model.eval()
    return model


def run_ours(task, kind, device, reserve=True, higher=True):
    dataset = "20newsgroups" if str(task).startswith("G10") else task_dataset(task)
    data = CountSplit(dataset)
    task_dir = RUN / task
    task_dir.mkdir(parents=True, exist_ok=True)
    chosen = _screen(task_dir, data, kind, device)
    failed = False
    if chosen is None:
        _fail(task_dir, "screen_failed", "learning-rate screen did not produce a finite winner")
        return "failed"
    lr = float(chosen["lr"])
    formal = updates_for(data.name, BATCH)
    for seed in MAIN_SEEDS:
        directory = task_dir / f"s{seed}" / "mean"
        if not _done(directory):
            if not CLOCK.allow_new_trial() and not (directory / "checkpoint_last.pt").is_file():
                _defer(directory, "formal_mean_not_started")
                continue
            model, optimizer = new_mean_model(data, kind, device, seed, lr)
            status = train_stage(directory, model, optimizer, data, _generator(seed), device, CLOCK, formal, "mean")
            if status not in DONE:
                failed = status in {"failed", "failed_numerical"} or failed
                continue
        best = directory / "checkpoint_best.pt"
        if not higher:
            continue
        model = _load_mean(data, kind, seed, lr, best, device)
        gate_path = directory / "gate.json"
        gate_record = json.loads(gate_path.read_text()) if gate_path.is_file() else {}
        if gate_record.get("implementation_id") != "audit_fix_v3":
            if CLOCK.stop_now():
                _defer(directory / "gate", "gate_not_run")
                continue
            passed = _gate(model, data, device, seed, directory)
        else:
            passed = bool(gate_record["passed"])
        if not passed:
            continue
        parent = best
        for order in (2, 3):
            status = _higher(task_dir, data, kind, seed, lr, device, order, parent, "bregman")
            parent = task_dir / f"s{seed}" / f"m{order}" / "bregman" / "checkpoint_best.pt"
            if status not in DONE:
                failed = status in {"failed", "failed_numerical"} or failed
                parent = None
                break
        if parent is not None and parent.is_file():
            final = _load_mean(data, kind, seed, lr, parent, device)
            _eval_ours(final, data, task_dir / f"s{seed}" / "eval", seed, PRIMARY_NFE, device)
    if reserve and higher and CLOCK.allow_new_trial() and all(_done(task_dir / f"s{seed}" / "mean") for seed in MAIN_SEEDS):
        for seed in EXTRA_SEEDS:
            if not CLOCK.allow_new_trial():
                break
            directory = task_dir / f"s{seed}" / "mean"
            if _done(directory):
                continue
            model, optimizer = new_mean_model(data, kind, device, seed, lr)
            train_stage(directory, model, optimizer, data, _generator(seed), device, CLOCK, formal, "mean")
        for seed in MAIN_SEEDS:
            if not CLOCK.allow_new_trial():
                break
            parent = task_dir / f"s{seed}" / "mean" / "checkpoint_best.pt"
            if not parent.is_file():
                continue
            second = _higher(task_dir, data, kind, seed, lr, device, 2, parent, "mse")
            third_parent = task_dir / f"s{seed}" / "m2" / "mse" / "checkpoint_best.pt"
            if second in DONE and third_parent.is_file() and CLOCK.allow_new_trial():
                _higher(task_dir, data, kind, seed, lr, device, 3, third_parent, "mse")
    if higher:
        _extended_m3(task_dir, data, kind, lr, device)
    if failed:
        return "failed"
    if not higher:
        mean_status = [_status(task_dir / f"s{seed}" / "mean") for seed in MAIN_SEEDS]
        if any(status in {"failed", "failed_numerical"} for status in mean_status):
            return "failed"
        if any(status not in DONE for status in mean_status):
            return "deferred_walltime"
        return "completed"
    deferred = False
    rejected = False
    for seed in MAIN_SEEDS:
        mean_state = _status(task_dir / f"s{seed}" / "mean")
        if mean_state in {"failed", "failed_numerical"}:
            return "failed"
        if mean_state not in DONE:
            deferred = True
            continue
        gate_path = task_dir / f"s{seed}" / "mean" / "gate.json"
        if not gate_path.is_file() or json.loads(gate_path.read_text()).get("implementation_id") != "audit_fix_v3":
            deferred = True
            continue
        if not json.loads(gate_path.read_text()).get("passed"):
            rejected = True
            continue
        for order in (2, 3):
            stage = _status(task_dir / f"s{seed}" / f"m{order}" / "bregman")
            if stage in {"failed", "failed_numerical"}:
                return "failed"
            if stage not in DONE:
                deferred = True
    if deferred:
        return "deferred_walltime"
    if rejected:
        return "gate_rejected"
    return "completed"


def _save_count_samples(directory, samples, source, reference, reference_ids, bandwidth, trace, nfe):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(samples, dtype=np.int32)
    source = np.asarray(source, dtype=np.int32)
    np.save(directory / "samples.npy", samples)
    np.save(directory / "source.npy", source)
    np.save(directory / "reference_ids.npy", reference_ids)
    floor = np.maximum(source - int(nfe), 0)
    upper = source + int(nfe)
    within = np.logical_and(samples >= floor, samples <= upper).all(1)
    metrics = evaluate_counts(
        samples,
        reference,
        gamma_standardized=bandwidth["gamma_standardized"],
        gamma_raw=bandwidth["gamma_raw_reference"],
    )
    write_json(directory / "metrics.json", metrics)
    write_json(directory / "nfe_trace.json", trace)
    write_json(directory / "validity.json", {
        "fraction_within_unit_jump_box": float(within.mean()),
        "negative_fraction": float((samples < 0).mean()),
        "noninteger_fraction": float((samples != np.rint(samples)).mean()),
        "generated_total_mean": float(samples.sum(1).mean()),
        "generated_nnz_mean": float((samples > 0).sum(1).mean()),
        "source_total_mean": float(source.sum(1).mean()),
        "source_nnz_mean": float((source > 0).sum(1).mean()),
        "generated_max": int(samples.max()),
        "generated_p99": float(np.quantile(samples, 0.99)),
    })
    write_json(directory / "completed.json", {"status": "completed", "n": int(samples.shape[0]), "nfe": int(nfe)})


def _source_only(data, mode, directory, device):
    if _done(directory):
        return
    n = 2048
    if mode == "poisson_1":
        source = poisson_source(mode, None, n, data.dim, device, 20261203).cpu().numpy()
    else:
        source = source_only_array(data.mean_x, n, 20261203)
    _save_count_samples(
        directory,
        source,
        source,
        data.reference_counts(),
        data.reference_ids,
        data.meta["bandwidth"],
        {"method": "source_only", "source_mode": mode, "network": False, "nfe": 0},
        0,
    )


def _countfm_eval(net, data, mode, directory, seed, nfes, device, batch, extra=None):
    for nfe in nfes:
        dest = Path(directory) / f"nfe{nfe}"
        if _done(dest):
            continue
        if CLOCK.stop_now():
            _defer(dest, "countfm_eval_stopped")
            return
        source = poisson_source(mode, data.mean_x, 2048, data.dim, device, 10000 + int(seed) + int(nfe))
        started = time.perf_counter()
        samples, trace = sample_paths(net, source, nfe, device, batch=batch, seed=20000 + int(seed) + int(nfe))
        trace["sample_seconds"] = time.perf_counter() - started
        trace["source_mode"] = mode
        trace["source_total_mean"] = float(source.sum(1).mean())
        if extra:
            trace.update(extra)
        print({
            "sample": mode,
            "nfe": int(nfe),
            "source_total_mean": trace["source_total_mean"],
            "terminal_total_mean": float(samples.sum(1).mean()),
            "forward_calls": trace["forward_calls"],
            "sample_seconds": trace["sample_seconds"],
        }, flush=True)
        _save_count_samples(
            dest,
            samples.numpy(),
            source.cpu().numpy(),
            data.reference_counts(),
            data.reference_ids,
            data.meta["bandwidth"],
            trace,
            nfe,
        )


def run_countfm(task, dataset, mode, log_cap, legacy, device):
    data = CountSplit(dataset)
    task_dir = RUN / task
    task_dir.mkdir(parents=True, exist_ok=True)
    _source_only(data, mode, task_dir / "source_only", device)
    if legacy:
        for seed in MAIN_SEEDS:
            for nfe in PRIMARY_NFE:
                dest = task_dir / "legacy_reeval" / f"s{seed}" / f"nfe{nfe}"
                if _done(dest):
                    continue
                if not CLOCK.allow_new_trial():
                    _defer(dest, "legacy_reeval_not_started")
                    continue
                net, spec, _blob = load_external(dataset, seed, data.dim, device)
                write_json(dest / "network.json", spec)
                source = poisson_source("poisson_1", None, 2048, data.dim, device, 10000 + seed + nfe)
                samples, trace = sample_paths(net, source, nfe, device, batch=8, seed=20000 + seed + nfe)
                trace["row"] = "legacy-corrected"
                trace["log_cap"] = 12.0
                _save_count_samples(dest, samples.numpy(), source.cpu().numpy(), data.reference_counts(), data.reference_ids, data.meta["bandwidth"], trace, nfe)
    if dataset != "20newsgroups":
        check_path = task_dir / "cap50_check" / "cap_check.json"
        if check_path.is_file():
            report = json.loads(check_path.read_text())
        else:
            report = numeric_cap_check(data, device)
            write_json(check_path, report)
        if not report.get("finite", False):
            write_json(task_dir / "blocked.json", {"status": "blocked", "reason": "cap50_numeric_check_failed"})
            return "blocked"
    batch = countfm_batch(dataset)
    formal_updates = updates_for(dataset, batch)
    cap = 12.0 if dataset == "20newsgroups" else float(log_cap)
    for seed in MAIN_SEEDS:
        directory = task_dir / "formal" / f"s{seed}"
        if not _done(directory):
            if not CLOCK.allow_new_trial() and not (directory / "checkpoint_last.pt").is_file():
                _defer(directory, "formal_countfm_not_started")
                continue
            net, spec = build_network(dataset, data.dim, device, cap)
            write_json(directory / "config.json", {**spec, "batch": batch, "updates": formal_updates, "source_mode": mode, "parameters": int(sum(p.numel() for p in net.parameters()))})
            optimizer = make_optimizer(net, spec)
            status = train_countfm(directory, net, optimizer, data, _generator(seed), device, CLOCK, formal_updates, mode, batch)
            if status not in DONE:
                continue
        net, spec = build_network(dataset, data.dim, device, cap)
        blob = torch.load(directory / "checkpoint_best.pt", map_location=device, weights_only=False)
        net.load_state_dict(blob["state_dict"])
        _countfm_eval(net, data, mode, directory / "eval", seed, PRIMARY_NFE, device, 8 if dataset != "20newsgroups" else 32)
    if CLOCK.allow_new_trial() and all(_done(task_dir / "formal" / f"s{seed}") for seed in MAIN_SEEDS):
        for seed in EXTRA_SEEDS:
            if not CLOCK.allow_new_trial():
                break
            directory = task_dir / "formal" / f"s{seed}"
            if not _done(directory):
                net, spec = build_network(dataset, data.dim, device, cap)
                optimizer = make_optimizer(net, spec)
                status = train_countfm(directory, net, optimizer, data, _generator(seed), device, CLOCK, formal_updates, mode, batch)
                if status not in DONE:
                    continue
            if not (directory / "checkpoint_best.pt").is_file():
                continue
            net, spec = build_network(dataset, data.dim, device, cap)
            blob = torch.load(directory / "checkpoint_best.pt", map_location=device, weights_only=False)
            net.load_state_dict(blob["state_dict"])
            _countfm_eval(net, data, mode, directory / "eval", seed, PRIMARY_NFE, device, 8 if dataset != "20newsgroups" else 32)
    extended_countfm(task, dataset, mode, cap, device)
    return "completed"


def _extended_m3(task_dir, data, kind, lr, device):
    for seed in MAIN_SEEDS:
        checkpoint = task_dir / f"s{seed}" / "m3" / "bregman" / "checkpoint_best.pt"
        if not checkpoint.is_file():
            continue
        if CLOCK.stop_now():
            _defer(task_dir / f"s{seed}" / "eval_extended", "extended_nfe_stopped")
            return
        model = _load_mean(data, kind, seed, lr, checkpoint, device)
        _eval_ours(model, data, task_dir / f"s{seed}" / "eval_extended", seed, EXTENDED_NFE, device)


def extended_countfm(task, dataset, mode, log_cap, device, seeds=(0, 1, 2, 3, 4), root=None):
    """Sample 128/512/1024 from finished Count-FM checkpoints. Does not train."""
    data = CountSplit(dataset)
    cap = 12.0 if dataset == "20newsgroups" else float(log_cap)
    base = Path(root) if root is not None else RUN / task / "formal"
    batch = 32 if dataset == "20newsgroups" else 8
    lam = np.ascontiguousarray(data.mean_x, dtype=np.float64)
    record = {
        "sha256": hashlib.sha256(lam.tobytes()).hexdigest(),
        "dim": int(lam.shape[0]),
        "sum": float(lam.sum()),
        "used_as_poisson_source": mode == "poisson_train_word_mean",
        "source_mode": mode,
        "log_cap": cap,
        "nfe": list(EXTENDED_NFE),
        "n": 2048,
    }
    base.mkdir(parents=True, exist_ok=True)
    write_json(base / "lambda_train_mean.json", record)
    for seed in seeds:
        directory = base / f"s{seed}"
        checkpoint = directory / "checkpoint_best.pt"
        if not checkpoint.is_file():
            continue
        if CLOCK.stop_now():
            _defer(directory / "eval_extended", "extended_nfe_stopped")
            return
        net, _spec = build_network(dataset, data.dim, device, cap)
        blob = torch.load(checkpoint, map_location=device, weights_only=False)
        saved_cap = blob.get("log_cap")
        if saved_cap is not None and abs(float(saved_cap) - cap) > 1e-6:
            raise RuntimeError(f"{checkpoint} was trained at log_cap {saved_cap}, not {cap}")
        net.load_state_dict(blob["state_dict"])
        _countfm_eval(
            net,
            data,
            mode,
            directory / "eval_extended",
            seed,
            EXTENDED_NFE,
            device,
            batch,
            extra={
                "curve": "extended",
                "log_cap": cap,
                "seed_role": "declared_extended" if int(seed) == 0 else "additional_finished_seed",
                "lambda_sha256": record["sha256"],
                "loaded_step": int(blob.get("step", -1)),
            },
        )


def run_g10(device):
    from count_stability.mean_pilot import MeanModel
    from count_round.plan import PILOT

    data = CountSplit("20newsgroups")
    task_dir = RUN / "G10"
    task_dir.mkdir(parents=True, exist_ok=True)
    transfer = []
    for kind in ("mse_fixed", "log_sp"):
        blob = torch.load(PILOT / kind / "checkpoint.pt", map_location="cpu", weights_only=False)
        old = MeanModel(data.dim, 128, "mse_fixed" if kind == "mse_fixed" else "log_sp", blob["prior_y"], blob["log_c1"])
        old.load_state_dict(blob["state_dict"])
        mapped_kind = "softplus_fixed_mse" if kind == "mse_fixed" else "log_full_poisson_bregman"
        new = ProductionMoments(data.dim, 128)
        configure_mean(new, mapped_kind, data.prior_y, train_log_c(mapped_kind, data.log_c[1]), data.log_c[2], data.log_c[3])
        state = new.state_dict()
        donor = blob["state_dict"]
        for source, target in (
            ("body.net.0.weight", "trunk.0.weight"),
            ("body.net.0.bias", "trunk.0.bias"),
            ("body.net.2.weight", "trunk.2.weight"),
            ("body.net.2.bias", "trunk.2.bias"),
            ("body.net.4.weight", "trunk.4.weight"),
            ("body.net.4.bias", "trunk.4.bias"),
            ("body.net.6.weight", "head1.weight"),
            ("body.net.6.bias", "head1.bias"),
            ("log_c1", "log_c1"),
        ):
            state[target].copy_(donor[source])
        new.load_state_dict(state)
        z = torch.zeros(2, data.dim)
        t = torch.zeros(2)
        with torch.no_grad():
            old_mean, _ = old.predict(z, t)
            new_mean, _ = new.predict(z, t)
        transfer.append({
            "pilot_kind": kind,
            "max_abs_mean_difference": float((old_mean - new_mean).abs().max()),
            "formal_result": "diagnostic only; formal runs restart on the new split",
        })
    write_json(task_dir / "pilot_transfer.json", {"comparisons": transfer})
    for kind in G10_KINDS:
        status = run_ours(f"G10/{kind}", kind, device, reserve=False, higher=False)
        if status in {"failed", "failed_numerical", "blocked"}:
            return status
        parent = RUN / "G10" / kind
        for seed in MAIN_SEEDS:
            best = parent / f"s{seed}" / "mean" / "checkpoint_best.pt"
            if not best.is_file() or CLOCK.stop_now():
                continue
            chosen = parent / "chosen_lr.json"
            lr = float(json.loads(chosen.read_text())["lr"]) if chosen.is_file() else 1e-4
            model = _load_mean(data, kind, seed, lr, best, device)
            _eval_ours(model, data, parent / f"s{seed}" / "decoder", seed, PRIMARY_NFE, device, kernels=("poisson",))
        for seed in MAIN_SEEDS:
            best = parent / f"s{seed}" / "mean" / "checkpoint_best.pt"
            if not best.is_file() or CLOCK.stop_now():
                continue
            chosen = parent / "chosen_lr.json"
            lr = float(json.loads(chosen.read_text())["lr"]) if chosen.is_file() else 1e-4
            model = _load_mean(data, kind, seed, lr, best, device)
            _eval_ours(model, data, parent / f"s{seed}" / "decoder_extended", seed, EXTENDED_NFE, device, kernels=("poisson",))
    return "completed"


def _identity(task):
    root = Path(__file__).resolve().parent
    files = []
    for path in sorted(root.glob("*.py")):
        files.append({"path": str(path), "sha256": sha256_file(path)})
    metrics = root.parent / "count_stability/metrics.py"
    files.append({"path": str(metrics), "sha256": sha256_file(metrics)})
    write_json(RUN / task.split("/")[0] / "run_identity.json", {"task": task, "files": files})


def _summary(task):
    root = RUN / task.split("/")[0]
    rows = []
    for path in sorted(root.rglob("completed.json")):
        rows.append({"path": str(path.parent.relative_to(root)), "status": json.loads(path.read_text()).get("status")})
    for path in sorted(root.rglob("failure.json")):
        rows.append({"path": str(path.parent.relative_to(root)), "status": "failed"})
    write_json(root / "summary.json", {
        "task": task,
        "hours": CLOCK.hours(),
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "records": rows,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    task = TASKS[int(args.index)]
    signal.signal(signal.SIGUSR1, lambda *_args: CLOCK.request_stop("usr1"))
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    _identity(task)
    print({"task": task, "device": torch.cuda.get_device_name(0)}, flush=True)
    outcome = "completed"
    try:
        if task in OURS:
            outcome = run_ours(task, OURS[task][1], device, reserve=True)
        elif task == "G07":
            outcome = run_countfm(task, "20newsgroups", "poisson_train_word_mean", 12.0, False, device)
        elif task == "G08":
            outcome = run_countfm(task, "dentate_gyrus", "poisson_1", 50.0, True, device)
        elif task == "G09":
            outcome = run_countfm(task, "onek1k", "poisson_1", 50.0, True, device)
        elif task == "G10":
            outcome = run_g10(device)
        else:
            raise KeyError(task)
    except Exception:
        write_json(RUN / task.split("/")[0] / "failure.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise
    finally:
        _summary(task)
    if outcome in {"failed", "failed_numerical", "blocked"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
