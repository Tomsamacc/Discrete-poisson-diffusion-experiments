"""Mean and higher-head training with resume, validation, and walltime stops."""

import math
import time
from pathlib import Path

import numpy as np
import torch

from count_round.bregman import mean_bregman, normalized_power
from count_round.model import ProductionMoments, configure_mean, init_gap_head, mapped_moments, raw_gaps
from count_round.plan import (
    BATCH,
    CHECKPOINT_EVERY_SECONDS,
    EARLY_MIN_VALIDATIONS,
    EARLY_PATIENCE,
    EARLY_RELATIVE,
    GAMMA_MAX,
    VAL_EVERY_SECONDS,
    VAL_EVERY_UPDATES,
    WIDTH,
)
from count_round.store import append_jsonl, atomic_torch, restore_rng, rng_blob, write_json


def train_log_c(kind, manifest_log_c1):
    if kind == "log_full_poisson_bregman_c1":
        return np.zeros_like(manifest_log_c1)
    return np.asarray(manifest_log_c1, dtype=np.float64)


def fixed_mse(mean, target, log_c):
    scale = torch.exp(log_c.to(device=mean.device, dtype=torch.float64))
    residual = (mean.double() - target.double()) / scale
    return residual.square().mean()


def mean_objective(model, mean, log_mean, target):
    if model.kind in ("softplus_fixed_mse", "log_decoded_fixed_mse"):
        return fixed_mse(mean, target, model.log_c1)
    prediction = log_mean.to(dtype=torch.float64) - model.log_c1.to(dtype=torch.float64)
    target_u = normalized_power(target, 1, model.log_c1)
    return mean_bregman(prediction, target_u)


def make_batch(model, counts, scale, prior_y, device):
    y = torch.as_tensor(counts, dtype=torch.float32, device=device)
    y = y / torch.as_tensor(scale, dtype=torch.float32, device=device)
    u = torch.rand(y.shape[0], device=device)
    gamma = GAMMA_MAX * u.square().clamp_min(1e-6)
    z = torch.poisson((gamma.unsqueeze(1) * y).clamp_min(0))
    t = (gamma / GAMMA_MAX).clamp(0.0, 1.0)
    target = y
    zero_rows = 0
    if model.kind == "log_full_poisson_bregman_gamma0":
        choose = torch.rand(y.shape[0], device=device) < 0.05
        z = z.clone()
        t = t.clone()
        z[choose] = 0
        t[choose] = 0
        target = y.clone()
        target[choose] = torch.as_tensor(prior_y, dtype=torch.float32, device=device)
        zero_rows = int(choose.sum())
    return z, t, target, zero_rows


def higher_objective(model, z, t, y, order):
    with torch.no_grad():
        features = model.features(z, t)
        raw = model.head1(features)
        mean, log_mean = model.decode_mean(raw)
        frozen_theta2 = model.head2(features) if int(order) >= 2 else None
    theta2 = frozen_theta2 if order == 3 else model.head2(features)
    theta3 = model.head3(features) if int(order) >= 3 else None
    mapped = mapped_moments(model, mean, theta2, theta3, log_mean, order=order)
    if order == 2:
        prediction = mapped["b2"]
        log_c = model.log_c2
    else:
        prediction = mapped["b3"]
        log_c = model.log_c3
    target = normalized_power(y, order, log_c)
    loss = mean_bregman(prediction, target)
    finite_gap = torch.isfinite(mapped["m2"]) & torch.isfinite(mapped["m3"])
    return loss, {
        "fraction_positive_mean": mapped["fraction_positive_mean"],
        "fraction_map_applied": mapped["fraction_map_applied"],
        "fraction_finite_moments": float(finite_gap.detach().float().mean()),
        "mean_m2_gap": float((mapped["m2"] - mean.double().square()).detach().mean()),
    }


def higher_mse(model, z, t, y, order):
    with torch.no_grad():
        features = model.features(z, t)
        raw = model.head1(features)
        mean, log_mean = model.decode_mean(raw)
        frozen_theta2 = model.head2(features) if int(order) >= 2 else None
    theta2 = frozen_theta2 if order == 3 else model.head2(features)
    theta3 = model.head3(features) if int(order) >= 3 else None
    mapped = mapped_moments(model, mean, theta2, theta3, log_mean, order=order)
    moment = mapped["m2"] if order == 2 else mapped["m3"]
    target = y.double().clamp_min(0).pow(int(order))
    log_c = model.log_c2 if order == 2 else model.log_c3
    return fixed_mse(moment, target, log_c), {
        "fraction_positive_mean": mapped["fraction_positive_mean"],
        "objective": "fixed_scale_mse_on_mapped_moment",
    }


def bank_higher_score(model, data, device, order, objective):
    model.eval()
    y_np = data.bank_counts().astype(np.float64) / np.asarray(data.scale, dtype=np.float64)
    y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    z = torch.as_tensor(data.bank_z, dtype=torch.float32, device=device)
    t = (torch.as_tensor(data.bank_gamma, dtype=torch.float32, device=device) / GAMMA_MAX).clamp(0.0, 1.0)
    score_fn = higher_mse if objective == "mse" else higher_objective
    with torch.no_grad():
        loss, note = score_fn(model, z, t, y, order)
    return float(loss), note


def corruption_report(model, data, device, eval_log_c1):
    model.eval()
    y_np = data.bank_counts().astype(np.float64) / np.asarray(data.scale, dtype=np.float64)
    y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    z = torch.as_tensor(data.bank_z, dtype=torch.float32, device=device)
    gamma = torch.as_tensor(data.bank_gamma, dtype=torch.float32, device=device)
    t = (gamma / GAMMA_MAX).clamp(0.0, 1.0)
    log_c = torch.as_tensor(eval_log_c1, dtype=torch.float32, device=device)
    prior = torch.as_tensor(data.prior_y, dtype=torch.float32, device=device)
    with torch.no_grad():
        mean, log_mean = model.predict(z, t)
        model_mse = fixed_mse(mean, y, log_c)
        prior_mse = fixed_mse(prior.expand_as(y), y, log_c)
        b = log_mean.double() - log_c.double()
        model_bregman = mean_bregman(b, normalized_power(y, 1, log_c))
        prior_b = prior.double().clamp_min(1e-30).log() - log_c.double()
        prior_bregman = mean_bregman(prior_b.expand_as(b), normalized_power(y, 1, log_c))
        zero_mean, _ = model.predict(torch.zeros(1, data.dim, device=device), torch.zeros(1, device=device))
    decoded = float((zero_mean.detach().float().cpu().numpy().reshape(-1) * data.scale).sum())
    ratio = decoded / float(data.library)
    error = zero_mean.detach().float().cpu().numpy().reshape(-1) - data.prior_y
    edges = np.asarray(data.meta["bank"]["gamma"]["edges"], dtype=np.float64)
    bins = np.digitize(data.bank_gamma, edges, right=True)
    per_row = ((mean.detach().double() - y.double()) / torch.exp(log_c.double())).square().mean(1).cpu().numpy()
    binned = []
    for index in range(1, len(edges) + 1):
        mask = bins == index
        binned.append({
            "bin": index,
            "count": int(mask.sum()),
            "fixed_mse": None if not bool(mask.any()) else float(per_row[mask].mean()),
        })
    return {
        "fixed_scale_mse": float(model_mse),
        "prior_fixed_scale_mse": float(prior_mse),
        "selection_beats_prior": bool(float(model_mse) < float(prior_mse)),
        "full_poisson_bregman": float(model_bregman),
        "prior_full_poisson_bregman": float(prior_bregman),
        "prior_total_ratio": ratio,
        "decoded_total": decoded,
        "per_word_abs_error_mean": float(np.mean(np.abs(error))),
        "gamma_bins": binned,
        "eval_scale": "manifest RMS c_Y, shared by every mean form",
    }


def _improved(score, best):
    if score is None or not math.isfinite(float(score)):
        return False
    if best is None or not math.isfinite(float(best)):
        return True
    return (best - score) / max(abs(best), 1e-12) > EARLY_RELATIVE


def _status_file(directory, status, extra):
    write_json(directory / "completed.json", {"status": status, **extra})


def train_stage(directory, model, optimizer, data, generator, device, clock, updates, stage, order=None, objective="bregman"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    last_path = directory / "checkpoint_last.pt"
    best_path = directory / "checkpoint_best.pt"
    eval_log_c1 = data.log_c[1]
    step = 0
    best = None
    stall = 0
    nval = 0
    if last_path.is_file():
        blob = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
        optimizer.load_state_dict(blob["optimizer"])
        restore_rng(generator, blob["rng"])
        step = int(blob["step"])
        best = blob.get("best")
        stall = int(blob.get("stall", 0))
        nval = int(blob.get("nval", 0))
        print({"resume": str(directory), "step": step}, flush=True)

    def capture(score, save_best):
        payload = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": rng_blob(generator),
            "step": step,
            "best": best,
            "stall": stall,
            "nval": nval,
            "stage": stage,
            "kind": model.kind,
            "updates_requested": int(updates),
            "score": score,
        }
        atomic_torch(last_path, payload)
        if save_best:
            atomic_torch(best_path, payload)

    validated_at = -1

    def validate(loss_value):
        nonlocal best, stall, nval, validated_at
        if order is None:
            report = corruption_report(model, data, device, eval_log_c1)
            score = float(report["fixed_scale_mse"])
        else:
            score, note = bank_higher_score(model, data, device, order, objective)
            report = {"higher_bank_bregman": score, "moment": note, "fixed_scale_mse": score}
        nval += 1
        validated_at = step
        if not math.isfinite(float(score)):
            write_json(directory / "numerical_event.json", {
                "status": "failed_validation",
                "implementation_id": "audit_fix_v1",
                "update": step,
                "qualifies_for_main_result": False,
            })
            raise FloatingPointError("Nonfinite validation score")
        improved = score is not None and _improved(score, best)
        if improved:
            best = score
            stall = 0
        elif score is not None:
            stall += 1
        report.update({
            "update": step,
            "stage": stage,
            "loss": None if loss_value is None else float(loss_value),
            "selection_score": score,
            "improved": bool(improved),
            "stall": stall,
            "nval": nval,
        })
        append_jsonl(directory / "history.jsonl", report)
        print({
            "stage": stage,
            "update": step,
            "selection": score,
            "prior_ratio": report.get("prior_total_ratio"),
            "beats_prior": report.get("selection_beats_prior"),
        }, flush=True)
        capture(score, improved or not best_path.is_file())
        model.train()
        return nval >= EARLY_MIN_VALIDATIONS and stall >= EARLY_PATIENCE

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    last_val = time.time()
    last_save = time.time()
    if step == 0 and not last_path.is_file():
        validate(None)
    model.train()
    while step < int(updates):
        if clock.stop_now():
            capture(best, False)
            _status_file(directory, "deferred_walltime", {"update": step, "best": best, "samples_seen": step * BATCH})
            return "deferred_walltime"
        choice = generator.integers(0, data.n_train(), size=min(BATCH, data.n_train()))
        counts = data.train_batch(choice)
        z, t, target, _zero_rows = make_batch(model, counts, data.scale, data.prior_y, device)
        if order is None:
            mean, log_mean = model.predict(z, t)
            loss = mean_objective(model, mean, log_mean, target)
            moment_note = None
        else:
            y = torch.as_tensor(counts, dtype=torch.float32, device=device)
            y = y / torch.as_tensor(data.scale, dtype=torch.float32, device=device)
            score_fn = higher_mse if objective == "mse" else higher_objective
            try:
                loss, moment_note = score_fn(model, z, t, y, order)
            except FloatingPointError as exc:
                capture(best, False)
                write_json(directory / "numerical_event.json", {
                    "status": "failed_numerical",
                    "implementation_id": "reliability_v1",
                    "update": step + 1,
                    "exception": str(exc),
                    "qualifies_for_main_result": False,
                })
                return "failed_numerical"
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not all(bool(torch.isfinite(parameter.grad).all()) for parameter in trainable if parameter.grad is not None):
            capture(best, False)
            write_json(directory / "failure.json", {"status": "failed", "reason": "nonfinite_grad", "update": step + 1})
            return "failed"
        optimizer.step()
        step += 1
        now = time.time()
        due = step % VAL_EVERY_UPDATES == 0 or now - last_val >= VAL_EVERY_SECONDS
        if due:
            if validate(loss.detach()):
                _status_file(directory, "early_stopped", {"update": step, "best": best, "stall": stall, "samples_seen": step * BATCH})
                return "early_stopped"
            last_val = time.time()
            last_save = last_val
        elif now - last_save >= CHECKPOINT_EVERY_SECONDS:
            capture(best, False)
            last_save = now
            if moment_note is not None and step % VAL_EVERY_UPDATES == 0:
                append_jsonl(directory / "moment_notes.jsonl", {"update": step, **moment_note})
    if validated_at != step:
        validate(None)
    _status_file(directory, "completed", {"update": step, "best": best, "samples_seen": step * BATCH})
    return "completed"


def new_mean_model(data, kind, device, seed, lr):
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    model = ProductionMoments(data.dim, WIDTH).to(device)
    configure_mean(model, kind, data.prior_y, train_log_c(kind, data.log_c[1]), data.log_c[2], data.log_c[3])
    freeze_module(model.head2)
    freeze_module(model.head3)
    optimizer = torch.optim.Adam(
        [parameter for parameter in list(model.trunk.parameters()) + list(model.head1.parameters()) if parameter.requires_grad],
        lr=float(lr),
    )
    return model, optimizer


def freeze_module(module):
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def load_best(path, model, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    return blob


def unfreeze_module(module):
    for parameter in module.parameters():
        parameter.requires_grad_(True)


def start_higher(model, data, order, device, lr):
    freeze_module(model.trunk)
    freeze_module(model.head1)
    freeze_module(model.head2)
    freeze_module(model.head3)
    log_gap2, log_gap3, report = raw_gaps(data.prior_y, data.moment_y2, data.moment_y3)
    if order == 2:
        unfreeze_module(model.head2)
        report.update(init_gap_head(model.head2, log_gap2, data.log_c[2]))
        trainable = list(model.head2.parameters())
    else:
        unfreeze_module(model.head3)
        report.update(init_gap_head(model.head3, log_gap3, data.log_c[3]))
        trainable = list(model.head3.parameters())
    optimizer = torch.optim.Adam(trainable, lr=float(lr))
    return optimizer, report
