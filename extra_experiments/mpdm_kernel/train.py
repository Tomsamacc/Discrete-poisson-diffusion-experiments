"""Staged moment training. Higher heads do not move the frozen mean."""

import time
from pathlib import Path

import numpy as np
import torch

from mpdm_kernel.analytic import loss_scales, sample_mixture
from mpdm_kernel.data import augment_images, toy_splits
from mpdm_kernel.io import append_jsonl, atomic_torch, read_json, restore_rng, rng_blob, write_json
from mpdm_kernel.models import ImageMoments, ToyMoments, adapt, parameter_report
from mpdm_kernel.spec import (
    ANCHOR_PROBABILITY,
    IMAGE_ACCUMULATION,
    IMAGE_BATCH,
    IMAGE_EPOCHS,
    IMAGE_MICROBATCH,
    IMAGE_PATIENCE_CHECKS,
    IMAGE_VAL_EVERY,
    IMAGE_WARMUP_EPOCHS,
    LOG_GAMMA_RANGE,
    TOY_BATCH,
    TOY_PILOT_UPDATES,
    TOY_UPDATES,
    WEIGHT_NORMALIZER,
)


def _freeze_toy(model, order):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if int(order) == 1:
        for module in (model.time_mlp, model.in_fc, *model.layers, model.heads[0]):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
    else:
        for parameter in model.heads[int(order) - 1].parameters():
            parameter.requires_grad_(True)


def _freeze_image(model, order):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if int(order) == 1:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(True)
        for parameter in model.heads[0].parameters():
            parameter.requires_grad_(True)
        model.train()
    else:
        for parameter in model.heads[int(order) - 1].parameters():
            parameter.requires_grad_(True)
        model.backbone.eval()
        for head_index, head in enumerate(model.heads):
            head.train(head_index == int(order) - 1)


def _optimizer(model):
    return torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )


def _load_stage(directory, model, optimizer, generator, device):
    path = Path(directory) / "checkpoint_last.pt"
    if not path.is_file():
        return 0, None, 0.0
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    optimizer.load_state_dict(blob["optimizer"])
    restore_rng(generator, blob["rng"])
    return int(blob["step"]), blob.get("best"), float(blob.get("elapsed", 0.0))


def _save_stage(directory, model, optimizer, generator, step, best, elapsed, order):
    atomic_torch(Path(directory) / "checkpoint_last.pt", {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": rng_blob(generator),
        "step": int(step),
        "best": best,
        "elapsed": float(elapsed),
        "order": int(order),
    })


def _toy_batch(generator, device):
    anchor = generator.random(TOY_BATCH) < ANCHOR_PROBABILITY
    clean, _component = sample_mixture(generator, TOY_BATCH)
    gamma = np.exp(generator.uniform(LOG_GAMMA_RANGE[0], LOG_GAMMA_RANGE[1], size=TOY_BATCH))
    gamma = np.where(anchor, 0.0, gamma)
    count = np.zeros_like(clean)
    positive = gamma > 0
    count[positive] = generator.poisson(gamma[positive, None] * clean[positive])
    weight = np.where(anchor, 1.0, gamma / WEIGHT_NORMALIZER)
    return (
        torch.as_tensor(clean, dtype=torch.float32, device=device),
        torch.as_tensor(count, dtype=torch.float32, device=device),
        torch.as_tensor(gamma, dtype=torch.float32, device=device),
        torch.as_tensor(weight, dtype=torch.float32, device=device),
    )


def _moment_loss(mapped, clean, weight, order, scales):
    prediction = mapped[f"m{order}"]
    target = clean.double().pow(int(order))
    scale = torch.as_tensor(scales[int(order)], dtype=torch.float64, device=clean.device)
    per_example = ((prediction - target) / scale).square().mean(dim=tuple(range(1, prediction.ndim)))
    return (per_example * weight.double()).mean()


def _toy_val(model, adapter, device, order, scales):
    blob = np.load(toy_splits() / "val.npz")
    total = 0.0
    seen = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, blob["clean"].shape[0], 2048):
            stop = min(blob["clean"].shape[0], start + 2048)
            clean = torch.as_tensor(blob["clean"][start:stop], dtype=torch.float32, device=device)
            count = torch.as_tensor(blob["count"][start:stop], dtype=torch.float32, device=device)
            gamma = torch.as_tensor(blob["gamma"][start:stop], dtype=torch.float32, device=device)
            mapped = model.moments(count, gamma, adapter)
            loss = _moment_loss(mapped, clean, torch.ones(stop - start, device=device), order, scales)
            total += float(loss) * (stop - start)
            seen += stop - start
    return total / max(seen, 1)


def train_toy(adapter, clock, device):
    scales = {order: loss_scales()[order] for order in (1, 2, 3)}
    root = Path(toy_splits()).parents[0] / adapter
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", {
        "adapter": adapter,
        "updates": TOY_UPDATES,
        "pilot_updates": TOY_PILOT_UPDATES,
        "batch": TOY_BATCH,
        "lr": 1e-4,
        "loss": "fixed-scale raw-moment MSE",
        "scales": {str(key): value.tolist() for key, value in scales.items()},
        "weight_normalizer": WEIGHT_NORMALIZER,
        "anchor_probability": ANCHOR_PROBABILITY,
        "early_stop": False,
    })
    package = "completed"
    for order in (1, 2, 3):
        for seed in (0, 1, 2):
            stage = root / f"s{seed}" / f"m{order}"
            published = root / f"s{seed}" / f"checkpoint_m{order}.pt"
            if not clock.allow_new_stage() and not (stage / "checkpoint_last.pt").is_file():
                write_json(stage / "completed.json", {"status": "deferred_walltime", "order": order, "qualifies_for_main_result": False})
                package = "deferred_walltime"
                continue
            status = _train_toy_stage(root, adapter, seed, order, scales, clock, device)
            if status == "failed":
                write_json(root / "package_status.json", {"status": "failed", "order": order, "seed": seed, "qualifies_for_main_result": False})
                return "failed"
            if status not in {"completed", "early_stopped"} or not published.is_file():
                package = "deferred_walltime"
            if order > 1 and not (root / f"s{seed}" / "checkpoint_m1.pt").is_file():
                write_json(root / "package_status.json", {"status": "failed", "reason": "missing_mean_checkpoint", "seed": seed, "qualifies_for_main_result": False})
                return "failed"
    if package != "completed":
        write_json(root / "package_status.json", {"status": "deferred_walltime", "qualifies_for_main_result": False})
        return "deferred_walltime"
    write_json(root / "package_status.json", {"status": "completed", "qualifies_for_main_result": True})
    return "completed"


def _predict_hash(model, adapter, device):
    import hashlib
    blob = np.load(toy_splits() / "val.npz")
    count = torch.as_tensor(blob["count"][:64], dtype=torch.float32, device=device)
    gamma = torch.as_tensor(blob["gamma"][:64], dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        mapped = model.moments(count, gamma, adapter)
    array = mapped["m1"].detach().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(), float(mapped["m1"].abs().mean())


def _train_toy_stage(root, adapter, seed, order, scales, clock, device):
    directory = root / f"s{seed}" / f"m{order}"
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "completed.json"
    if done.is_file() and read_json(done).get("status") in {"completed", "early_stopped"}:
        return read_json(done)["status"]
    torch.manual_seed(int(seed) + 1000 * int(order))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed) + 1000 * int(order))
    generator = np.random.default_rng(int(seed) + 1000 * int(order))
    model = ToyMoments().to(device)
    parent = root / f"s{seed}" / f"checkpoint_m{order - 1}.pt" if order > 1 else None
    if parent is not None:
        if not parent.is_file():
            write_json(directory / "failed.json", {"status": "failed", "reason": "missing_parent"})
            return "failed"
        blob = torch.load(parent, map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
        before, _mean = _predict_hash(model, adapter, device)
        _freeze_toy(model, order)
        after, _mean = _predict_hash(model, adapter, device)
        write_json(directory / "freeze_check.json", {"m1_hash_before": before, "m1_hash_after": after, "match": before == after})
        if before != after:
            write_json(directory / "failed.json", {"status": "failed", "reason": "mean_changed"})
            return "failed"
    else:
        _freeze_toy(model, order)
    optimizer = _optimizer(model)
    step, best, elapsed = _load_stage(directory, model, optimizer, generator, device)
    if step == 0 and order == 1 and seed == 0:
        initial = _toy_val(model, adapter, device, order, scales)
        write_json(directory / "update0.json", {"val": initial})
    started = time.perf_counter()
    model.train()
    while step < TOY_UPDATES:
        if clock.stop_now():
            elapsed += time.perf_counter() - started
            _save_stage(directory, model, optimizer, generator, step, best, elapsed, order)
            write_json(done, {"status": "deferred_walltime", "step": step, "elapsed": elapsed})
            return "deferred_walltime"
        clean, count, gamma, weight = _toy_batch(generator, device)
        model.train()
        mapped = model.moments(count, gamma, adapter)
        loss = _moment_loss(mapped, clean, weight, order, scales)
        if not torch.isfinite(loss):
            write_json(directory / "failed.json", {"status": "failed", "reason": "nonfinite", "step": step})
            return "failed"
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(
            parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        ):
            optimizer.zero_grad(set_to_none=True)
            write_json(directory / "failed.json", {"status": "failed", "reason": "nonfinite_grad", "step": step})
            return "failed"
        optimizer.step()
        corrupted = False
        for parameter in model.parameters():
            if parameter.requires_grad and not bool(torch.isfinite(parameter).all()):
                corrupted = True
            for value in optimizer.state.get(parameter, {}).values():
                if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
                    corrupted = True
        if corrupted:
            optimizer.zero_grad(set_to_none=True)
            write_json(directory / "failed.json", {"status": "failed", "reason": "nonfinite_param", "step": step, "qualifies_for_main_result": False})
            return "failed"
        step += 1
        if step == TOY_PILOT_UPDATES and seed == 0:
            score = _toy_val(model, adapter, device, order, scales)
            initial = read_json(directory / "update0.json")["val"] if order == 1 and (directory / "update0.json").is_file() else score + 1.0
            if order > 1:
                initial = _toy_val_initial_parent(root, adapter, seed, order, scales, device)
            passed = score < initial
            write_json(directory / "pilot_gate.json", {
                "step": step,
                "val": score,
                "reference": initial,
                "passed": passed,
                "action": "recorded_only",
            })
        if step % 1000 == 0:
            score = _toy_val(model, adapter, device, order, scales)
            if not np.isfinite(score):
                write_json(directory / "failed.json", {"status": "failed_validation", "step": step, "val": score})
                return "failed"
            if best is None or score < best:
                best = score
                atomic_torch(directory / "checkpoint_best.pt", {"state_dict": model.state_dict(), "step": step, "val": score})
            append_jsonl(directory / "history.jsonl", {"step": step, "loss": float(loss.detach()), "val": score})
            elapsed += time.perf_counter() - started
            started = time.perf_counter()
            _save_stage(directory, model, optimizer, generator, step, best, elapsed, order)
            print({"toy": adapter, "seed": seed, "order": order, "step": step, "val": score}, flush=True)
    best_path = directory / "checkpoint_best.pt"
    source = best_path if best_path.is_file() else directory / "checkpoint_last.pt"
    blob = torch.load(source, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    payload = {"state_dict": model.state_dict(), "step": step, "val": best, "order": order}
    atomic_torch(root / f"s{seed}" / f"checkpoint_m{order}.pt", payload)
    if int(order) == 1:
        atomic_torch(root / f"s{seed}" / "checkpoint_mean.pt", payload)
    write_json(done, {"status": "completed", "step": step, "val": best, "elapsed": elapsed})
    return "completed"


def _toy_val_initial_parent(root, adapter, seed, order, scales, device):
    model = ToyMoments().to(device)
    blob = torch.load(root / f"s{seed}" / f"checkpoint_m{order - 1}.pt", map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    return _toy_val(model, adapter, device, order, scales)


def train_image(adapter, seed, clock, device, data_root):
    from mpdm_kernel.prepare_brainweb import load_split

    data = load_split(data_root)
    root = data_root.parents[0] / adapter / f"s{seed}"
    root.mkdir(parents=True, exist_ok=True)
    mean = float(data.manifest["train_mean"])
    write_json(root / "config.json", {
        "adapter": adapter,
        "seed": int(seed),
        "epochs": IMAGE_EPOCHS,
        "batch": IMAGE_BATCH,
        "microbatch": IMAGE_MICROBATCH,
        "accumulation": IMAGE_ACCUMULATION,
        "precision": "bf16 autocast, fp32 master, fp64 moment map",
        "train_mean": mean,
        "lr": 1e-4,
    })
    model = ImageMoments(mean, use_checkpoint=True).to(device)
    _memory_pilot(model, data, adapter, device, root)
    model = ImageMoments(mean, use_checkpoint=True).to(device)
    for order in (1, 2, 3):
        status = _train_image_stage(root, model, data, adapter, seed, order, clock, device)
        if status == "failed":
            return "failed"
        if status == "deferred_walltime":
            return status
    write_json(root / "parameter_counts.json", parameter_report(model))
    return "completed"


def _memory_pilot(model, data, adapter, device, root):
    path = root / "memory_pilot.json"
    if path.is_file():
        return
    _freeze_image(model, 1)
    optimizer = _optimizer(model)
    clean = torch.as_tensor(np.array(data.train[: IMAGE_MICROBATCH]), dtype=torch.float32, device=device)
    loss_value = None
    for _ in range(4):
        augmented = augment_images(clean)
        gamma = torch.full((clean.shape[0],), 1.0, device=device)
        count = torch.poisson(gamma.view(-1, 1, 1, 1) * augmented)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            mapped = model.moments(count, gamma, adapter)
        loss = _moment_loss(mapped, augmented, torch.ones(clean.shape[0], device=device), 1, {1: np.ones(1)})
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach())
    from mpdm_kernel.grids import shifted_log_100_v1
    from mpdm_kernel.sample import rollout

    generator = torch.Generator(device=device)
    generator.manual_seed(20261204)
    _readouts, failed, summary = rollout(
        model, "poisson", shifted_log_100_v1(8), 1, (1, 256, 256), adapter, generator, device=device
    )
    finite = bool(np.isfinite(loss_value)) and summary["failure_count"] == 0
    write_json(path, {"loss": loss_value, "finite": finite, "rollout": summary, "peak_bytes": int(torch.cuda.max_memory_allocated())})
    if not finite:
        raise RuntimeError("brainweb memory pilot failed")


def _train_image_stage(root, model, data, adapter, seed, order, clock, device):
    directory = root / f"m{order}"
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "completed.json"
    if done.is_file() and read_json(done).get("status") in {"completed", "early_stopped"}:
        blob = torch.load(root / f"checkpoint_m{order}.pt", map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
        return read_json(done)["status"]
    if order > 1:
        parent = root / f"checkpoint_m{order - 1}.pt"
        blob = torch.load(parent, map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
    _freeze_image(model, order)
    optimizer = _optimizer(model)
    generator = np.random.default_rng(20261204 + int(seed) + 100 * int(order))
    epoch, best, elapsed, stale, examples = _load_image(directory, model, optimizer, generator, device)
    scales = {1: np.ones(1), 2: np.ones(1), 3: np.ones(1)}
    started = time.perf_counter()
    while epoch < IMAGE_EPOCHS:
        if clock.stop_now():
            elapsed += time.perf_counter() - started
            _save_image(directory, model, optimizer, generator, epoch, best, elapsed, stale, examples)
            write_json(done, {"status": "deferred_walltime", "epoch": epoch, "elapsed": elapsed, "examples": examples})
            return "deferred_walltime"
        if epoch == 0 and not clock.allow_new_stage() and not (directory / "checkpoint_last.pt").is_file():
            write_json(done, {"status": "deferred_walltime", "reason": "stage_not_started", "epoch": 0})
            return "deferred_walltime"
        loss_value, seen = _image_epoch(model, data, adapter, order, scales, generator, device)
        epoch += 1
        examples += seen
        if not np.isfinite(loss_value):
            write_json(directory / "failed.json", {"status": "failed", "reason": "nonfinite", "epoch": epoch})
            return "failed"
        if epoch % IMAGE_VAL_EVERY == 0:
            score = _image_val(model, data, adapter, order, scales, device)
            if not np.isfinite(score):
                write_json(directory / "failed.json", {"status": "failed_validation", "epoch": epoch, "val": score})
                return "failed"
            if best is None or score < best:
                best = score
                stale = 0
                atomic_torch(directory / "checkpoint_best.pt", {"state_dict": model.state_dict(), "epoch": epoch, "val": score})
            else:
                stale += 1
            append_jsonl(directory / "history.jsonl", {"epoch": epoch, "loss": loss_value, "val": score, "examples": examples})
            elapsed += time.perf_counter() - started
            started = time.perf_counter()
            _save_image(directory, model, optimizer, generator, epoch, best, elapsed, stale, examples)
            print({"image": adapter, "seed": seed, "order": order, "epoch": epoch, "val": score}, flush=True)
            if epoch >= IMAGE_WARMUP_EPOCHS and stale >= IMAGE_PATIENCE_CHECKS:
                _publish_image(root, directory, model, device, order, epoch, best, elapsed, examples, "early_stopped")
                return "early_stopped"
        elif time.perf_counter() - started > 1800:
            elapsed += time.perf_counter() - started
            started = time.perf_counter()
            _save_image(directory, model, optimizer, generator, epoch, best, elapsed, stale, examples)
    _publish_image(root, directory, model, device, order, epoch, best, elapsed + time.perf_counter() - started, examples, "completed")
    return "completed"


def _image_epoch(model, data, adapter, order, scales, generator, device):
    order_index = generator.permutation(data.train.shape[0])
    total = 0.0
    seen = 0
    _freeze_image(model, order)
    for start in range(0, order_index.shape[0], IMAGE_BATCH):
        chunk = order_index[start : start + IMAGE_BATCH]
        optimizer_loss = []
        micros = [chunk[index : index + IMAGE_MICROBATCH] for index in range(0, chunk.shape[0], IMAGE_MICROBATCH)]
        model.zero_grad(set_to_none=True)
        for micro in micros:
            clean = torch.as_tensor(np.array(data.train[micro]), dtype=torch.float32, device=device)
            clean = augment_images(clean)
            anchor = torch.rand(clean.shape[0], device=device) < ANCHOR_PROBABILITY
            log_gamma = LOG_GAMMA_RANGE[0] + (LOG_GAMMA_RANGE[1] - LOG_GAMMA_RANGE[0]) * torch.rand(clean.shape[0], device=device)
            gamma = torch.where(anchor, torch.zeros_like(log_gamma), log_gamma.exp())
            count = torch.poisson(gamma.view(-1, 1, 1, 1) * clean)
            count = torch.where(anchor.view(-1, 1, 1, 1), torch.zeros_like(count), count)
            weight = torch.where(anchor, torch.ones_like(gamma), gamma / WEIGHT_NORMALIZER)
            if int(order) == 1:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mapped = model.moments(count, gamma, adapter)
            else:
                image_feature, time_feature = adapt(count, gamma, adapter, model.gmin)
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    feature = model.features(image_feature, time_feature)
                mapped = model.moments(count, gamma, adapter, feature=feature.detach())
            loss = _moment_loss(mapped, clean, weight, order, scales) / float(len(micros))
            if not torch.isfinite(loss):
                model.zero_grad(set_to_none=True)
                return float("nan"), seen
            loss.backward()
            optimizer_loss.append(float(loss.detach()) * len(micros))
        if not _optimizer_step(model):
            return float("nan"), seen
        total += float(np.mean(optimizer_loss)) * chunk.shape[0]
        seen += int(chunk.shape[0])
    return total / max(seen, 1), seen


def _optimizer_step(model):
    optimizer = model._active_optimizer
    trainable = [parameter for group in optimizer.param_groups for parameter in group["params"] if parameter.requires_grad]
    for parameter in trainable:
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            optimizer.zero_grad(set_to_none=True)
            return False
    snapshot = {id(parameter): parameter.detach().clone() for parameter in trainable}
    optimizer.step()
    corrupted = False
    for parameter in trainable:
        if not bool(torch.isfinite(parameter).all()):
            corrupted = True
        for value in optimizer.state.get(parameter, {}).values():
            if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
                corrupted = True
    if corrupted:
        with torch.no_grad():
            for parameter in trainable:
                parameter.copy_(snapshot[id(parameter)])
        optimizer.zero_grad(set_to_none=True)
        return False
    optimizer.zero_grad(set_to_none=True)
    return True


def _image_val(model, data, adapter, order, scales, device):
    bank = data.bank
    total = 0.0
    seen = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, bank["index"].shape[0], 4):
            stop = min(bank["index"].shape[0], start + 4)
            clean = torch.as_tensor(np.array(data.val[bank["index"][start:stop]]), dtype=torch.float32, device=device)
            count = torch.as_tensor(bank["count"][start:stop], dtype=torch.float32, device=device)
            gamma = torch.as_tensor(bank["gamma"][start:stop], dtype=torch.float32, device=device)
            mapped = model.moments(count, gamma, adapter)
            loss = _moment_loss(mapped, clean, torch.ones(stop - start, device=device), order, scales)
            total += float(loss) * (stop - start)
            seen += stop - start
    if was_training:
        _freeze_image(model, order)
    return total / max(seen, 1)


def _publish_image(root, directory, model, device, order, epoch, best, elapsed, examples, status):
    if best is None or not np.isfinite(best):
        write_json(directory / "failed.json", {"status": "failed_validation", "epoch": epoch, "val": best})
        raise RuntimeError("refusing to publish a nonfinite image checkpoint")
    source = directory / "checkpoint_best.pt"
    if source.is_file():
        blob = torch.load(source, map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
    payload = {"state_dict": model.state_dict(), "epoch": epoch, "val": best, "order": order}
    atomic_torch(root / f"checkpoint_m{order}.pt", payload)
    if int(order) == 1:
        atomic_torch(root / "checkpoint_mean.pt", payload)
    write_json(directory / "completed.json", {"status": status, "epoch": epoch, "val": best, "elapsed": elapsed, "examples": examples})


def _load_image(directory, model, optimizer, generator, device):
    model._active_optimizer = optimizer
    path = directory / "checkpoint_last.pt"
    if not path.is_file():
        return 0, None, 0.0, 0, 0
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    optimizer.load_state_dict(blob["optimizer"])
    model._active_optimizer = optimizer
    restore_rng(generator, blob["rng"])
    return int(blob["epoch"]), blob.get("best"), float(blob.get("elapsed", 0.0)), int(blob.get("stale", 0)), int(blob.get("examples", 0))


def train_mean_only(clock, device, data_root):
    """Continue seed-0 mean training for the clean-example count used by m2 plus m3."""
    from mpdm_kernel.prepare_brainweb import load_split

    data = load_split(data_root)
    scales = {1: np.ones(1), 2: np.ones(1), 3: np.ones(1)}
    for adapter in ("A", "B"):
        source = Path(data_root).parents[0] / adapter / "s0"
        target_examples = 0
        target_seconds = 0.0
        for order in (2, 3):
            record = read_json(source / f"m{order}" / "completed.json")
            if record.get("status") not in {"completed", "early_stopped"}:
                write_json(Path(data_root).parents[0] / "meanonly" / adapter / "blocked.json", {"status": record.get("status"), "order": order})
                return "blocked"
            target_examples += int(record["examples"])
            target_seconds += float(record["elapsed"])
        root = Path(data_root).parents[0] / "meanonly" / adapter / "s0"
        root.mkdir(parents=True, exist_ok=True)
        examples_path = root / "checkpoint_examples_matched.pt"
        time_path = root / "checkpoint_time_matched.pt"
        done_path = root / "completed.json"
        if done_path.is_file() and examples_path.is_file() and time_path.is_file():
            record = read_json(done_path)
            if record.get("status") in {"completed", "early_stopped"}:
                continue
        model = ImageMoments(float(data.manifest["train_mean"]), use_checkpoint=True).to(device)
        last = root / "checkpoint_last.pt"
        optimizer = _optimizer(model)
        generator = np.random.default_rng(17 if adapter == "A" else 19)
        if last.is_file():
            blob = torch.load(last, map_location=device, weights_only=False)
            model.load_state_dict(blob["state_dict"])
            if "optimizer" in blob:
                optimizer.load_state_dict(blob["optimizer"])
            if "rng" in blob:
                restore_rng(generator, blob["rng"])
            examples = int(blob.get("examples", 0))
            elapsed = float(blob.get("elapsed", 0.0))
            protocol = "resumed Adam and RNG from checkpoint_last.pt"
        else:
            blob = torch.load(source / "checkpoint_mean.pt", map_location=device, weights_only=False)
            model.load_state_dict(blob["state_dict"])
            examples = 0
            elapsed = 0.0
            protocol = "fresh Adam from checkpoint_mean.pt"
        _freeze_image(model, 1)
        model._active_optimizer = optimizer
        started = time.perf_counter()
        while examples < target_examples or elapsed < target_seconds or not examples_path.is_file() or not time_path.is_file():
            if clock.stop_now():
                atomic_torch(last, {
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": rng_blob(generator),
                    "examples": examples,
                    "elapsed": elapsed,
                })
                write_json(done_path, {"status": "deferred_walltime", "examples": examples, "elapsed": elapsed, "target_examples": target_examples, "target_seconds": target_seconds})
                return "deferred_walltime"
            _loss, seen = _image_epoch(model, data, adapter, 1, scales, generator, device)
            if not np.isfinite(_loss):
                write_json(root / "failed.json", {"status": "failed", "reason": "nonfinite", "examples": examples})
                return "failed"
            examples += seen
            elapsed += time.perf_counter() - started
            started = time.perf_counter()
            payload = {"state_dict": model.state_dict(), "examples": examples, "elapsed": elapsed, "protocol": protocol}
            if examples >= target_examples:
                atomic_torch(examples_path, payload)
            if elapsed >= target_seconds:
                atomic_torch(time_path, payload)
            print({"mean_only": adapter, "examples": examples, "target": target_examples, "elapsed": elapsed}, flush=True)
            if examples >= target_examples and elapsed >= target_seconds and examples_path.is_file() and time_path.is_file():
                break
        write_json(done_path, {
            "status": "completed",
            "examples": examples,
            "target_examples": target_examples,
            "target_seconds": target_seconds,
            "elapsed": elapsed,
            "time_matched": time_path.is_file(),
            "examples_matched": examples_path.is_file(),
            "optimizer": protocol,
        })
    return "completed"


def _save_image(directory, model, optimizer, generator, epoch, best, elapsed, stale, examples):
    atomic_torch(directory / "checkpoint_last.pt", {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": rng_blob(generator),
        "epoch": int(epoch),
        "best": best,
        "elapsed": float(elapsed),
        "stale": int(stale),
        "examples": int(examples),
    })
