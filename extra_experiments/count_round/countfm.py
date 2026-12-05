"""Count-FM training and Poisson-source sampling. The integer bridge is unchanged."""

import json
from pathlib import Path

import numpy as np
import torch

from bench.count2d_matched import install_ot_stub
from count_round.matrices import take_rows
from count_round.plan import BATCH, GAMMA_MAX
from count_round.store import append_jsonl, atomic_torch, restore_rng, rng_blob, write_json


def _imports():
    install_ot_stub()
    from count_fm.bridge import model_forward, model_loss, sample_rt, sample_xt
    from count_fm.coupling import _soft_ot_pair_batch
    from count_fm.models import MLP, MLP_rate, ChunkedAdaLNTransformer, ChunkedAdaLNTransformer_rate

    return {
        "model_forward": model_forward,
        "model_loss": model_loss,
        "sample_rt": sample_rt,
        "sample_xt": sample_xt,
        "pair": _soft_ot_pair_batch,
        "MLP": MLP,
        "MLP_rate": MLP_rate,
        "Transformer": ChunkedAdaLNTransformer,
        "TransformerRate": ChunkedAdaLNTransformer_rate,
    }


def build_network(dataset, dim, device, log_cap):
    parts = _imports()
    if dataset == "20newsgroups":
        net = parts["MLP_rate"](
            parts["MLP"](dim=int(dim), out_dim=2 * int(dim), w=256, time_varying=True),
            log_cap=12.0,
        ).to(device)
        return net, {"backbone": "official_mlp_w256", "log_cap": 12.0, "optimizer": "Adam", "lr": 1e-4, "weight_decay": 0.0}
    base = parts["Transformer"](
        dim=int(dim),
        out_dim=2 * int(dim),
        time_varying=True,
        d_model=256,
        depth=8,
        n_heads=8,
        chunk_size=128,
    ).to(device)
    net = parts["TransformerRate"](base, log_cap=float(log_cap)).to(device)
    return net, {
        "backbone": "chunked_adaln_d256_depth8",
        "log_cap": float(log_cap),
        "optimizer": "AdamW",
        "lr": 1e-4,
        "weight_decay": 0.0,
        "native_experiment_default_log_cap": 50.0,
        "class_default_log_cap": 12.0,
    }


def make_optimizer(net, spec):
    if spec["optimizer"] == "AdamW":
        return torch.optim.AdamW(net.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    return torch.optim.Adam(net.parameters(), lr=spec["lr"])


def native_step(net, x1, source_mode, lam, parts, eps_t=1e-4, eps_log=1e-8):
    if source_mode == "poisson_train_word_mean":
        x0 = torch.poisson(lam.expand_as(x1))
    elif source_mode == "poisson_1":
        x0 = torch.poisson(torch.ones_like(x1))
    else:
        raise ValueError(source_mode)
    x0, x1 = parts["pair"](x0, x1, ot_cost="none", ot_eps=eps_log, out_size=x1.shape[0])
    t = torch.rand(x1.shape[0], 1, device=x1.device) * (1.0 - eps_t)
    xt = parts["sample_xt"](x0, x1, t)
    rates_star, idx_0 = parts["sample_rt"](xt, x1, t, eps_t)
    rates = parts["model_forward"](torch.cat([xt, t], dim=1), False, net, x1.shape[1], idx_0)
    loss = parts["model_loss"]("poisson", rates, rates_star, eps_log)
    zero_state = xt <= 0
    death = rates[:, x1.shape[1]:]
    death_at_zero = death[zero_state] if bool(zero_state.any()) else death.new_zeros(1)
    return loss, {
        "source_total_mean": float(x0.sum(1).mean()),
        "death_abs_max_where_state_is_zero": float(death_at_zero.abs().max()),
    }


def train_countfm(directory, net, optimizer, data, generator, device, clock, updates, source_mode, batch):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    parts = _imports()
    lam = torch.as_tensor(data.mean_x, dtype=torch.float32, device=device)
    last_path = directory / "checkpoint_last.pt"
    step = 0
    if last_path.is_file():
        blob = torch.load(last_path, map_location=device, weights_only=False)
        net.load_state_dict(blob["state_dict"])
        optimizer.load_state_dict(blob["optimizer"])
        restore_rng(generator, blob["rng"])
        step = int(blob["step"])
    while step < int(updates):
        if clock.stop_now():
            _save(last_path, net, optimizer, generator, step, source_mode)
            write_json(directory / "completed.json", {"status": "deferred_walltime", "update": step, "samples_seen": step * batch})
            return "deferred_walltime"
        choice = generator.integers(0, data.n_train(), size=min(int(batch), data.n_train()))
        x1 = torch.as_tensor(data.train_batch(choice), dtype=torch.float32, device=device)
        net.train()
        loss, note = native_step(net, x1, source_mode, lam, parts)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not all(bool(torch.isfinite(parameter.grad).all()) for parameter in net.parameters() if parameter.grad is not None):
            _save(last_path, net, optimizer, generator, step, source_mode)
            write_json(directory / "failure.json", {"status": "failed", "reason": "nonfinite_grad", "update": step + 1})
            return "failed"
        optimizer.step()
        step += 1
        if step == 1 or step % 1000 == 0:
            row = {"update": step, "loss": float(loss.detach()), **note, "source_mode": source_mode}
            append_jsonl(directory / "history.jsonl", row)
            print(row, flush=True)
            _save(last_path, net, optimizer, generator, step, source_mode)
    _save(directory / "checkpoint_best.pt", net, optimizer, generator, step, source_mode)
    write_json(directory / "completed.json", {"status": "completed", "update": step, "samples_seen": step * batch, "source_mode": source_mode})
    return "completed"


def _save(path, net, optimizer, generator, step, source_mode):
    atomic_torch(path, {
        "state_dict": net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": rng_blob(generator),
        "step": int(step),
        "source_mode": source_mode,
        "log_cap": float(getattr(net, "log_cap", -1)),
    })


def sample_paths(net, source, nfe, device, batch=8, seed=0):
    """Official unit-jump loop without storing the trajectory."""
    from count_fm.sampling import jump_probabilities

    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    eps_t = 1e-4
    net.eval()
    pieces = []
    clamp_events = 0
    max_abs_step = 0.0
    death_at_zero = 0.0
    forwards = 0
    left = int(source.shape[0])
    cursor = 0
    delta = (1.0 - eps_t) / float(nfe)
    with torch.no_grad():
        while cursor < int(source.shape[0]):
            width = min(int(batch), left)
            xt = source[cursor : cursor + width].to(device=device, dtype=torch.float32).clone()
            t = torch.zeros(width, 1, device=device)
            for _ in range(int(nfe)):
                out = net(torch.cat([xt, t], dim=1))
                forwards += width
                birth, beta = out[:, : xt.shape[1]], out[:, xt.shape[1] :]
                idx_0 = (xt <= 0).to(torch.float32)
                death = (xt * beta) * (1.0 - idx_0)
                death_at_zero = max(death_at_zero, float(death[xt <= 0].abs().max()) if bool((xt <= 0).any()) else 0.0)
                stay, p_birth, p_death = jump_probabilities(birth, death, torch.tensor(delta, device=device))
                choice = torch.multinomial(torch.stack([stay, p_birth, p_death], dim=-1).reshape(-1, 3), 1).view(width, xt.shape[1])
                adj = (choice == 1).to(torch.float32) - (choice == 2).to(torch.float32)
                proposed = xt + adj
                clamp_events += int((proposed < 0).sum())
                max_abs_step = max(max_abs_step, float(adj.abs().max()))
                xt = proposed.clamp_min(0)
                t = torch.minimum(t + delta, torch.full_like(t, 1.0 - eps_t))
            pieces.append(xt.detach().cpu())
            cursor += width
            left -= width
    samples = torch.cat(pieces, 0)
    return samples, {
        "forward_calls": int(forwards),
        "forwards_per_path": int(nfe),
        "clamp_events": int(clamp_events),
        "max_abs_step": max_abs_step,
        "death_abs_max_where_state_is_zero": death_at_zero,
        "terminal_decoder": False,
        "output": "integer state after the official clamp_min(0); not multiplied by s",
    }


def poisson_source(mode, lam, n, dim, device, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    if mode == "poisson_1":
        rate = torch.ones(int(n), int(dim), device=device)
    elif mode == "poisson_train_word_mean":
        rate = torch.as_tensor(lam, dtype=torch.float32, device=device).expand(int(n), int(dim))
    else:
        raise ValueError(mode)
    draw = torch.poisson(rate, generator=generator)
    return draw


def source_only_array(lam, n, seed):
    generator = np.random.default_rng(int(seed))
    return generator.poisson(np.asarray(lam, dtype=np.float64), size=(int(n), int(np.asarray(lam).shape[0]))).astype(np.int32)


def numeric_cap_check(data, device, steps=2, log_cap=50.0, source_mode="poisson_1"):
    net, spec = build_network(data.name, data.dim, device, float(log_cap))
    optimizer = make_optimizer(net, spec)
    parts = _imports()
    generator = np.random.default_rng(0)
    torch.manual_seed(0)
    finite = True
    detail = {}
    lam = torch.as_tensor(data.mean_x, dtype=torch.float32, device=device)
    try:
        for step in range(1, int(steps) + 1):
            counts = data.train_batch(generator.integers(0, data.n_train(), size=2))
            x1 = torch.as_tensor(counts, dtype=torch.float32, device=device)
            loss, note = native_step(net, x1, source_mode, lam, parts)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grads_ok = all(bool(torch.isfinite(parameter.grad).all()) for parameter in net.parameters() if parameter.grad is not None)
            finite = finite and bool(torch.isfinite(loss).item()) and grads_ok
            detail = {"step": step, "loss": float(loss.detach()), "grads_finite": grads_ok, **note}
            optimizer.step()
    except Exception as exc:
        finite = False
        detail = {"error": repr(exc)}
    return {"finite": finite, "log_cap": float(log_cap), "source_mode": source_mode, "detail": detail, "spec": spec}


def load_external(dataset, seed, dim, device):
    from count_round.plan import EXTERNAL

    path = EXTERNAL / dataset / f"s{seed}" / "checkpoint.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    blob = torch.load(path, map_location=device, weights_only=False)
    net, spec = build_network(dataset, dim, device, log_cap=12.0)
    net.load_state_dict(blob["state_dict"])
    spec["loaded_from"] = str(path)
    spec["loaded_log_cap"] = 12.0
    spec["note"] = "Old adapter checkpoint. log_cap stays 12 because that is the value it was trained with."
    return net, spec, blob
