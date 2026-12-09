import math

import numpy as np
import torch

from bench.common import quantiles


MODE_POISSON = 0
MODE_NB = 1
MODE_TWOPOIS = 2


def _flat(x, like=None):
    if x is None:
        return None
    device = None if like is None else like.device
    return torch.as_tensor(x, device=device, dtype=torch.float64).reshape(-1)


def _tol(*values):
    scale = torch.ones_like(values[0], dtype=torch.float64)
    for value in values:
        scale = torch.maximum(scale, value.abs())
    return 256.0 * torch.finfo(torch.float64).eps * scale


def _gamma_moments(shape, rate):
    acc = torch.ones_like(shape)
    out = []
    for j in range(3):
        acc = acc * (shape + float(j)) / rate
        out.append(acc)
    return out


def _point_moments(mean):
    return [mean, mean.square(), mean.pow(3)]


def _two_moments(weights, atoms):
    return [(weights * atoms.pow(j)).sum(-1) for j in (1, 2, 3)]


def _empty_parameters(n, device):
    one = torch.ones(n, dtype=torch.float64, device=device)
    return {
        "mean": torch.zeros_like(one),
        "shape": one.clone(),
        "rate": one.clone(),
        "weights": torch.full((n, 2), 0.5, dtype=torch.float64, device=device),
        "atoms": torch.zeros((n, 2), dtype=torch.float64, device=device),
    }


def _set_nb(params, mode, mask, mean, variance, max_shape, shape_cap):
    if not bool(mask.any()):
        return
    requested = mean[mask].square() / variance[mask]
    shape = requested
    if max_shape is not None:
        capped = shape > float(max_shape)
        shape_cap[mask] = capped
        shape = shape.clamp_max(float(max_shape))
    rate = shape / mean[mask]
    params["mean"][mask] = mean[mask]
    params["shape"][mask] = shape
    params["rate"][mask] = rate
    mode[mask] = MODE_NB


def _eigh_chunks(mat, chunk=4096):
    # cuSOLVER's batched workspace for millions of 2x2 problems can ask for
    # hundreds of GiB. The spectrum is identical when split into small batches.
    n = int(mat.shape[0])
    eig = torch.empty(n, mat.shape[-1], dtype=mat.dtype, device=mat.device)
    vec = torch.empty_like(mat)
    for start in range(0, n, int(chunk)):
        stop = min(n, start + int(chunk))
        eig[start:stop], vec[start:stop] = torch.linalg.eigh(mat[start:stop])
    return eig, vec


def prepare(kind, m1, m2=None, m3=None, policy="strict", max_shape=None):
    mean = _flat(m1)
    n = mean.numel()
    device = mean.device
    second = _flat(m2, mean)
    third = _flat(m3, mean)
    if second is not None and second.numel() != n:
        raise ValueError("m2 shape mismatch")
    if third is not None and third.numel() != n:
        raise ValueError("m3 shape mismatch")
    if policy not in ("strict", "fallback"):
        raise ValueError(policy)
    params = _empty_parameters(n, device)
    mode = torch.zeros(n, dtype=torch.int64, device=device)
    fallback = torch.zeros(n, dtype=torch.bool, device=device)
    degenerate = torch.zeros(n, dtype=torch.bool, device=device)
    shape_cap = torch.zeros(n, dtype=torch.bool, device=device)
    corrected_atom = torch.zeros(n, dtype=torch.bool, device=device)
    invalid = ~torch.isfinite(mean)
    tol1 = _tol(mean)
    invalid = invalid | (mean < -tol1)
    safe_mean = torch.where(torch.isfinite(mean), mean.clamp_min(0.0), torch.zeros_like(mean))
    params["mean"].copy_(safe_mean)
    if kind == "poisson":
        fallback = invalid.clone()
    elif kind == "nb":
        if second is None:
            raise ValueError("nb requires m2")
        variance = second - mean.square()
        tol2 = _tol(second, mean.square())
        negative = variance < -tol2
        zero_mean = safe_mean <= tol1
        zero_consistent = zero_mean & (second.abs() <= tol2)
        invalid = invalid | ~torch.isfinite(second) | negative | (zero_mean & ~zero_consistent)
        point = (~invalid) & (variance <= tol2) & (variance >= -tol2)
        active = (~invalid) & (~point) & (safe_mean > tol1) & (variance > tol2)
        degenerate = point
        _set_nb(params, mode, active, safe_mean, variance.clamp_min(0.0), max_shape, shape_cap)
        fallback = invalid.clone()
    elif kind == "twopois":
        if second is None or third is None:
            raise ValueError("twopois requires m2 and m3")
        variance = second - mean.square()
        tol2 = _tol(second, mean.square())
        tol3 = _tol(third, mean.pow(3), mean * second)
        finite = torch.isfinite(second) & torch.isfinite(third)
        negative = variance < -tol2
        zero_mean = safe_mean <= tol1
        zero = zero_mean & (second.abs() <= tol2) & (third.abs() <= tol3)
        invalid = invalid | ~finite | negative | (zero_mean & ~zero)
        point_consistent = (third - safe_mean.pow(3)).abs() <= tol3
        point = (~invalid) & finite & (variance <= tol2) & (variance >= -tol2) & point_consistent
        candidate = (~invalid) & finite & (variance > tol2) & (safe_mean > tol1)
        lower = second.square() / safe_mean.clamp_min(torch.finfo(torch.float64).tiny)
        candidate = candidate & (third >= lower - tol3)
        atoms = params["atoms"]
        weights = params["weights"]
        if bool(candidate.any()):
            idx = torch.nonzero(candidate, as_tuple=False).reshape(-1)
            mm = safe_mean[idx]
            vv = variance[idx]
            cc = third[idx] - 3.0 * mm * second[idx] + 2.0 * mm.pow(3)
            mat = torch.empty((idx.numel(), 2, 2), dtype=torch.float64, device=device)
            mat[:, 0, 0] = mm
            mat[:, 0, 1] = vv.sqrt()
            mat[:, 1, 0] = vv.sqrt()
            mat[:, 1, 1] = mm + cc / vv
            eig, vec = _eigh_chunks(mat)
            ww = vec[:, 0, :].square()
            atom_tol = _tol(eig[:, 0], eig[:, 1], mm)
            bad = (~torch.isfinite(eig).all(1)) | (~torch.isfinite(ww).all(1)) | (eig[:, 0] < -atom_tol)
            correction = (~bad) & (eig[:, 0] < 0.0)
            eig = eig.clamp_min(0.0)
            good_idx = idx[~bad]
            atoms[good_idx] = eig[~bad]
            weights[good_idx] = ww[~bad]
            mode[good_idx] = MODE_TWOPOIS
            corrected_atom[idx[correction]] = True
            invalid[idx[bad]] = True
        invalid = invalid | ((~point) & (mode != MODE_TWOPOIS))
        degenerate = point | zero
        fallback = invalid.clone()
        if policy == "fallback" and bool(invalid.any()):
            nb_ok = invalid & torch.isfinite(second) & (safe_mean > tol1) & (variance > tol2)
            _set_nb(params, mode, nb_ok, safe_mean, variance.clamp_min(0.0), max_shape, shape_cap)
    else:
        raise ValueError(kind)
    if bool(invalid.any()) and policy == "strict":
        raise ValueError(f"invalid {kind} moments: {int(invalid.sum())}/{n}")
    effective = _point_moments(params["mean"])
    nb_mask = mode == MODE_NB
    if bool(nb_mask.any()):
        got = _gamma_moments(params["shape"][nb_mask], params["rate"][nb_mask])
        for j in range(3):
            effective[j] = effective[j].clone()
            effective[j][nb_mask] = got[j]
    two_mask = mode == MODE_TWOPOIS
    if bool(two_mask.any()):
        got = _two_moments(params["weights"][two_mask], params["atoms"][two_mask])
        for j in range(3):
            effective[j] = effective[j].clone()
            effective[j][two_mask] = got[j]
    requested = [mean, second, third]
    extreme_weight = torch.zeros(n, dtype=torch.bool, device=device)
    if bool(two_mask.any()):
        w = params["weights"][two_mask]
        extreme_weight[two_mask] = (w.min(1).values < 1e-6) | (w.max(1).values > 1.0 - 1e-6)
    return {
        "kind": kind,
        "implementation_id": "audit_fix_v1",
        "policy": policy,
        "shape": list(torch.as_tensor(m1).shape),
        "mode": mode,
        "params": params,
        "requested": requested,
        "effective": effective,
        "flags": {
            "invalid": invalid,
            "fallback": fallback,
            "degenerate": degenerate,
            "shape_cap": shape_cap,
            "corrected_atom": corrected_atom,
            "extreme_weight": extreme_weight,
        },
    }


def _standard_gamma(shape, generator):
    if generator is None:
        return torch._standard_gamma(shape)
    try:
        return torch._standard_gamma(shape, generator=generator)
    except TypeError:
        return torch._standard_gamma(shape)


def sample(prepared, h, generator=None):
    mode = prepared["mode"]
    params = prepared["params"]
    intensity = params["mean"].clone()
    nb_mask = mode == MODE_NB
    if bool(nb_mask.any()):
        intensity[nb_mask] = _standard_gamma(params["shape"][nb_mask], generator) / params["rate"][nb_mask]
    two_mask = mode == MODE_TWOPOIS
    if bool(two_mask.any()):
        if generator is None:
            u = torch.rand(int(two_mask.sum()), dtype=torch.float64, device=mode.device)
        else:
            u = torch.rand(int(two_mask.sum()), dtype=torch.float64, device=mode.device, generator=generator)
        w = params["weights"][two_mask, 0]
        pick = (u >= w).to(torch.int64)
        intensity[two_mask] = params["atoms"][two_mask].gather(1, pick.reshape(-1, 1)).reshape(-1)
    hh = torch.as_tensor(h, dtype=torch.float64, device=mode.device)
    if hh.numel() == 1:
        rate = intensity * hh
    else:
        rate = intensity * hh.reshape(-1)
    bad = ~torch.isfinite(rate) | (rate < 0)
    safe = torch.where(bad, torch.zeros_like(rate), rate)
    if generator is None:
        out = torch.poisson(safe)
    else:
        out = torch.poisson(safe, generator=generator)
    bad = bad | ~torch.isfinite(out) | (out < 0)
    out = torch.where(bad, torch.full_like(out, float("nan")), out)
    prepared["sample_failed"] = bad
    return out.reshape(prepared["shape"])


def _log_rising_factorial(count, shape):
    """log Gamma(shape+count)-log Gamma(shape) without subtracting two huge logs."""
    count = count.to(dtype=torch.float64)
    shape = shape.to(dtype=torch.float64)
    rising = torch.zeros_like(count)
    positive = count > 0
    if not bool(positive.any()):
        return rising
    small = positive & (count <= 4096)
    if bool(small.any()):
        acc = torch.where(small, count * torch.log(shape), rising)
        largest = int(count[small].max().item())
        for step in range(largest):
            acc = acc + torch.where(small & (count > step), torch.log1p(float(step) / shape), torch.zeros_like(acc))
        rising = torch.where(small, acc, rising)
    large = torch.nonzero(positive & (count > 4096), as_tuple=False).reshape(-1)
    for index in large.tolist():
        steps = int(count[index].item())
        rate = float(shape[index].item())
        terms = np.log1p(np.arange(1, steps, dtype=np.float64) / rate)
        rising[index] = steps * math.log(rate) + float(terms.sum())
    return rising


def _poisson_log_prob(k, rate):
    k = k.double()
    rate = rate.double()
    out = torch.xlogy(k, rate) - rate - torch.lgamma(k + 1.0)
    return torch.where(rate == 0.0, torch.where(k == 0.0, torch.zeros_like(out), torch.full_like(out, -torch.inf)), out)


def log_prob(prepared, increment, h):
    mode = prepared["mode"]
    params = prepared["params"]
    k = torch.as_tensor(increment, dtype=torch.float64, device=mode.device).reshape(-1)
    if k.numel() != mode.numel():
        raise ValueError("increment shape mismatch")
    hh = torch.as_tensor(h, dtype=torch.float64, device=mode.device)
    if hh.numel() == 1:
        hh = hh.expand_as(k)
    else:
        hh = hh.reshape(-1)
    lp = _poisson_log_prob(k, hh * params["mean"])
    nb_mask = mode == MODE_NB
    if bool(nb_mask.any()):
        kk = k[nb_mask]
        shape = params["shape"][nb_mask]
        rate = params["rate"][nb_mask]
        huse = hh[nb_mask]
        log_success = -torch.log1p(huse / rate)
        log_jump = torch.log(huse) - torch.log(rate) + log_success
        got = (
            _log_rising_factorial(kk, shape)
            - torch.lgamma(kk + 1.0)
            + shape * log_success
            + torch.where(kk == 0, torch.zeros_like(kk), kk * log_jump)
        )
        lp[nb_mask] = got
    two_mask = mode == MODE_TWOPOIS
    if bool(two_mask.any()):
        kk = k[two_mask].reshape(-1, 1)
        rates = hh[two_mask].reshape(-1, 1) * params["atoms"][two_mask]
        comp = _poisson_log_prob(kk, rates)
        got = torch.logsumexp(params["weights"][two_mask].log() + comp, dim=1)
        lp[two_mask] = got
    return lp.reshape(prepared["shape"])


def diagnostics(prepared):
    requested = prepared["requested"]
    effective = prepared["effective"]
    out = {
        "implementation_id": prepared["implementation_id"],
        "kind": prepared["kind"],
        "policy": prepared["policy"],
        "n": int(prepared["mode"].numel()),
        "mode": {
            "poisson": int((prepared["mode"] == MODE_POISSON).sum()),
            "nb": int((prepared["mode"] == MODE_NB).sum()),
            "twopois": int((prepared["mode"] == MODE_TWOPOIS).sum()),
        },
    }
    for name, flag in prepared["flags"].items():
        out[name] = int(flag.sum())
        out[name + "_fraction"] = float(flag.double().mean())
    for j in range(3):
        if requested[j] is None:
            continue
        error = effective[j] - requested[j]
        out[f"m{j + 1}_error"] = quantiles(error)
        out[f"m{j + 1}_abs_error"] = quantiles(error.abs())
    if bool((prepared["mode"] == MODE_NB).any()):
        mask = prepared["mode"] == MODE_NB
        out["nb_shape"] = quantiles(prepared["params"]["shape"][mask])
        out["nb_rate"] = quantiles(prepared["params"]["rate"][mask])
    if bool((prepared["mode"] == MODE_TWOPOIS).any()):
        mask = prepared["mode"] == MODE_TWOPOIS
        out["twopois_weight_min"] = quantiles(prepared["params"]["weights"][mask].min(1).values)
        out["twopois_atom_min"] = quantiles(prepared["params"]["atoms"][mask].min(1).values)
        out["twopois_atom_max"] = quantiles(prepared["params"]["atoms"][mask].max(1).values)
    return out


def path_moment_distortion(prepared, h):
    hh = float(h)
    out = {}
    for j in range(3):
        requested = prepared["requested"][j]
        if requested is None:
            continue
        out[f"h{j + 1}_abs_m{j + 1}"] = float((prepared["effective"][j] - requested).abs().sum() * (hh ** (j + 1)))
    return out
