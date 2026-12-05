import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def as_tensor(value, dtype):
    return torch.tensor(value, dtype=dtype)


def twopois_build(m1, m2, m3):
    v_raw = m2 - m1 * m1
    v = v_raw.clamp_min(0)
    c3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.pow(3)
    m_safe = m1.clamp_min(1e-8)
    thin = (m1 <= 0) | (v <= 1e-8 * m_safe)
    sigma = v.sqrt()
    g = c3 / sigma.pow(3).clamp_min(1e-12)
    w_raw = 0.5 * (1.0 + g / (g.square() + 4.0).sqrt())
    w = w_raw.clamp(1e-4, 1.0 - 1e-4)
    x1 = m1 - sigma * ((1.0 - w) / w).sqrt()
    x2 = m1 + sigma * (w / (1.0 - w)).sqrt()
    finite = torch.isfinite(x1) & torch.isfinite(x2) & torch.isfinite(w_raw)
    fallback = thin | (x1 < 0)
    return {
        "v_raw": v_raw,
        "v": v,
        "c3": c3,
        "thin": thin,
        "w_raw": w_raw,
        "w": w,
        "x1": x1,
        "x2": x2,
        "finite": finite,
        "fallback": fallback,
        "negative_variance": v_raw < 0,
        "weight_clamped": (w_raw < 1e-4) | (w_raw > 1.0 - 1e-4),
        "negative_atom": (x1 < 0) | (x2 < 0),
    }


def ideal_twopois(m1, m2, m3):
    v = m2 - m1 * m1
    if float(v) <= 0:
        return None
    c3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.pow(3)
    sigma = v.sqrt()
    g = c3 / sigma.pow(3)
    disc = (g.square() + 4.0).sqrt()
    w = 0.5 * (1.0 + g / disc)
    if not bool(torch.isfinite(w)) or float(w) <= 0 or float(w) >= 1:
        return None
    x1 = m1 - sigma * ((1.0 - w) / w).sqrt()
    x2 = m1 + sigma * (w / (1.0 - w)).sqrt()
    return {"w": w, "x1": x1, "x2": x2}


def power_moments(w, x1, x2, order=4):
    out = []
    for j in range(1, order + 1):
        out.append(w * x1.pow(j) + (1.0 - w) * x2.pow(j))
    return out


def point_moments(m, order=4):
    return [m.pow(j) for j in range(1, order + 1)]


def nb_parts(m1, m2):
    v_raw = m2 - m1 * m1
    v = v_raw.clamp_min(0)
    m_safe = m1.clamp_min(1e-8)
    thin = (m1 <= 0) | (v <= 1e-8 * m_safe)
    r_raw = m_safe * m_safe / v.clamp_min(1e-12)
    scale_raw = v / m_safe
    r = r_raw.clamp(1e-4, 1e6)
    scale = scale_raw.clamp(1e-6, 1e3)
    rate = (1.0 / scale).clamp(1e-6, 1e6)
    ok = (~thin) & torch.isfinite(r) & torch.isfinite(rate)
    return {
        "thin": thin,
        "ok": ok,
        "r_raw": r_raw,
        "r": r,
        "scale_raw": scale_raw,
        "scale": scale,
        "rate": rate,
        "fallback": ~ok,
    }


def nb_moments(r, rate, order=4):
    out = []
    acc = torch.ones_like(r)
    for s in range(order):
        acc = acc * (r + float(s)) / rate
        out.append(acc.clone())
    return out


def num(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.bool:
            if x.numel() != 1:
                return [bool(v) for v in x.detach().cpu().reshape(-1)]
            return bool(x.detach().cpu().item())
        if x.numel() != 1:
            return [num(v) for v in x.reshape(-1)]
        value = float(x.detach().cpu())
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(x, bool):
        return x
    return x


def pack_case(name, m1, m2, m3, dtype, note):
    built = twopois_build(m1, m2, m3)
    ideal = ideal_twopois(m1, m2, m3)
    if bool(built["fallback"]):
        eff = point_moments(m1)
        family = "poisson_fallback"
    else:
        eff = power_moments(built["w"], built["x1"], built["x2"])
        family = "two_point"
    raw = [m1, m2, m3]
    ideal_m = None if ideal is None else power_moments(ideal["w"], ideal["x1"], ideal["x2"])
    nb = nb_parts(m1, m2)
    if bool(nb["fallback"]):
        nb_eff = point_moments(m1)
        nb_family = "poisson_fallback"
    else:
        nb_eff = nb_moments(nb["r"], nb["rate"])
        nb_family = "gamma"
    flags = None
    if dtype == torch.float32:
        import sample as poisson_sample

        flags = poisson_sample.two_pois_moment_flags(m1.float(), m2.float(), m3.float())
    upper = None
    feasible_01 = None
    m1f = float(m1)
    m2f = float(m2)
    m3f = float(m3)
    if 0.0 < m1f < 1.0:
        upper = m2f - (m1f - m2f) ** 2 / (1.0 - m1f)
        lower3 = m2f * m2f / m1f
        feasible_01 = (m1f * m1f <= m2f <= m1f) and (lower3 <= m3f <= upper + 1e-12)
    elif m1f == 0.0:
        feasible_01 = m2f == 0.0 and m3f == 0.0
        upper = 0.0
    elif m1f == 1.0:
        feasible_01 = m2f == 1.0 and m3f == 1.0
        upper = 1.0
    q2 = None
    q3 = None
    if 0.0 < m1f < 1.0:
        span = m1f - m1f * m1f
        if span > 0:
            q2 = (m2f - m1f * m1f) / span
        lower = m2f * m2f / max(m1f, 1e-4)
        gap = m2f - lower
        if gap > 0:
            q3 = (m3f - lower) / gap
    row = {
        "name": name,
        "note": note,
        "dtype": str(dtype).replace("torch.", ""),
        "m_hat": [num(v) for v in raw],
        "ideal": None
        if ideal is None
        else {
            "w": num(ideal["w"]),
            "x1": num(ideal["x1"]),
            "x2": num(ideal["x2"]),
            "moments": [num(v) for v in ideal_m],
        },
        "stabilized": {
            "family": family,
            "w_raw": num(built["w_raw"]),
            "w": num(built["w"]),
            "x1": num(built["x1"]),
            "x2": num(built["x2"]),
            "thin": num(built["thin"]),
            "fallback": num(built["fallback"]),
            "weight_clamped": num(built["weight_clamped"]),
            "negative_atom": num(built["negative_atom"]),
            "negative_variance": num(built["negative_variance"]),
            "finite": num(built["finite"]),
            "moments": [num(v) for v in eff],
        },
        "delta_m": [num(eff[j] - raw[j]) for j in range(3)],
        "nb": {
            "family": nb_family,
            "fallback": num(nb["fallback"]),
            "r_raw": num(nb["r_raw"]),
            "r": num(nb["r"]),
            "rate": num(nb["rate"]),
            "moments": [num(v) for v in nb_eff],
        },
        "support_01": {
            "feasible": feasible_01,
            "m3_upper": upper,
            "validshape_q2": q2,
            "validshape_q3": q3,
        },
    }
    if flags is not None:
        row["sample_py_fallback"] = bool(flags["fallback"].reshape(-1)[0].item())
    return row


def main():
    cases = []
    p = 1e-5
    specs = [
        (
            "rare_bernoulli",
            p,
            p,
            p,
            "Pr(X=1)=1e-5. Ideal atoms are 0 and 1. Sampler clamps w into [1e-4, 1-1e-4].",
        ),
        (
            "validshape_not_bounded",
            0.5,
            0.3,
            0.29,
            "ValidShape can emit these moments. They are not feasible on [0,1].",
        ),
    ]
    for name, a, b, c, note in specs:
        for dtype in (torch.float64, torch.float32):
            cases.append(
                pack_case(
                    name,
                    as_tensor(a, dtype),
                    as_tensor(b, dtype),
                    as_tensor(c, dtype),
                    dtype,
                    note,
                )
            )
    payload = {
        "experiment_id": "p0_effective_moments",
        "git_commit": git_commit(),
        "implementation": "sample.py two_pois_gap: w clamped to [1e-4, 1-1e-4], fallback if m1<=0 or v<=1e-8*max(m1,1e-8) or x1<0, then Pois(m1)",
        "cases": cases,
    }
    out = ROOT / "test_exp" / "results" / "p0_effective_moments.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
