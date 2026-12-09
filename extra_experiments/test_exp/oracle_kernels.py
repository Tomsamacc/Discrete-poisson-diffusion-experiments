import math

import numpy as np
from scipy import stats
from scipy.special import gammaln


H_GRID = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
T_FULL = (100, 200, 500, 1000, 2000, 5000, 10000)
T_PARTIAL = (100, 500, 2000)
QUANTILES = (0.1, 0.5, 0.9)


def softmax_rows(logp):
    finite = np.isfinite(logp)
    masked = np.where(finite, logp, -np.inf)
    m = np.max(masked, axis=1, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    w = np.exp(masked - m_safe)
    w = np.where(np.isfinite(w), w, 0.0)
    z = w.sum(axis=1, keepdims=True)
    p = w / np.maximum(z, 1e-300)
    empty = ~finite.any(axis=1, keepdims=True)
    return np.where(empty, 0.0, p)


def finite_posterior(z, gamma, atoms, log_w):
    z = np.asarray(z, dtype=np.float64).reshape(-1, 1)
    x = np.asarray(atoms, dtype=np.float64).reshape(1, -1)
    if float(gamma) <= 0.0:
        loglik = np.where(z == 0.0, 0.0, -np.inf)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            loglik = -float(gamma) * x + z * np.log(float(gamma) * x) - gammaln(z + 1.0)
        loglik = np.where(np.isfinite(loglik), loglik, -np.inf)
        loglik = np.where(x <= 0.0, np.where(z == 0.0, 0.0, -np.inf), loglik)
    return softmax_rows(loglik + np.asarray(log_w, dtype=np.float64).reshape(1, -1))


def raw_moments_from_posterior(post, atoms, order=4):
    x = np.asarray(atoms, dtype=np.float64)
    out = []
    for k in range(1, int(order) + 1):
        out.append((post * (x ** k).reshape(1, -1)).sum(axis=1))
    return out


def gamma_posterior_moments(z, gamma, rate0=0.1, order=4):
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    shape = z + 1.0
    rate = np.asarray(gamma, dtype=np.float64) + float(rate0)
    acc = np.ones_like(shape)
    out = []
    for s in range(int(order)):
        acc = acc * (shape + float(s)) / rate
        out.append(acc.copy())
    return out


def kernel_residuals(m1, m2, m3, m4):
    """NB residual of the third moment and Two-Poisson residual of the fourth."""
    m1 = np.asarray(m1, dtype=np.float64)
    m2 = np.asarray(m2, dtype=np.float64)
    m3 = np.asarray(m3, dtype=np.float64)
    m4 = np.asarray(m4, dtype=np.float64)
    eps = 256.0 * np.finfo(np.float64).eps
    intensity = np.maximum(np.abs(m1), np.sqrt(np.maximum(np.abs(m2), 0.0)))
    unit = np.where(intensity > 0.0, intensity, 1.0)
    n1 = m1 / unit
    n2 = m2 / np.square(unit)
    n3 = m3 / np.power(unit, 3)
    n4 = m4 / np.power(unit, 4)
    variance = n2 - np.square(n1)
    positive = np.isfinite(n1) & (n1 > 0.0) & (np.square(n1) > eps * np.maximum(np.abs(n2), 0.0))
    delta3 = np.array(n3, copy=True)
    delta3[positive] = n3[positive] + n1[positive] * n2[positive] - 2.0 * np.square(n2[positive]) / n1[positive]
    delta4 = np.zeros_like(n4)
    active = np.isfinite(variance) & (variance > eps * np.maximum(np.abs(n2), np.square(n1)))
    matched = (
        np.square(n3[active]) - 2.0 * n1[active] * n2[active] * n3[active] + np.power(n2[active], 3)
    ) / variance[active]
    delta4[active] = n4[active] - matched
    return delta3 * np.power(unit, 3), delta4 * np.power(unit, 4)


def central_moments(m1, m2, m3, m4):
    v = m2 - m1 * m1
    c3 = m3 - 3.0 * m1 * m2 + 2.0 * m1 ** 3
    c4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1 ** 4
    return v, c3, c4


def two_point(m1, m2, m3, clamp):
    m1 = np.asarray(m1, dtype=np.float64)
    m2 = np.asarray(m2, dtype=np.float64)
    m3 = np.asarray(m3, dtype=np.float64)
    intensity = np.maximum(np.abs(m1), np.sqrt(np.maximum(np.abs(m2), 0.0)))
    unit = np.where(intensity > 0.0, intensity, 1.0)
    n1 = m1 / unit
    n2 = m2 / np.square(unit)
    n3 = m3 / np.power(unit, 3)
    v_raw = n2 - n1 * n1
    v = np.maximum(v_raw, 0.0)
    c3 = n3 - 3.0 * n1 * n2 + 2.0 * n1 ** 3
    sigma = np.sqrt(v)
    moment_scale = np.maximum(np.abs(n2), np.square(np.maximum(n1, 0.0)))
    thin = (n1 <= 0.0) | (v_raw <= 256.0 * np.finfo(np.float64).eps * moment_scale)
    safe_sigma = np.where(sigma > 0.0, sigma, 1.0)
    g = c3 / np.power(safe_sigma, 3)
    w_raw = 0.5 * (1.0 + g / np.sqrt(g * g + 4.0))
    if clamp:
        w = np.clip(w_raw, 1e-4, 1.0 - 1e-4)
    else:
        w = w_raw
    x1 = (n1 - sigma * np.sqrt(np.maximum(1.0 - w, 0.0) / np.maximum(w, 1e-300))) * unit
    x2 = (n1 + sigma * np.sqrt(np.maximum(w, 0.0) / np.maximum(1.0 - w, 1e-300))) * unit
    bad = thin | (x1 < -1e-10) | (x2 < -1e-10) | ~np.isfinite(x1) | ~np.isfinite(x2) | ~np.isfinite(w)
    if clamp:
        fallback = thin | (x1 < 0.0)
    else:
        fallback = bad & ~thin
    return {
        "v_raw": v_raw * np.square(unit),
        "w_raw": w_raw,
        "w": w,
        "x1": x1,
        "x2": x2,
        "thin": thin,
        "fallback": fallback,
        "weight_clamped": clamp & ((w_raw < 1e-4) | (w_raw > 1.0 - 1e-4)),
        "negative_atom": (x1 < -1e-10) | (x2 < -1e-10),
    }


def nb_params(m1, m2, clamp):
    m1 = np.asarray(m1, dtype=np.float64)
    m2 = np.asarray(m2, dtype=np.float64)
    v_raw = m2 - m1 * m1
    v = np.maximum(v_raw, 0.0)
    m_safe = np.maximum(m1, 1e-8)
    thin = (m1 <= 0.0) | (v <= 1e-8 * m_safe)
    r_raw = (m_safe * m_safe) / np.maximum(v, 1e-12)
    rate_raw = m_safe / np.maximum(v, 1e-12)
    if clamp:
        r = np.clip(r_raw, 1e-4, 1e6)
        scale = np.clip(v / m_safe, 1e-6, 1e3)
        rate = np.clip(1.0 / scale, 1e-6, 1e6)
        fallback = thin | ~np.isfinite(r) | ~np.isfinite(rate)
    else:
        r = r_raw
        rate = rate_raw
        fallback = thin | ~np.isfinite(r) | ~np.isfinite(rate) | (r <= 0.0) | (rate <= 0.0)
    return {"r": r, "rate": rate, "r_raw": r_raw, "rate_raw": rate_raw, "thin": thin, "fallback": fallback}


def point_moments(m, order=4):
    m = np.asarray(m, dtype=np.float64)
    return [m ** j for j in range(1, order + 1)]


def gamma_mix_moments(r, rate, order=4):
    r = np.asarray(r, dtype=np.float64)
    rate = np.asarray(rate, dtype=np.float64)
    acc = np.ones_like(r)
    out = []
    for s in range(order):
        acc = acc * (r + float(s)) / rate
        out.append(acc.copy())
    return out


def mix_power_moments(w, x1, x2, order=4):
    w = np.asarray(w, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    return [w * x1 ** j + (1.0 - w) * x2 ** j for j in range(1, order + 1)]


def pois_batch(rates, kmax):
    rates = np.asarray(rates, dtype=np.float64).reshape(-1)
    ks = np.arange(0, int(kmax) + 1, dtype=np.float64)
    log_rate = np.log(np.maximum(rates, 1e-300))
    logp = ks.reshape(1, -1) * log_rate.reshape(-1, 1) - rates.reshape(-1, 1) - gammaln(ks + 1.0).reshape(1, -1)
    pmf = np.exp(logp)
    pmf = np.where(np.isfinite(pmf), pmf, 0.0)
    zero = rates <= 0.0
    if np.any(zero):
        pmf[zero, :] = 0.0
        pmf[zero, 0] = 1.0
    tail = np.clip(1.0 - pmf.sum(axis=1), 0.0, None)
    return pmf, tail


def nbinom_batch(n, p, kmax):
    n = np.asarray(n, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 1e-12, 1.0 - 1e-15)
    ks = np.arange(0, int(kmax) + 1, dtype=np.float64)
    logp = (
        gammaln(ks.reshape(1, -1) + n.reshape(-1, 1))
        - gammaln(n).reshape(-1, 1)
        - gammaln(ks + 1.0).reshape(1, -1)
        + n.reshape(-1, 1) * np.log(p).reshape(-1, 1)
        + ks.reshape(1, -1) * np.log1p(-p).reshape(-1, 1)
    )
    pmf = np.exp(logp)
    pmf = np.where(np.isfinite(pmf), pmf, 0.0)
    tail = np.clip(1.0 - pmf.sum(axis=1), 0.0, None)
    return pmf, tail


def kmax_of(mean, var, limit=4000):
    std = math.sqrt(max(float(var), 0.0))
    k = int(math.ceil(float(mean) + 25.0 * std + 40.0))
    return int(min(max(k, 20), int(limit)))


def grow_pmf(builder, mean, var, tol=1e-12, limit=8000):
    kmax = kmax_of(mean, var, limit=limit)
    pmf, tail = builder(kmax)
    while float(np.max(tail)) > tol and kmax < limit:
        kmax = min(limit, max(kmax + 20, int(kmax * 1.5)))
        pmf, tail = builder(kmax)
    return pmf, tail, kmax


def tv_parts(p, p_tail, q, q_tail):
    n = max(p.size, q.size)
    pp = np.zeros(n, dtype=np.float64)
    qq = np.zeros(n, dtype=np.float64)
    pp[: p.size] = p
    qq[: q.size] = q
    gap = np.abs(pp - qq).sum()
    window = 0.5 * float(gap)
    coarsened = 0.5 * float(gap + abs(float(p_tail) - float(q_tail)))
    upper = window + 0.5 * (float(p_tail) + float(q_tail))
    return window, coarsened, upper


def mixture_poisson(weights, rates, kmax):
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    rates = np.asarray(rates, dtype=np.float64).reshape(-1)
    ks = np.arange(0, int(kmax) + 1)
    pmf = np.zeros(int(kmax) + 1, dtype=np.float64)
    tail = 0.0
    for w, rate in zip(weights, rates):
        if rate <= 0.0:
            pmf[0] += float(w)
            continue
        pmf += float(w) * stats.poisson.pmf(ks, float(rate))
        tail += float(w) * float(stats.poisson.sf(kmax, float(rate)))
    return pmf, tail


def scalar_exact_pmf(kind, post, atoms, z, gamma, h, rate0, kmax):
    if kind == "finite":
        return mixture_poisson(np.asarray(post).reshape(-1), float(h) * np.asarray(atoms, dtype=np.float64), kmax)
    shape = float(z) + 1.0
    rate = float(gamma) + float(rate0)
    p = rate / (rate + float(h))
    pmf, tail = nbinom_batch(np.asarray([shape]), np.asarray([p]), kmax)
    return pmf.reshape(-1), float(tail.reshape(-1)[0])


def kernel_pmf_scalar(kernel, version, m1, m2, m3, h, kmax):
    h = float(h)
    m1 = float(m1)
    m2 = float(m2)
    m3 = float(m3)
    flags = {
        "fallback": False,
        "weight_clamped": False,
        "negative_atom": False,
        "negative_variance": bool(m2 - m1 * m1 < -1e-10),
        "x1": None,
        "x2": None,
        "w": None,
        "w_raw": None,
        "moments": None,
    }
    if kernel == "poisson":
        rate = max(h * m1, 0.0)
        pmf, tail = pois_batch(np.asarray([rate]), kmax)
        flags["moments"] = point_moments(m1)
        return pmf.reshape(-1), float(tail[0]), flags
    if kernel == "nb":
        nb = nb_params(m1, m2, clamp=(version == "stabilized"))
        flags["fallback"] = bool(np.asarray(nb["fallback"]).reshape(-1)[0])
        if flags["fallback"]:
            pmf, tail = pois_batch(np.asarray([max(h * m1, 0.0)]), kmax)
            flags["moments"] = point_moments(max(m1, 0.0))
            return pmf.reshape(-1), float(tail[0]), flags
        p = float(nb["rate"]) / (float(nb["rate"]) + h)
        pmf, tail = nbinom_batch(np.asarray([float(nb["r"])]), np.asarray([p]), kmax)
        flags["moments"] = gamma_mix_moments(float(nb["r"]), float(nb["rate"]))
        return pmf.reshape(-1), float(tail[0]), flags
    tp = two_point(m1, m2, m3, clamp=(version == "stabilized"))
    flags["w_raw"] = float(np.asarray(tp["w_raw"]).reshape(-1)[0])
    flags["w"] = float(np.asarray(tp["w"]).reshape(-1)[0])
    flags["x1"] = float(np.asarray(tp["x1"]).reshape(-1)[0])
    flags["x2"] = float(np.asarray(tp["x2"]).reshape(-1)[0])
    flags["fallback"] = bool(np.asarray(tp["fallback"]).reshape(-1)[0])
    flags["weight_clamped"] = bool(np.asarray(tp["weight_clamped"]).reshape(-1)[0])
    flags["negative_atom"] = bool(np.asarray(tp["negative_atom"]).reshape(-1)[0])
    thin = bool(np.asarray(tp["thin"]).reshape(-1)[0])
    if thin or flags["fallback"]:
        if version == "ideal" and flags["fallback"] and not thin:
            flags["moments"] = None
            return None, None, flags
        pmf, tail = pois_batch(np.asarray([max(h * m1, 0.0)]), kmax)
        flags["moments"] = point_moments(max(m1, 0.0))
        flags["fallback"] = bool(flags["fallback"] or (version == "stabilized" and thin))
        return pmf.reshape(-1), float(tail[0]), flags
    w = float(flags["w"])
    x1 = max(float(flags["x1"]), 0.0)
    x2 = max(float(flags["x2"]), 0.0)
    pmf, tail = mixture_poisson([w, 1.0 - w], [h * x1, h * x2], kmax)
    flags["moments"] = mix_power_moments(w, x1, x2)
    return pmf, tail, flags


def local_compare(kind, post, atoms, z, gamma, h, rate0, m, kernel, version):
    mean_k = float(h) * float(m[0])
    v = float(m[1] - m[0] * m[0])
    var_k = mean_k + float(h) ** 2 * max(v, 0.0)

    def exact_builder(kmax):
        return scalar_exact_pmf(kind, post, atoms, z, gamma, h, rate0, kmax)

    def approx_builder(kmax):
        pmf, tail, flags = kernel_pmf_scalar(kernel, version, m[0], m[1], m[2], h, kmax)
        return pmf, tail, flags

    kmax = kmax_of(mean_k, var_k)
    exact, exact_tail = exact_builder(kmax)
    approx, approx_tail, flags = approx_builder(kmax)
    if approx is None:
        return None, flags, kmax
    guard = 0
    while max(float(exact_tail), float(np.max(approx_tail))) > 1e-12 and kmax < 8000 and guard < 6:
        kmax = min(8000, max(kmax + 30, int(kmax * 1.6)))
        exact, exact_tail = exact_builder(kmax)
        approx, approx_tail, flags = approx_builder(kmax)
        if approx is None:
            return None, flags, kmax
        guard += 1
    window, coarsened, upper = tv_parts(exact, float(exact_tail), approx, float(np.max(approx_tail)))
    return {
        "tv_window": window,
        "tv_coarsened": coarsened,
        "tv_upper": upper,
        "exact_tail": float(exact_tail),
        "approx_tail": float(np.max(approx_tail)),
        "kmax": int(kmax),
    }, flags, kmax


def mixture_cdf_finite(z, atoms, weights, gamma):
    total = 0.0
    for w, x in zip(weights, atoms):
        mu = float(gamma) * float(x)
        if mu <= 0.0:
            total += float(w) if int(z) >= 0 else 0.0
        else:
            total += float(w) * float(stats.poisson.cdf(int(z), mu))
    return total


def quantile_z(cdf_fn, q):
    if cdf_fn(0) >= q:
        return 0
    hi = 1
    while cdf_fn(hi) < q and hi < 5_000_000:
        hi *= 2
    lo = 0
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf_fn(mid) >= q:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


def states_for_prior(prior):
    found = [(0, 0.0)]
    for gamma in (0.01, 0.1, 1.0, 10.0, 100.0):
        for q in QUANTILES:
            if prior["kind"] == "finite":
                z = quantile_z(lambda k: mixture_cdf_finite(k, prior["atoms"], prior["weights"], gamma), q)
            else:
                p = prior["rate0"] / (prior["rate0"] + gamma)
                z = int(stats.nbinom.ppf(q, 1.0, p))
            found.append((int(z), float(gamma)))
    uniq = []
    seen = set()
    for z, gamma in found:
        key = (int(z), float(gamma))
        if key not in seen:
            seen.add(key)
            uniq.append(key)
    return uniq


def moments_at(prior, z, gamma):
    if prior["kind"] == "finite":
        atoms = np.asarray(prior["atoms"], dtype=np.float64)
        log_w = np.log(np.asarray(prior["weights"], dtype=np.float64))
        post = finite_posterior([z], gamma, atoms, log_w).reshape(-1)
        moms = raw_moments_from_posterior(post.reshape(1, -1), atoms, order=4)
        return post, atoms, [float(m[0]) for m in moms]
    moms = gamma_posterior_moments([z], gamma, rate0=prior["rate0"], order=4)
    return None, None, [float(m[0]) for m in moms]


def endpoint_cap_finite(atoms, weights, gmax, mass=1e-14):
    hi = 1
    while mixture_cdf_finite(hi, atoms, weights, gmax) < 1.0 - mass and hi < 5_000_000:
        hi *= 2
    return int(quantile_z(lambda k: mixture_cdf_finite(k, atoms, weights, gmax), 1.0 - mass) + 8)


def finite_endpoint_pmf(atoms, weights, gmax, cap):
    return mixture_poisson(weights, np.asarray(gmax) * np.asarray(atoms, dtype=np.float64), cap)


def transport(p, q, qtail):
    cap = p.size - 1
    kmax = q.shape[1] - 1
    nxt = np.zeros_like(p)
    lost = float(np.dot(p, qtail))
    for k in range(kmax + 1):
        mass = p * q[:, k]
        if k == 0:
            nxt += mass
            continue
        if k > cap:
            lost += float(mass.sum())
            continue
        nxt[k:] += mass[: cap - k + 1]
        lost += float(mass[cap - k + 1 :].sum())
    return nxt, lost


def batch_rates_kmax(rates, limit=4000):
    rates = np.asarray(rates, dtype=np.float64)
    finite = rates[np.isfinite(rates)]
    if finite.size == 0:
        return 20
    mean = float(np.max(finite))
    var = mean
    return kmax_of(mean, var, limit=limit)


def kernel_q_batch(kernel, version, m1, m2, m3, h, kmax):
    h = float(h)
    if kernel == "poisson":
        q, tail = pois_batch(np.maximum(h * m1, 0.0), kmax)
        return q, tail, np.zeros(m1.shape[0], dtype=bool)
    if kernel == "nb":
        nb = nb_params(m1, m2, clamp=(version == "stabilized"))
        q = np.zeros((m1.shape[0], kmax + 1), dtype=np.float64)
        tail = np.zeros(m1.shape[0], dtype=np.float64)
        fb = np.asarray(nb["fallback"], dtype=bool)
        if np.any(~fb):
            p = nb["rate"][~fb] / (nb["rate"][~fb] + h)
            qq, tt = nbinom_batch(nb["r"][~fb], p, kmax)
            q[~fb] = qq
            tail[~fb] = tt
        if np.any(fb):
            qq, tt = pois_batch(np.maximum(h * m1[fb], 0.0), kmax)
            q[fb] = qq
            tail[fb] = tt
        return q, tail, fb
    if kernel == "exact_finite":
        raise RuntimeError("exact_finite is built from the posterior")
    tp = two_point(m1, m2, m3, clamp=(version == "stabilized"))
    thin = np.asarray(tp["thin"], dtype=bool)
    fb = np.asarray(tp["fallback"], dtype=bool)
    q = np.zeros((m1.shape[0], kmax + 1), dtype=np.float64)
    tail = np.zeros(m1.shape[0], dtype=np.float64)
    ok = ~fb & ~thin
    if np.any(ok):
        w = np.asarray(tp["w"], dtype=np.float64)[ok]
        x1 = np.maximum(np.asarray(tp["x1"], dtype=np.float64)[ok], 0.0)
        x2 = np.maximum(np.asarray(tp["x2"], dtype=np.float64)[ok], 0.0)
        a, at = pois_batch(h * x1, kmax)
        b, bt = pois_batch(h * x2, kmax)
        q[ok] = w.reshape(-1, 1) * a + (1.0 - w).reshape(-1, 1) * b
        tail[ok] = w * at + (1.0 - w) * bt
    if version == "ideal" and np.any(fb):
        q[fb] = 0.0
        tail[fb] = 1.0
    pois_rows = thin | (fb & (version == "stabilized"))
    if np.any(pois_rows):
        qq, tt = pois_batch(np.maximum(h * m1[pois_rows], 0.0), kmax)
        q[pois_rows] = qq
        tail[pois_rows] = tt
    return q, tail, fb


def transport_slice(p_next, p_slice, q, qtail, lo):
    lost = float(np.dot(p_slice, qtail))
    cap = p_next.size - 1
    kmax = q.shape[1] - 1
    n = p_slice.size
    for k in range(kmax + 1):
        mass = p_slice * q[:, k]
        dest = lo + k
        if dest > cap:
            lost += float(mass.sum())
            continue
        room = cap - dest + 1
        if room >= n:
            p_next[dest : dest + n] += mass
        else:
            p_next[dest:] += mass[:room]
            lost += float(mass[room:].sum())
    return lost


def dp_finite(atoms, weights, t_steps, gmax, kernel, version):
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    h = float(gmax) / float(t_steps)
    cap = endpoint_cap_finite(atoms, weights, gmax)
    cap = max(cap, 32)
    log_w = np.log(weights)
    p = np.zeros(cap + 1, dtype=np.float64)
    p[0] = 1.0
    lost = 0.0
    fb_mass = 0.0
    seen = 0.0
    invalid_ideal = 0.0
    for step in range(int(t_steps)):
        gamma = step * h
        idx = np.flatnonzero(p > 1e-18)
        if idx.size == 0:
            break
        lo = int(idx[0])
        hi = int(idx[-1])
        z = np.arange(lo, hi + 1, dtype=np.float64)
        p_slice = p[lo : hi + 1]
        post = finite_posterior(z, gamma, atoms, log_w)
        moms = raw_moments_from_posterior(post, atoms, order=3)
        nxt = np.zeros_like(p)
        v = np.maximum(moms[1] - moms[0] * moms[0], 0.0)
        mean_k = h * np.maximum(moms[0], 0.0)
        var_k = mean_k + (h * h) * v
        if kernel == "exact":
            rates = h * atoms
            kmax = batch_rates_kmax(rates, limit=2500)
            base, _ = pois_batch(rates, kmax)
            q = post @ base
            tail = np.clip(1.0 - q.sum(axis=1), 0.0, None)
            fb = np.zeros(z.shape[0], dtype=bool)
        else:
            if kernel == "twopois":
                tp = two_point(moms[0], moms[1], moms[2], clamp=(version == "stabilized"))
                x2 = np.nan_to_num(np.asarray(tp["x2"], dtype=np.float64), nan=0.0)
                mean_k = np.maximum(mean_k, h * np.maximum(x2, 0.0))
                var_k = np.maximum(var_k, mean_k)
            kmax = kmax_of(float(np.nanmax(mean_k)), float(np.nanmax(var_k)), limit=2500)
            q, tail, fb = kernel_q_batch(kernel, version, moms[0], moms[1], moms[2], h, kmax)
            bad_mass = float(np.dot(p_slice, fb.astype(np.float64)))
            if version == "ideal" and kernel == "twopois" and bad_mass > 1e-8:
                invalid_ideal += bad_mass
                return {
                    "p": p,
                    "lost": lost,
                    "cap": cap,
                    "h": h,
                    "invalid_ideal_mass": invalid_ideal,
                    "fallback_mass": fb_mass,
                    "seen_mass": seen,
                    "aborted": True,
                }
        step_mass = float(p_slice.sum())
        seen += step_mass
        fb_mass += float(np.dot(p_slice, fb.astype(np.float64)))
        lost += transport_slice(nxt, p_slice, q, tail, lo)
        p = nxt
    return {
        "p": p,
        "lost": lost,
        "cap": cap,
        "h": h,
        "invalid_ideal_mass": invalid_ideal,
        "fallback_mass": fb_mass,
        "seen_mass": seen,
        "aborted": False,
    }


def exact_marginal_bounds(atoms, weights, t_steps, gmax):
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    h = float(gmax) / float(t_steps)
    cap = endpoint_cap_finite(atoms, weights, gmax)
    log_w = np.log(weights)
    ks = np.arange(cap + 1)
    ev = 0.0
    eabs3 = 0.0
    ec4 = 0.0
    eabs4 = 0.0
    ex4 = float(np.dot(weights, atoms ** 4))
    for step in range(int(t_steps)):
        gamma = step * h
        if gamma <= 0.0:
            pmf = np.zeros(cap + 1, dtype=np.float64)
            pmf[0] = 1.0
        else:
            pmf, _ = finite_endpoint_pmf(atoms, weights, gamma, cap)
        post = finite_posterior(ks, gamma, atoms, log_w)
        m1, m2, m3, m4 = raw_moments_from_posterior(post, atoms, order=4)
        v, _c3, _c4 = central_moments(m1, m2, m3, m4)
        delta3, delta4 = kernel_residuals(m1, m2, m3, m4)
        ev += float(np.dot(pmf, v))
        eabs3 += float(np.dot(pmf, np.abs(delta3)))
        ec4 += float(np.dot(pmf, delta4))
        eabs4 += float(np.dot(pmf, np.abs(delta4)))
    return {
        "h": h,
        "E_sum_v": ev,
        "E_sum_abs_delta3": eabs3,
        "E_sum_delta4": ec4,
        "E_sum_abs_delta4": eabs4,
        "E_X4": ex4,
        "bound_poisson": (h ** 2) * ev,
        "bound_nb": (2.0 / 3.0) * (h ** 3) * eabs3 + (7.0 / 3.0) * ex4 * (h ** 4) * float(t_steps),
        "bound_twopois_signed": (1.0 / 3.0) * (h ** 4) * ec4,
        "bound_twopois_abs": (1.0 / 3.0) * (h ** 4) * eabs4,
    }


def wd_window(p, q):
    n = max(p.size, q.size)
    pp = np.zeros(n, dtype=np.float64)
    qq = np.zeros(n, dtype=np.float64)
    pp[: p.size] = p
    qq[: q.size] = q
    return float(np.abs(np.cumsum(pp) - np.cumsum(qq)).sum())


def self_check():
    atoms = np.asarray([0.2, 0.8])
    weights = np.asarray([0.5, 0.5])
    m1 = float(np.dot(weights, atoms))
    m2 = float(np.dot(weights, atoms ** 2))
    m3 = float(np.dot(weights, atoms ** 3))
    tp = two_point(m1, m2, m3, clamp=False)
    x1 = float(np.asarray(tp["x1"]))
    x2 = float(np.asarray(tp["x2"]))
    if abs(min(x1, x2) - 0.2) > 1e-8 or abs(max(x1, x2) - 0.8) > 1e-8:
        raise SystemExit(f"two-point atoms drifted {x1} {x2}")
    post, xs, moms = moments_at(
        {"kind": "finite", "atoms": atoms, "weights": weights},
        0,
        0.0,
    )
    got, flags, _ = local_compare("finite", post, xs, 0, 0.0, 0.3, 0.1, moms, "twopois", "ideal")
    if got is None or got["tv_upper"] > 1e-8:
        raise SystemExit(f"two-atom TwoPois control failed {got}")
    moms = gamma_posterior_moments([2.0], 1.0, rate0=0.1, order=4)
    moms = [float(m[0]) for m in moms]
    got, flags, _ = local_compare("gamma", None, None, 2, 1.0, 0.25, 0.1, moms, "nb", "ideal")
    if got is None or got["tv_upper"] > 1e-8:
        raise SystemExit(f"gamma NB control failed {got} flags={flags}")
    out = dp_finite(np.asarray([0.01, 0.5, 1.0]), np.asarray([1.0, 1.0, 1.0]) / 3.0, 20, 100.0, "exact", "ideal")
    exact, exact_tail = finite_endpoint_pmf(np.asarray([0.01, 0.5, 1.0]), np.ones(3) / 3.0, 100.0, out["cap"])
    window, _, upper = tv_parts(exact, exact_tail, out["p"], out["lost"])
    if upper > 1e-8:
        raise SystemExit(f"DP exact control failed tv={upper} window={window} lost={out['lost']}")
    return True
