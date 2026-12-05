"""Closed-form Gamma and five-component mixture moments."""

import math

import numpy as np
from scipy.special import gammaln

from mpdm_kernel.spec import COMPONENTS, PRIOR_MEAN


def rising_moment(shape, rate, order):
    moment = np.ones_like(np.asarray(shape, dtype=np.float64), dtype=np.float64)
    rate = np.asarray(rate, dtype=np.float64)
    shape = np.asarray(shape, dtype=np.float64)
    for index in range(int(order)):
        moment = moment * (shape + float(index)) / rate
    return moment


def gamma_posterior_moments(count, exposure, shape=3.0, rate=5.0, orders=(1, 2, 3)):
    posterior_shape = float(shape) + np.asarray(count, dtype=np.float64)
    posterior_rate = float(rate) + np.asarray(exposure, dtype=np.float64)
    return {int(order): rising_moment(posterior_shape, posterior_rate, order) for order in orders}


def nb_log_pmf(count, successes, probability):
    count = np.asarray(count, dtype=np.float64)
    successes = np.asarray(successes, dtype=np.float64)
    probability = np.asarray(probability, dtype=np.float64)
    return (
        gammaln(count + successes)
        - gammaln(successes)
        - gammaln(count + 1.0)
        + successes * np.log(probability)
        + count * np.log1p(-probability)
    )


def component_tables():
    alpha = np.asarray([item[0] for item in COMPONENTS], dtype=np.float64)
    beta = np.asarray([item[1] for item in COMPONENTS], dtype=np.float64)
    return alpha, beta


def mixture_log_weights(count, exposure):
    """count (..., 2), exposure broadcastable. Returns log weights (5, ...)."""
    count = np.asarray(count, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    alpha, beta = component_tables()
    logs = []
    for index in range(alpha.shape[0]):
        total = np.zeros(np.broadcast(count[..., 0], exposure).shape, dtype=np.float64)
        total = total + math.log(0.2)
        for axis in range(2):
            updated = alpha[index, axis] + count[..., axis]
            total = (
                total
                + gammaln(updated)
                - gammaln(alpha[index, axis])
                + alpha[index, axis] * math.log(beta[index, axis])
                - updated * np.log(beta[index, axis] + exposure)
            )
        logs.append(total)
    stacked = np.stack(logs, axis=0)
    peak = np.max(stacked, axis=0, keepdims=True)
    return stacked - peak - np.log(np.sum(np.exp(stacked - peak), axis=0, keepdims=True))


def mixture_moments(count, exposure, orders=(1, 2, 3)):
    count = np.asarray(count, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    log_weight = mixture_log_weights(count, exposure)
    alpha, beta = component_tables()
    out = {}
    for order in orders:
        moment = np.zeros(count.shape, dtype=np.float64)
        for index in range(alpha.shape[0]):
            weight = np.exp(log_weight[index])
            for axis in range(2):
                shape = alpha[index, axis] + count[..., axis]
                rate = beta[index, axis] + exposure
                moment[..., axis] += weight * rising_moment(shape, rate, order)
        out[int(order)] = moment
    return out


def prior_power_mean(order):
    alpha, beta = component_tables()
    moment = np.zeros(2, dtype=np.float64)
    for index in range(alpha.shape[0]):
        for axis in range(2):
            moment[axis] += rising_moment(alpha[index, axis], beta[index, axis], order)
    return moment / float(alpha.shape[0])


def loss_scales():
    scales = {}
    for order in (1, 2, 3):
        scales[order] = np.sqrt(prior_power_mean(2 * order))
    return scales


def prior_mean():
    return np.asarray(PRIOR_MEAN, dtype=np.float64)


def sample_mixture(generator, count, component=None):
    """One shared component per vector, then independent Gamma coordinates."""
    alpha, beta = component_tables()
    if component is None:
        component = generator.integers(0, alpha.shape[0], size=int(count))
    component = np.asarray(component, dtype=np.int64)
    shape = alpha[component]
    scale = 1.0 / beta[component]
    return generator.gamma(shape, scale).astype(np.float64), component


def exact_vector_increment(generator, count, exposure, step, number):
    """Posterior component is shared by the two coordinates."""
    weights = np.exp(mixture_log_weights(count, exposure))
    if weights.ndim == 1:
        component = generator.choice(weights.shape[0], size=int(number), p=weights)
        count = np.broadcast_to(np.asarray(count, dtype=np.float64), (int(number), 2))
        exposure = np.broadcast_to(np.asarray(exposure, dtype=np.float64), (int(number),))
    else:
        cumulative = np.cumsum(weights, axis=0)
        draw = generator.random(weights.shape[1])
        component = (cumulative < draw).sum(axis=0)
    alpha, beta = component_tables()
    shape = alpha[component] + np.asarray(count, dtype=np.float64)
    rate = beta[component] + np.asarray(exposure, dtype=np.float64).reshape(-1, 1)
    intensity = generator.gamma(shape, 1.0 / rate)
    increment = generator.poisson(float(step) * intensity)
    return increment.astype(np.int64), intensity, component
