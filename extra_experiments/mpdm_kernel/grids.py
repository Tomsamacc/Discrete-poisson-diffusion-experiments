"""Physical exposure grids. Training's gamma law is a separate configuration."""

import numpy as np


def shifted_log_100_v1(steps, terminal=100.0):
    """gamma_i = terminal * (1000**(i/N) - 1) / (1000 - 1), i = 0..N."""
    index = np.arange(int(steps) + 1, dtype=np.float64)
    grid = float(terminal) * (np.power(1000.0, index / float(steps)) - 1.0) / (1000.0 - 1.0)
    grid[0] = 0.0
    grid[-1] = float(terminal)
    return grid


def constant_grid(steps, terminal=100.0):
    return np.linspace(0.0, float(terminal), int(steps) + 1, dtype=np.float64)


def quadratic_grid(steps, terminal=100.0):
    index = np.arange(int(steps) + 1, dtype=np.float64) / float(steps)
    grid = float(terminal) * np.square(index)
    grid[0] = 0.0
    grid[-1] = float(terminal)
    return grid


def paper_gamma_grid(steps, terminal=100.0, offset=5.0):
    """gamma_i = offset * ((1 + terminal/offset)**(i/N) - 1)."""
    index = np.arange(int(steps) + 1, dtype=np.float64)
    grid = float(offset) * (np.power(1.0 + float(terminal) / float(offset), index / float(steps)) - 1.0)
    grid[0] = 0.0
    return grid


def grid_by_name(name, steps, terminal=100.0):
    if name == "shifted_log_100_v1":
        return shifted_log_100_v1(steps, terminal)
    if name == "constant":
        return constant_grid(steps, terminal)
    if name == "quadratic":
        return quadratic_grid(steps, terminal)
    if name == "paper_log_offset5":
        return paper_gamma_grid(steps, terminal, 5.0)
    raise KeyError(name)
