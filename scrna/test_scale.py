import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def test_scale_identity():
    rng = np.random.default_rng(0)
    x = rng.poisson(3.0, size=(1000, 8)).astype(np.float64)
    s = float(np.quantile(x[x > 0], 0.99))
    y = x / s
    gamma = 4.0
    lam = s * gamma
    left = gamma * x
    right = lam * y
    if not np.allclose(left, right):
        raise SystemExit("Poisson intensity is not invariant under Y=X/s, lambda=s*gamma")
    raw_moment = x ** 2
    scaled = (y ** 2) * (s ** 2)
    if not np.allclose(raw_moment, scaled):
        raise SystemExit("second moment scaling failed")
    print("scale identity ok", "s", s, "lambda", lam)


if __name__ == "__main__":
    test_scale_identity()
