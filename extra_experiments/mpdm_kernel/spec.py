"""Fixed protocol constants for the 2026-12-04 kernel comparison."""

import math
from pathlib import Path


REPO = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments")
RUN = REPO / "runs/mpdm_kernel_comparison_v1"
UNET_FILE = Path("/home/tomsama/scratch/itdpdm/refs/ITdiffusion/utilsitd/unet.py")
NN_FILE = Path("/home/tomsama/scratch/itdpdm/refs/ITdiffusion/utilsitd/nn.py")

GMIN = math.exp(-7.0)
TERMINAL = 100.0
ANCHOR_PROBABILITY = 1.0 / 32.0
LOG_GAMMA_RANGE = (-7.0, 7.0)
WEIGHT_NORMALIZER = (math.exp(7.0) - math.exp(-7.0)) / 14.0
COMPONENTS = (
    ((16.0, 16.0), (16.0, 16.0)),
    ((64.0, 64.0), (16.0, 16.0)),
    ((16.0, 64.0), (16.0, 16.0)),
    ((64.0, 16.0), (16.0, 16.0)),
    ((20.0, 20.0), (8.0, 8.0)),
)
PRIOR_MEAN = (2.5, 2.5)
TOY_HIDDEN = 128
TOY_TRUNK_PARAMETERS = 626688
TOY_TOTAL_PARAMETERS = 627462
TOY_UPDATES = 100_000
TOY_PILOT_UPDATES = 2_000
TOY_BATCH = 1024
TOY_VAL = 20_000
TOY_TEST = 20_000
IMAGE_EPOCHS = 3500
IMAGE_WARMUP_EPOCHS = 500
IMAGE_VAL_EVERY = 10
IMAGE_PATIENCE_CHECKS = 20
IMAGE_BATCH = 32
IMAGE_MICROBATCH = 2
IMAGE_ACCUMULATION = 16
STOP_NEW_STAGE_HOURS = 64.0
STOP_HOURS = 70.0
FDG_DENOMINATOR = 128.0
SPLIT_SEED = 20261204
EVAL_N = (16, 32, 64, 128, 256, 512)
GEN_N = (32, 128, 512)
PAPER_N = (64, 1024)
POSTERIOR_A = (0.6, 3.0)
DENOISE_A = (1.0, 5.0)
READOUTS = ("state", "last", "terminal")
KERNELS = ("poisson", "nb", "twopois")
ADAPTERS = ("A", "B")
SUBJECTS = (4, 5, 6, 18, 20, 38, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54)
