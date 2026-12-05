"""Fixed task table for the 2026-12-03 count round."""

from pathlib import Path


REPO = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments")
DATA = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later")
RUN = REPO / "runs/audited_v1/count_round_20261203"
PHASE0 = REPO / "runs/audited_v1/count_stability_phase0"
EXTERNAL = REPO / "runs/audited_v1/e_external"
PILOT = REPO / "runs/audited_v1/count_mean_pilot/20newsgroups/s0"

SPLIT_SEED = 20261203
STREAM_SEED = 20261203
BANK_VIEWS = 1024
REFERENCE_CAP = 2048
WIDTH = 128
BATCH = 64
GAMMA_MAX = 100.0
LR_CANDIDATES = (3e-5, 1e-4, 3e-4)
MAIN_SEEDS = (0, 1, 2)
EXTRA_SEEDS = (3, 4)
SAMPLE_CAPS = {
    "20newsgroups": 6_400_000,
    "dentate_gyrus": 1_280_000,
    "onek1k": 12_800_000,
}
PRIMARY_NFE = (64, 256)
EXTENDED_NFE = (128, 512, 1024)
ROLLOUT_PATHS = 256
ROLLOUT_STEPS = (20, 100)
PRIOR_RATIO = (0.5, 2.0)
EARLY_RELATIVE = 1e-4
EARLY_MIN_VALIDATIONS = 10
EARLY_PATIENCE = 20
VAL_EVERY_UPDATES = 1000
VAL_EVERY_SECONDS = 300
CHECKPOINT_EVERY_SECONDS = 600
STOP_NEW_TRIALS_HOURS = 64
CHECKPOINT_HOURS = 70

OURS = {
    "G01": ("20newsgroups", "softplus_fixed_mse"),
    "G02": ("20newsgroups", "log_full_poisson_bregman"),
    "G03": ("dentate_gyrus", "softplus_fixed_mse"),
    "G04": ("dentate_gyrus", "log_full_poisson_bregman"),
    "G05": ("onek1k", "softplus_fixed_mse"),
    "G06": ("onek1k", "log_full_poisson_bregman"),
}
G10_KINDS = (
    "log_decoded_fixed_mse",
    "log_full_poisson_bregman_c1",
    "log_full_poisson_bregman_gamma0",
)
TASKS = ("G01", "G02", "G03", "G04", "G05", "G06", "G07", "G08", "G09", "G10")


def updates_for(dataset, batch):
    return int(SAMPLE_CAPS[dataset] // int(batch))


def screen_updates(formal_updates):
    return int(min(10000, int(formal_updates) // 5))


def task_dataset(task):
    if task in OURS:
        return OURS[task][0]
    if task == "G07" or task == "G10":
        return "20newsgroups"
    if task == "G08":
        return "dentate_gyrus"
    if task == "G09":
        return "onek1k"
    raise KeyError(task)


def countfm_batch(dataset):
    return 64 if dataset == "20newsgroups" else 32
