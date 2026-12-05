"""Count-FM reserves that sit outside the finished G07-G09 formal loop.

cap12 and gene_mean are separate from-scratch runs. They are not crossed:
cap 12 keeps Poisson(1), and the gene-mean source keeps the native log_cap 50.
"""

import argparse
import hashlib
import json
import signal
import traceback

import numpy as np
import torch

from count_round.countfm import build_network, make_optimizer, numeric_cap_check, train_countfm
from count_round.data import CountSplit
from count_round.plan import EXTENDED_NFE, EXTRA_SEEDS, MAIN_SEEDS, PRIMARY_NFE, RUN, countfm_batch, updates_for
from count_round.store import write_json
from count_round.worker import CLOCK, DONE, _countfm_eval, _defer, _done, _generator, _source_only, extended_countfm


FORMAL = {
    "G07": ("20newsgroups", "poisson_train_word_mean", 12.0),
    "G08": ("dentate_gyrus", "poisson_1", 50.0),
    "G09": ("onek1k", "poisson_1", 50.0),
}
VARIANTS = {
    "cap12": {
        "source_mode": "poisson_1",
        "log_cap": 12.0,
        "row": "cap12 sensitivity",
        "note": "From-scratch log_cap 12 and Poisson(1), same sample budget and minibatch seed as the formal cap-50 run. Not selected on test.",
    },
    "gene_mean": {
        "source_mode": "poisson_train_word_mean",
        "log_cap": 50.0,
        "row": "optimized-source adapter",
        "note": "From-scratch Poisson(E_train[X_j]) at native log_cap 50. Not a resample of the Poisson(1) checkpoint.",
    },
}
DATASETS = {"G08": "dentate_gyrus", "G09": "onek1k"}


def _lambda_record(data, mode):
    array = np.ascontiguousarray(data.mean_x, dtype=np.float64)
    return {
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "dim": int(array.shape[0]),
        "sum": float(array.sum()),
        "used_as_poisson_source": mode == "poisson_train_word_mean",
        "source_mode": mode,
    }


def train_variant(task, variant, device):
    spec = VARIANTS[variant]
    dataset = DATASETS[task]
    data = CountSplit(dataset)
    root = RUN / task / variant
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "protocol.json", {
        **spec,
        "dataset": dataset,
        "seeds": list(MAIN_SEEDS) + list(EXTRA_SEEDS),
        "extra_seeds": "3 and 4 start only before the 64h new-trial cutoff",
        "nfe_primary": list(PRIMARY_NFE),
        "nfe_extended": list(EXTENDED_NFE),
        "sample_cap": int(updates_for(dataset, countfm_batch(dataset)) * countfm_batch(dataset)),
    })
    write_json(root / "lambda_train_mean.json", _lambda_record(data, spec["source_mode"]))
    check_path = root / "cap_check.json"
    if not check_path.is_file():
        report = numeric_cap_check(data, device, log_cap=spec["log_cap"], source_mode=spec["source_mode"])
        write_json(check_path, report)
    report = json.loads(check_path.read_text())
    if not report["finite"]:
        write_json(root / "blocked.json", {"status": "blocked", "reason": "numeric_check_failed"})
        raise SystemExit(f"{task} {variant} numeric check failed")
    _source_only(data, spec["source_mode"], root / "source_only", device)
    batch = countfm_batch(dataset)
    formal_updates = updates_for(dataset, batch)
    sample_batch = 8
    for seed in (*MAIN_SEEDS, *EXTRA_SEEDS):
        directory = root / f"s{seed}"
        if not _done(directory):
            if not CLOCK.allow_new_trial() and not (directory / "checkpoint_last.pt").is_file():
                _defer(directory, "sensitivity_not_started")
                continue
            net, built = build_network(dataset, data.dim, device, spec["log_cap"])
            write_json(directory / "config.json", {
                **built,
                **spec,
                "batch": batch,
                "updates": formal_updates,
                "parameters": int(sum(p.numel() for p in net.parameters())),
                "minibatch_generator": f"numpy Generator({seed}), same stream as formal s{seed}",
            })
            optimizer = make_optimizer(net, built)
            status = train_countfm(
                directory, net, optimizer, data, _generator(seed), device, CLOCK, formal_updates, spec["source_mode"], batch
            )
            if status not in DONE:
                continue
        checkpoint = directory / "checkpoint_best.pt"
        if not checkpoint.is_file():
            continue
        net, _built = build_network(dataset, data.dim, device, spec["log_cap"])
        blob = torch.load(checkpoint, map_location=device, weights_only=False)
        net.load_state_dict(blob["state_dict"])
        _countfm_eval(
            net, data, spec["source_mode"], directory / "eval", seed, PRIMARY_NFE, device, sample_batch,
            extra={"row": spec["row"], "log_cap": spec["log_cap"]},
        )
    extended_countfm(task, dataset, spec["source_mode"], spec["log_cap"], device, seeds=(*MAIN_SEEDS, *EXTRA_SEEDS), root=root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", choices=("extended", "sensitivity"), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--variant", choices=tuple(VARIANTS))
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, lambda *_args: CLOCK.request_stop("usr1"))
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    print({"job": args.job, "task": args.task, "variant": args.variant, "device": torch.cuda.get_device_name(0)}, flush=True)
    try:
        if args.job == "extended":
            dataset, mode, cap = FORMAL[args.task]
            extended_countfm(args.task, dataset, mode, cap, device)
        else:
            if args.variant is None or args.task not in DATASETS:
                raise SystemExit("sensitivity needs G08 or G09 and --variant cap12 or gene_mean")
            train_variant(args.task, args.variant, device)
    except Exception:
        failed = RUN / args.task / (args.variant or "formal") / "reserve_failure.json"
        failed.parent.mkdir(parents=True, exist_ok=True)
        write_json(failed, {"status": "failed", "job": args.job, "variant": args.variant, "traceback": traceback.format_exc()})
        raise
    print({"job": args.job, "task": args.task, "variant": args.variant, "status": "finished"}, flush=True)


if __name__ == "__main__":
    main()
