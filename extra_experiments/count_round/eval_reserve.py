"""Sample already-trained Count-FM reserve seeds. Does not train."""

import argparse

import torch

from count_round.countfm import build_network
from count_round.data import CountSplit
from count_round.worker import _countfm_eval

JOBS = {
    "G07": ("20newsgroups", "poisson_train_word_mean", 12.0),
    "G08": ("dentate_gyrus", "poisson_1", 50.0),
    "G09": ("onek1k", "poisson_1", 50.0),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=tuple(JOBS))
    parser.add_argument("--seeds", default="3,4")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    dataset, mode, cap = JOBS[args.task]
    device = torch.device("cuda")
    data = CountSplit(dataset)
    batch = 32 if dataset == "20newsgroups" else 8
    from count_round.plan import RUN

    for seed in [int(part) for part in args.seeds.split(",") if part]:
        directory = RUN / args.task / "formal" / f"s{seed}"
        checkpoint = directory / "checkpoint_best.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"missing {checkpoint}")
        net, _spec = build_network(dataset, data.dim, device, cap)
        blob = torch.load(checkpoint, map_location=device, weights_only=False)
        net.load_state_dict(blob["state_dict"])
        _countfm_eval(net, data, mode, directory / "eval", seed, (64, 256), device, batch)
    print({"task": args.task, "seeds": args.seeds, "status": "eval_done"}, flush=True)


if __name__ == "__main__":
    main()
