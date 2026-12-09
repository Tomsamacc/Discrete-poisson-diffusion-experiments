"""Retrain Count-FM on the processed real-count datasets.

scRNA uses the authors' chunked transformer. 20 Newsgroups uses their MLP.
Optimizer budget is a fixed step count, not hundreds of epochs over a million cells.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from bench.common import ROOT, atomic_json, git_identity, seed_all
from bench.count2d_matched import install_ot_stub
from bench.train_count_matrix import evaluate, json_ready, load_matrix


DATA = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later")
OUT = ROOT / "runs/audited_v1/e_external"


def epochs_for(n_data, batch, steps):
    per_epoch = max(1, (int(n_data) + int(batch) - 1) // int(batch))
    epochs = int(math.ceil(int(steps) / per_epoch))
    return epochs, epochs * per_epoch


def as_dense(matrix):
    if sparse.issparse(matrix):
        return np.asarray(matrix.toarray(), dtype=np.float32)
    return np.asarray(matrix, dtype=np.float32)


def build_net(dataset, dim, device):
    from count_fm.models import ChunkedAdaLNTransformer, ChunkedAdaLNTransformer_rate, MLP, MLP_rate

    if dataset == "20newsgroups":
        net = MLP_rate(MLP(dim=dim, out_dim=2 * dim, w=256, time_varying=True)).to(device)
        return net, "official_mlp_w256", "uniform", 1.0
    base = ChunkedAdaLNTransformer(
        dim=dim,
        out_dim=2 * dim,
        time_varying=True,
        d_model=256,
        depth=8,
        n_heads=8,
        chunk_size=128,
    ).to(device)
    net = ChunkedAdaLNTransformer_rate(base, log_cap=12.0).to(device)
    return net, "chunked_adaln_d256_depth8", "poisson", 1.0


def sample_euler_batched(net, n, steps, c_max, dim, device, seed, source_mode="poisson", lam0=1.0):
    """Draw the same source family recorded in training.

    scRNA checkpoints use Poisson(lam0), default lam0=1. Uniform is only used
    when the checkpoint itself was trained with source_mode uniform. c_max is
    the training support for that uniform source; it does not change Poisson.
    """
    from count_fm.sampling import sample_euler

    seed_all(seed)
    pieces = []
    left = int(n)
    mode = str(source_mode)
    rate = 1.0 if lam0 is None else float(lam0)
    while left > 0:
        b = min(16, left)
        if mode in {"poisson", "poisson_1"}:
            source = torch.poisson(torch.full((b, int(dim)), rate, device=device))
        elif mode == "uniform":
            source = torch.randint(0, int(c_max) + 1, (b, int(dim)), device=device).float()
        else:
            raise ValueError(mode)
        generated, _traj = sample_euler(
            net, n_step=int(steps), x0=source, device=device, separate_heads=False
        )
        pieces.append(torch.round(generated.float()).clamp_min(0).detach().cpu())
        left -= b
    return torch.cat(pieces, 0).numpy()


def train_seed(dataset, seed, steps, device):
    dest = OUT / dataset / f"s{seed}"
    if (dest / "completed.json").is_file():
        print(f"skip {dest}", flush=True)
        return
    train = load_matrix(DATA / dataset / ("x_train.npy" if dataset == "dentate_gyrus" else "x_train.npz"))
    test = load_matrix(DATA / dataset / ("x_test.npy" if dataset == "dentate_gyrus" else "x_test.npz"))
    x_train = as_dense(train)
    x_test = as_dense(test)
    dim = int(x_train.shape[1])
    c_max = int(np.max(x_train) + 2)
    test_c_max = int(np.max(x_test) + 2)
    batch = 64 if dataset == "20newsgroups" else 32
    ckpt = dest / "checkpoint.pt"
    if ckpt.is_file():
        print(f"resume {dataset} seed={seed}", flush=True)
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        net, backbone, x0_mode, lam0 = build_net(dataset, dim, device)
        net.load_state_dict(blob["state_dict"])
        record = blob
    else:
        install_ot_stub()
        from count_fm.training import CountFM_train

        seed_all(seed)
        net, backbone, x0_mode, lam0 = build_net(dataset, dim, device)
        epochs, actual = epochs_for(x_train.shape[0], batch, steps)
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        print(
            {"dataset": dataset, "seed": seed, "epochs": epochs, "steps": actual, "dim": dim, "c_max": c_max},
            flush=True,
        )
        net, _loss = CountFM_train(
            torch.as_tensor(x_train),
            net,
            opt,
            num_epochs=epochs,
            batch_size=batch,
            device=device,
            separate_heads=False,
            x0_mode=x0_mode,
            ot_cost="none",
            C_max=c_max,
            eps_t=1e-4,
            loss_mode="poisson",
            lam0_train=lam0,
        )
        record = {
            "state_dict": net.state_dict(),
            "backbone": backbone,
            "x0_mode": x0_mode,
            "epochs": epochs,
            "optimizer_steps": actual,
            "parameters": int(sum(p.numel() for p in net.parameters())),
            "c_max": c_max,
            "c_max_source": "train_max_plus_2",
            "test_c_max": test_c_max,
            "lam0": lam0,
        }
        dest.mkdir(parents=True, exist_ok=True)
        torch.save(record, ckpt)
    metrics = {}
    for nfe in (64, 256):
        print(f"sample {dataset} seed={seed} NFE={nfe}", flush=True)
        source_mode = record.get("x0_mode") or x0_mode
        source_lam = record.get("lam0", lam0)
        generated = sample_euler_batched(
            net, 256, nfe, c_max, dim, device, 10000 + seed, source_mode=source_mode, lam0=source_lam
        )
        reference = x_test[np.random.default_rng(seed).choice(x_test.shape[0], size=256, replace=False)]
        metrics[f"B{nfe}"] = evaluate(generated, reference)
    atomic_json(
        dest / "metrics.json",
        json_ready(
            {
                "method": "countfm",
                "dataset": dataset,
                "seed": int(seed),
                "backbone": record.get("backbone"),
                "x0_mode": record.get("x0_mode") or x0_mode,
                "sample_source_mode": record.get("x0_mode") or x0_mode,
                "lam0": record.get("lam0", lam0),
                "c_max": c_max,
                "c_max_source": "train_max_plus_2",
                "test_c_max": test_c_max,
                "ot_cost": "none",
                "parameters": record.get("parameters"),
                "optimizer_steps": record.get("optimizer_steps"),
                "kernels": metrics,
                "git": git_identity(),
            }
        ),
    )
    atomic_json(dest / "completed.json", {"status": "completed"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=("20newsgroups", "dentate_gyrus", "onek1k"))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--steps", type=int, default=10000)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    install_ot_stub()
    device = torch.device("cuda")
    for seed in [int(x) for x in args.seeds.split(",") if x]:
        train_seed(args.dataset, seed, args.steps, device)


if __name__ == "__main__":
    main()
