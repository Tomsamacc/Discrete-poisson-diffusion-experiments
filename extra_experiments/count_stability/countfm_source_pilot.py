"""Count-FM 20 Newsgroups pilot that changes only the source.

Loss, cap, backbone, and unit-jump sampler stay as in the current port.
The new source is an independent Poisson with lambda_j = mean_train(X_j).
Existing e_external checkpoints are not read or replaced.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from bench.count2d_matched import install_ot_stub


ROOT = Path("/home/tomsama/scratch/Discrete-poisson-diffusion-experiments")
DATA = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later/20newsgroups/x_train.npz")
OUT = ROOT / "runs/audited_v1/countfm_source_pilot/20newsgroups/s0"


def train_and_sample(steps, batch, n_sample, nfes, device):
    install_ot_stub()
    from count_fm.bridge import model_forward, model_loss, sample_rt, sample_xt
    from count_fm.sampling import sample_euler
    from bench.train_external_counts import build_net

    matrix = sparse.load_npz(DATA).tocsr()
    dim = int(matrix.shape[1])
    lam = np.asarray(matrix.mean(axis=0)).ravel().astype(np.float32)
    net, backbone, _, _ = build_net("20newsgroups", dim, device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    lam_t = torch.as_tensor(lam, device=device)
    n = int(matrix.shape[0])
    history = []
    for step in range(1, int(steps) + 1):
        choice = np.random.randint(0, n, size=min(int(batch), n))
        x1 = torch.as_tensor(np.asarray(matrix[choice].todense(), dtype=np.float32), device=device)
        x0 = torch.poisson(lam_t.expand_as(x1))
        t = torch.rand(x1.shape[0], 1, device=device) * (1.0 - 1e-4)
        xt = sample_xt(x0, x1, t)
        rates_star, idx_0 = sample_rt(xt, x1, t, 1e-4)
        rates_theta = model_forward(torch.cat([xt, t], dim=1), False, net, dim, idx_0)
        loss = model_loss("poisson", rates_theta, rates_star, 1e-8)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1, 250, 1000, 2000) or step == int(steps):
            history.append({"update": step, "loss": float(loss.detach())})
            print({"countfm_source": "poisson_train_mean", "update": step, "loss": history[-1]["loss"]}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "backbone": backbone,
            "x0_mode": "poisson_train_mean",
            "log_cap": 12.0,
            "loss_mode": "poisson",
            "lambda_j": lam,
            "updates": int(steps),
        },
        OUT / "checkpoint.pt",
    )
    samples = {}
    net.eval()
    for nfe in nfes:
        torch.manual_seed(10000)
        x0 = torch.poisson(lam_t.expand(int(n_sample), dim))
        with torch.no_grad():
            generated, _ = sample_euler(net, n_step=int(nfe), x0=x0, device=device, separate_heads=False)
        array = generated.detach().cpu().numpy()
        path = OUT / f"samples_nfe{nfe}_n{n_sample}.npy"
        np.save(path, array)
        floor = (x0 - nfe).clamp_min(0)
        samples[str(nfe)] = {
            "path": str(path),
            "source_total_mean": float(x0.sum(1).mean()),
            "terminal_total_mean": float(array.sum(1).mean()),
            "pathwise_floor_total_mean": float(floor.sum(1).mean()),
            "fraction_at_or_above_floor": float(np.mean(array >= floor.cpu().numpy())),
            "train_mean_library": float(lam.sum()),
        }
        print(samples[str(nfe)], flush=True)
    (OUT / "history.json").write_text(json.dumps({"loss": history, "samples": samples}, indent=2))
    (OUT / "completed.json").write_text(json.dumps({
        "status": "completed",
        "updates": int(steps),
        "source": "poisson_train_mean",
        "loss_mode": "poisson",
        "log_cap": 12.0,
        "changed_from_ported_uniform": ["source"],
    }))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    global OUT
    if args.smoke:
        OUT = Path("/tmp/countfm_source_smoke")
        args.updates = min(args.updates, 2)
        nfes = (4,)
        n_sample = 2
    else:
        nfes = (64, 256)
        n_sample = 16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    (OUT / "run_identity.json").write_text(json.dumps({
        "sha256": {str(script): hashlib.sha256(script.read_bytes()).hexdigest()},
    }, indent=2))
    if not args.smoke:
        from count_stability.source_only import evaluate_source
        evaluate_source()
    train_and_sample(args.updates, args.batch, n_sample, nfes, device)


if __name__ == "__main__":
    main()
