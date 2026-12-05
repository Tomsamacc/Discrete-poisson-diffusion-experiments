import argparse
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch


def _install_ot_stub():
    try:
        import ot  # noqa: F401

        return
    except Exception:
        pass
    stub = types.ModuleType("ot")

    def unif(n):
        return np.ones(int(n), dtype=np.float64) / float(n)

    def emd(a, b, m):
        raise RuntimeError("POT unavailable; use ot_cost=none")

    stub.unif = unif
    stub.emd = emd
    sys.modules["ot"] = stub


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("/home/tomsama/scratch/itdpdm/datasets/countfm_toy/data.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20000)
    p.add_argument("--sample-steps", type=int, default=1000)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    _install_ot_stub()
    sys.path.insert(0, "/home/tomsama/scratch/count-flow-matching")
    from count_fm.training import CountFM_train
    from count_fm.sampling import sample_euler
    from count_fm.models import MLP, MLP_rate
    from bench.count2d_run import eval_metrics

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("cuda required")
    torch.manual_seed(args.seed)
    data = np.load(args.data)
    x_train = data["x_train"]
    d = int(x_train.shape[1])
    c_max = int(x_train.max()) + 2
    net = MLP_rate(MLP(dim=d, out_dim=2 * d, w=32, time_varying=True)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    net, _ = CountFM_train(
        torch.as_tensor(x_train),
        net,
        optimizer,
        num_epochs=args.epochs,
        batch_size=1024,
        device=device,
        separate_heads=False,
        x0_mode="uniform",
        ot_cost="none",
        C_max=c_max,
        eps_t=1e-4,
        eps_log=1e-8,
        loss_mode="poisson",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "C_max": c_max,
            "dim": d,
            "hidden": 32,
            "epochs": args.epochs,
            "seed": args.seed,
            "parameters": int(sum(p.numel() for p in net.parameters())),
        },
        args.out / "checkpoint.pt",
    )
    torch.manual_seed(20260321)
    source = torch.randint(0, c_max + 1, (args.samples, d), device=device).float()
    generated, _ = sample_euler(
        net,
        n_step=args.sample_steps,
        x0=source,
        device=device,
        eps_t=1e-4,
        eps_log=1e-8,
        separate_heads=False,
    )
    gen = np.rint(generated.detach().cpu().numpy()).astype(np.int64)
    np.save(args.out / "generated.npy", gen)
    ref = data["x_reference"]
    metrics = eval_metrics(gen.astype(np.float64), ref.astype(np.float64))
    payload = {
        "method": "countfm",
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "sample_steps": int(args.sample_steps),
        "samples": int(gen.shape[0]),
        "metrics": metrics,
        "gen_mean": gen.mean(0).tolist(),
        "gen_var": gen.var(0).tolist(),
        "sample_sha256": hashlib.sha256(np.ascontiguousarray(gen).tobytes()).hexdigest(),
        "parameters": int(sum(p.numel() for p in net.parameters())),
        "ot_cost": "none",
        "implementation_note": "POT stubbed when unavailable; ot_cost=none so EMD unused",
    }
    (args.out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out / "completed.json").write_text(json.dumps({"status": "completed"}) + "\n")
    print(json.dumps({"output": str(args.out), "W2_mean": metrics["W2_mean"], "MMD2_RBF_mean": metrics["MMD2_RBF_mean"]}, sort_keys=True))


if __name__ == "__main__":
    main()
