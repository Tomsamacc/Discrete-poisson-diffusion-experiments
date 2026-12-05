"""Measure real update throughput, including one save/resume cycle."""

import time

import numpy as np
import torch

from count_round.data import CountSplit
from count_round.clock import Clock
from count_round.plan import RUN
from count_round.store import write_json
from count_round.train import new_mean_model, train_stage


def _time_updates(data, updates, directory):
    device = torch.device("cuda")
    clock = Clock()
    model, optimizer = new_mean_model(data, "softplus_fixed_mse", device, 0, 1e-4)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.time()
    status = train_stage(directory, model, optimizer, data, np.random.default_rng(0), device, clock, updates, "smoke")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - started
    return {"status": status, "seconds": elapsed, "seconds_per_update": elapsed / float(updates), "updates": int(updates)}


def main():
    if not torch.cuda.is_available():
        raise SystemExit("cuda required")
    root = RUN / "smoke"
    root.mkdir(parents=True, exist_ok=True)
    news = CountSplit("20newsgroups")
    first = _time_updates(news, 100, root / "news_resume")
    second_model, second_optimizer = new_mean_model(news, "softplus_fixed_mse", torch.device("cuda"), 0, 1e-4)
    continued = train_stage(
        root / "news_resume",
        second_model,
        second_optimizer,
        news,
        np.random.default_rng(0),
        torch.device("cuda"),
        Clock(),
        200,
        "smoke",
    )
    blob = torch.load(root / "news_resume" / "checkpoint_last.pt", map_location="cpu", weights_only=False)
    if int(blob["step"]) < 200:
        raise RuntimeError(f"resume did not continue, step={blob['step']}")
    rows = {"20newsgroups_resume": {**first, "continued_status": continued, "resumed_step": int(blob["step"])}}
    for name, updates in (("dentate_gyrus", 50), ("onek1k", 50)):
        started = time.time()
        data = CountSplit(name)
        load_seconds = time.time() - started
        measured = _time_updates(data, updates, root / name)
        measured["load_seconds"] = load_seconds
        rows[name] = measured
        print(measured, flush=True)
    write_json(RUN / "budget_estimate.json", {
        "measurements": rows,
        "note": "Seconds per update include validation. They are measurements, not a promise that every card runs 48 hours.",
    })
    print({"smoke": "passed", "resumed_step": int(blob["step"])}, flush=True)


if __name__ == "__main__":
    main()
