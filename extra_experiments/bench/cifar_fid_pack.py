import argparse
import subprocess
import sys
from pathlib import Path

from bench.common import ROOT


def parse_tasks(text):
    text = text.replace("|", ";").replace("\n", ";")
    rows = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        if len(bits) not in (2, 3, 4):
            raise SystemExit(f"bad task {part}; want ckpt:steps[:power[:gamma]]")
        ckpt = bits[0]
        steps = int(bits[1])
        power = float(bits[2]) if len(bits) >= 3 else 2.0
        gamma = float(bits[3]) if len(bits) >= 4 else 100.0
        rows.append((ckpt, steps, power, gamma))
    return rows


def load_tasks(args):
    if args.tasks_file:
        return parse_tasks(Path(args.tasks_file).read_text())
    if args.tasks:
        return parse_tasks(args.tasks)
    raise SystemExit("need --tasks or --tasks-file")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="")
    p.add_argument("--tasks-file", default="")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--sample-seed", type=int, default=10000)
    p.add_argument("--decoder", choices=("terminal_mean", "raw"), default="terminal_mean")
    p.add_argument("--output", default=str(ROOT / "runs/audited_v1/b2_cifar_fid10k"))
    args = p.parse_args()
    tasks = load_tasks(args)
    print(f"pack_n={len(tasks)}", flush=True)
    for index, (ckpt, steps, power, gamma) in enumerate(tasks):
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "bench.cifar_fid10k",
            "--checkpoint",
            ckpt,
            "--steps",
            str(steps),
            "--n",
            str(args.n),
            "--batch",
            str(args.batch),
            "--gamma-max",
            str(gamma),
            "--power",
            str(power),
            "--sample-seed",
            str(args.sample_seed),
            "--decoder",
            args.decoder,
            "--output",
            args.output,
        ]
        print(f"[{index + 1}/{len(tasks)}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, cwd=str(ROOT))
    print("pack_done", flush=True)


if __name__ == "__main__":
    main()
