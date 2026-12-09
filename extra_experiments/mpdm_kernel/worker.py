"""One allocation for one MPDM package. Existing count and CIFAR jobs are not touched."""

import argparse
import traceback

import torch

from mpdm_kernel.io import write_json
from mpdm_kernel.oracle import run_m1, run_m2
from mpdm_kernel.selfcheck import run as run_selfcheck
from mpdm_kernel.spec import RUN, STOP_HOURS, STOP_NEW_STAGE_HOURS
from mpdm_kernel.io import Clock


def _clock():
    import signal

    clock = Clock(STOP_HOURS, STOP_NEW_STAGE_HOURS)
    signal.signal(signal.SIGUSR1, lambda *_args: clock.request_stop("usr1"))
    return clock


def _require_success(status):
    if status not in {"completed", "early_stopped"}:
        raise SystemExit(f"required_stage_failed:{status}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, choices=("cpu", "prepare", "toy", "image", "meanonly", "eval"))
    parser.add_argument("--adapter", choices=("A", "B"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        if args.job == "cpu":
            run_selfcheck()
            run_m1(RUN / "m1_gamma")
            run_m2(RUN / "m2_oracle")
            return
        if args.job == "prepare":
            from mpdm_kernel.prepare_brainweb import prepare

            prepare()
            return
        if not torch.cuda.is_available():
            raise SystemExit("cuda required")
        device = torch.device("cuda")
        clock = _clock()
        torch.cuda.reset_peak_memory_stats()
        from mpdm_kernel.evaluate import evaluate_image, evaluate_toy

        if args.job == "toy":
            from mpdm_kernel.train import train_toy

            status = train_toy(args.adapter, clock, device)
            _require_success(status)
            _require_success(evaluate_toy(args.adapter, device, clock))
            print({"toy": args.adapter, "status": status}, flush=True)
            return
        if args.job == "eval":
            if args.adapter is None:
                for adapter in ("A", "B"):
                    _require_success(evaluate_toy(adapter, device, clock))
            else:
                _require_success(evaluate_image(args.adapter, int(args.seed), device, clock, steps=(32, 64, 128, 256, 512)))
            return
        from mpdm_kernel.prepare_brainweb import DATA
        from mpdm_kernel.train import train_image, train_mean_only

        if not (DATA / "manifest.json").is_file():
            raise SystemExit("BrainWeb manifest is missing")
        if args.job == "image":
            status = train_image(args.adapter, int(args.seed), clock, device, DATA)
            _require_success(status)
            _require_success(evaluate_image(args.adapter, int(args.seed), device, clock, steps=(128,)))
        else:
            status = train_mean_only(clock, device, DATA)
            _require_success(status)
            for adapter in ("A", "B"):
                base = DATA.parents[0] / "meanonly" / adapter / "s0"
                for name in ("checkpoint_examples_matched.pt", "checkpoint_time_matched.pt"):
                    checkpoint_path = base / name
                    if checkpoint_path.is_file():
                        _require_success(evaluate_image(
                            adapter, 0, device, clock, steps=(128,),
                            root=base, checkpoint_path=checkpoint_path,
                            eval_dirname="eval_" + name.replace(".pt", ""),
                        ))
        print({"job": args.job, "adapter": args.adapter, "seed": args.seed, "status": status}, flush=True)
    except Exception:
        failed = RUN / "failures" / f"{args.job}_{args.adapter}_{args.seed}.json"
        write_json(failed, {"status": "failed", "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
