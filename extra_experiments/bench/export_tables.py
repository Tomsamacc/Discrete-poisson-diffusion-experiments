import csv
import json
from pathlib import Path

from bench.common import ROOT


TABLES = ROOT / "runs/audited_v1/tables"


def rows_from(path):
    return json.loads(Path(path).read_text())


def write_csv(name, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / name
    if not rows:
        path.write_text("")
        print({"table": name, "rows": 0})
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print({"table": name, "rows": len(rows), "path": str(path)})


def cifar_rows(root, protocol):
    rows = []
    for path in Path(root).glob("**/metrics.json"):
        payload = rows_from(path)
        config = payload.get("config") or {}
        results = payload.get("results") or {}
        for kernel, item in results.items():
            if not isinstance(item, dict) or "fid10000" not in item:
                continue
            rows.append(
                {
                    "protocol": protocol,
                    "checkpoint": config.get("checkpoint", ""),
                    "kernel": kernel,
                    "T": config.get("T"),
                    "power": config.get("power"),
                    "decoder": config.get("decoder"),
                    "n": item.get("n", config.get("n")),
                    "fid1000": item.get("fid1000"),
                    "fid10000": item.get("fid10000"),
                    "sample_wall_seconds": item.get("sample_wall_seconds"),
                    "fallback_fraction": (item.get("diagnostics") or {}).get("fallback_fraction"),
                }
            )
    return rows


def oracle_rows(root):
    rows = []
    for path in Path(root).glob("**/metrics.json"):
        payload = rows_from(path)
        config = payload.get("config") or {}
        endpoint = payload.get("endpoint") or {}
        trajectory = payload.get("trajectory") or {}
        local = payload.get("local") or payload.get("local_path") or {}
        rows.append(
            {
                "prior": config.get("prior"),
                "schedule": config.get("schedule"),
                "T": config.get("T"),
                "kernel": config.get("kernel"),
                "error": (config.get("error") or {}).get("name", ""),
                "endpoint_lower": endpoint.get("lower"),
                "endpoint_upper": endpoint.get("upper"),
                "trajectory": None if not trajectory else trajectory.get("estimate"),
                "trajectory_se": None if not trajectory else trajectory.get("se"),
                "local_upper": local.get("sum_expected_upper"),
                "paths": config.get("trajectory_paths"),
            }
        )
    return rows


def main():
    write_csv("cifar_quality_vs_nfe.csv", cifar_rows(ROOT / "runs/audited_v1/b2_cifar_fid10k", "fid10k_terminal_mean") + cifar_rows(ROOT / "runs/audited_v1/b3_cifar_fid50k", "fid50k_terminal_mean") + cifar_rows(ROOT / "runs/audited_v1/b4_cifar_draw_fid10k", "fid10k_raw"))
    write_csv("oracle_local_endpoint_trajectory_tv.csv", oracle_rows(ROOT / "runs/audited_v1/b1_oracle") + oracle_rows(ROOT / "runs/audited_v1/b2_oracle_confirm") + oracle_rows(ROOT / "runs/audited_v1/a2_oracle_errors"))
    status = {
        "cifar_sampler_fid": "seed-0 checkpoints; FID-10k broad; FID-50k partial; D_raw submitted separately",
        "cifar_new_training_seeds": "not submitted; full 600-epoch retrains are outside this wave",
        "count2d_matched": "submitted for ours, Count-FM, SEDD, and native-T D3PM",
        "fetal_higher": "submitted on the existing 200-gene pilot",
        "section_15_datasets": "not submitted; Dentate, OneK1K, and 20 Newsgroups are not on disk",
    }
    (TABLES).mkdir(parents=True, exist_ok=True)
    (TABLES / "reproduction_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(status)


if __name__ == "__main__":
    main()
