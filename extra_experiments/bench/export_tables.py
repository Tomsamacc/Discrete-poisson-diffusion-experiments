import csv
import json
import math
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


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _marker_record(path):
    marker = Path(path).parent / "completed.json"
    if not marker.is_file():
        return {}
    try:
        record = json.loads(marker.read_text())
    except json.JSONDecodeError:
        return {"status": "unreadable_completed"}
    return record if isinstance(record, dict) else {}


def _eligibility(payload, item, marker):
    status = payload.get("status") or marker.get("status")
    flags = (
        payload.get("qualifies_for_main_result"),
        item.get("qualifies_for_main_result"),
        marker.get("qualifies_for_main_result"),
    )
    failed_status = status in {"failed", "failed_sampling", "failed_numerical", "blocked", "deferred_walltime"}
    if failed_status or any(flag is False for flag in flags) or not _finite_number(item.get("fid10000")):
        return "disqualified"
    if any(flag is True for flag in flags):
        return "qualified"
    return "missing_eligibility"


def _cifar_record(path, protocol, kernel, item, payload, marker, eligibility):
    config = payload.get("config") or {}
    return {
        "protocol": protocol,
        "source_path": str(path),
        "eligibility": eligibility,
        "qualifies_for_main_result": eligibility == "qualified",
        "status": payload.get("status") or marker.get("status"),
        "checkpoint": config.get("checkpoint", ""),
        "checkpoint_sha256": config.get("checkpoint_sha256"),
        "data_sha256": config.get("data_sha256"),
        "implementation_id": config.get("implementation_id"),
        "metric": config.get("metric"),
        "schedule": config.get("schedule"),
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


def classify_cifar(root, protocol):
    qualified = []
    audit = []
    for path in Path(root).glob("**/metrics.json"):
        payload = rows_from(path)
        marker = _marker_record(path)
        config = payload.get("config") or {}
        results = payload.get("results") or {}
        for kernel, item in results.items():
            if not isinstance(item, dict) or "fid10000" not in item:
                continue
            eligibility = _eligibility(payload, item, marker)
            row = _cifar_record(path, protocol, kernel, item, payload, marker, eligibility)
            if eligibility == "qualified":
                qualified.append(row)
            else:
                row["config_decoder"] = config.get("decoder")
                audit.append(row)
    return qualified, audit


def cifar_rows(root, protocol):
    qualified, _audit = classify_cifar(root, protocol)
    return qualified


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
    qualified = []
    audit = []
    for folder, protocol in (
        (ROOT / "runs/audited_v1/b2_cifar_fid10k", "fid10k_terminal_mean"),
        (ROOT / "runs/audited_v1/b3_cifar_fid50k", "fid50k_terminal_mean"),
        (ROOT / "runs/audited_v1/b4_cifar_draw_fid10k", "fid10k_raw"),
    ):
        main_rows, audit_rows = classify_cifar(folder, protocol)
        qualified.extend(main_rows)
        audit.extend(audit_rows)
    write_csv("cifar_quality_vs_nfe.csv", qualified)
    write_csv("cifar_audit.csv", audit)
    write_csv("oracle_local_endpoint_trajectory_tv.csv", oracle_rows(ROOT / "runs/audited_v1/b1_oracle") + oracle_rows(ROOT / "runs/audited_v1/b2_oracle_confirm") + oracle_rows(ROOT / "runs/audited_v1/a2_oracle_errors"))
    note = {
        "role": "table export note",
        "cluster_status": "not a live queue snapshot",
        "main_table": "rows with an explicit qualification and a finite fid10000",
        "audit_table": "disqualified rows and rows whose metrics have no eligibility field",
    }
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "reproduction_status.json").write_text(json.dumps(note, indent=2) + "\n")
    print(note)


if __name__ == "__main__":
    main()
