#!/usr/bin/env python3

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


SCRIPT_DIR = Path(__file__).resolve().parent
CUDA_SOURCE = SCRIPT_DIR / "gpu_probe.cu"
HELPER = SCRIPT_DIR / "gpu_probe_bin"
HELPER_STAMP = SCRIPT_DIR / "gpu_probe_bin.sha256"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure concurrent pinned H2D, then concurrent pinned D2H, then concurrent FP32 SGEMM."
    )
    parser.add_argument("--transfer-mib", type=int, default=32, help="Transfer size per copy (default: 32 MiB).")
    parser.add_argument("--target-ms", type=int, default=500, help="Target duration of each measurement round.")
    parser.add_argument("--rounds", type=int, default=3, help="Equal measurement rounds per operation and GPU.")
    parser.add_argument("--matrix", type=int, default=4096, help="Square FP32 SGEMM matrix size.")
    parser.add_argument("--gpu-indices", help="Optional physical nvidia-smi indices to benchmark, for example 0,2,5.")
    parser.add_argument("--report-dir", default=str(SCRIPT_DIR / "gpu_reports"), help="Parent directory for reports.")
    parser.add_argument("--slowest-count", type=int, default=5, help="Number of slowest GPUs shown per category.")
    parser.add_argument("--rebuild", action="store_true", help="Force recompilation of the CUDA helper.")

    stress = parser.add_mutually_exclusive_group()
    stress.add_argument("--stress-slowest", type=int, metavar="N", help="Stress N overall-slowest GPUs simultaneously.")
    stress.add_argument("--stress-each-slowest", type=int, metavar="N", help="Stress N slowest GPUs one by one.")
    stress.add_argument("--stress-gpus", help="Stress explicit physical nvidia-smi indices simultaneously.")
    parser.add_argument("--stress-seconds", type=int, default=60, help="Stress duration (default: 60 seconds).")
    return parser.parse_args()


def run_checked(command, **kwargs):
    return subprocess.run(command, check=True, text=True, **kwargs)


def compile_helper(force=False):
    if not CUDA_SOURCE.exists():
        raise RuntimeError(f"CUDA source not found: {CUDA_SOURCE}")
    source_hash = hashlib.sha256(CUDA_SOURCE.read_bytes()).hexdigest()
    stored_hash = HELPER_STAMP.read_text(encoding="ascii").strip() if HELPER_STAMP.exists() else ""
    needs_build = force or not HELPER.exists() or stored_hash != source_hash
    if not needs_build:
        return

    command = [
        "nvcc",
        "-O3",
        "-std=c++17",
        "-Xcompiler=-pthread",
        str(CUDA_SOURCE),
        "-lcublas",
        "-o",
        str(HELPER),
    ]
    print("Compiling CUDA helper:")
    print(" ".join(command))
    run_checked(command)
    HELPER_STAMP.write_text(source_hash + "\n", encoding="ascii")


def normalize_pci(value):
    value = value.strip().upper()
    parts = value.split(":")
    if len(parts) >= 2:
        return ":".join(parts[-2:])
    return value


def query_nvidia_smi(fields):
    command = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    result = run_checked(command, capture_output=True)
    return [next(csv.reader([line], skipinitialspace=True)) for line in result.stdout.splitlines() if line.strip()]


def gpu_inventory():
    rows = query_nvidia_smi(["index", "uuid", "pci.bus_id", "name"])
    inventory = {}
    for row in rows:
        if len(row) < 4:
            continue
        inventory[normalize_pci(row[2])] = {
            "physical_index": int(row[0]),
            "uuid": row[1].strip(),
            "pci_bus_id_smi": row[2].strip(),
            "name_smi": row[3].strip(),
        }
    return inventory


def benchmark_environment(args):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if args.gpu_indices:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu_indices
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def run_benchmark(args, raw_log):
    command = [
        str(HELPER),
        "bench",
        "--transfer-mib", str(args.transfer_mib),
        "--target-ms", str(args.target_ms),
        "--rounds", str(args.rounds),
        "--matrix", str(args.matrix),
    ]
    env = benchmark_environment(args)
    print("Running concurrent phases: H2D on all GPUs, then D2H on all GPUs, then compute on all GPUs.")

    results = []
    errors = []
    with raw_log.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        for line in process.stdout:
            line = line.rstrip("\n")
            print(line)
            log.write(line + "\n")
            log.flush()
            parts = line.split("\t")
            if parts[0] == "GPU_RESULT" and len(parts) == 13:
                results.append({
                    "logical_index": int(parts[1]),
                    "pci_bus_id": parts[2],
                    "name": parts[3],
                    "h2d_gbps": float(parts[4]),
                    "h2d_ms": float(parts[5]),
                    "h2d_cv_percent": float(parts[6]),
                    "d2h_gbps": float(parts[7]),
                    "d2h_ms": float(parts[8]),
                    "d2h_cv_percent": float(parts[9]),
                    "compute_tflops": float(parts[10]),
                    "compute_ms": float(parts[11]),
                    "compute_cv_percent": float(parts[12]),
                    "status": "ok",
                })
            elif parts[0] == "GPU_ERROR" and len(parts) >= 4:
                errors.append({
                    "logical_index": int(parts[1]),
                    "pci_bus_id": parts[2],
                    "error": "\t".join(parts[3:]),
                })
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"CUDA helper exited with status {return_code}; see {raw_log}")
    if not results:
        raise RuntimeError(f"No successful GPU measurements; see {raw_log}")
    return results, errors, env


def enrich_and_rank(results, inventory):
    for result in results:
        info = inventory.get(normalize_pci(result["pci_bus_id"]), {})
        result.update(info)
        result.setdefault("physical_index", result["logical_index"])
        result.setdefault("uuid", "unknown")
        result.setdefault("pci_bus_id_smi", result["pci_bus_id"])

    med_h2d = statistics.median(item["h2d_gbps"] for item in results)
    med_d2h = statistics.median(item["d2h_gbps"] for item in results)
    med_compute = statistics.median(item["compute_tflops"] for item in results)
    for result in results:
        ratios = [
            result["h2d_gbps"] / med_h2d,
            result["d2h_gbps"] / med_d2h,
            result["compute_tflops"] / med_compute,
        ]
        result["overall_ratio"] = math.prod(ratios) ** (1.0 / len(ratios))

    for metric, rank_name in [
        ("h2d_gbps", "h2d_rank"),
        ("d2h_gbps", "d2h_rank"),
        ("compute_tflops", "compute_rank"),
        ("overall_ratio", "overall_rank"),
    ]:
        for rank, result in enumerate(sorted(results, key=lambda item: item[metric]), start=1):
            result[rank_name] = rank
    return {
        "h2d_gbps": med_h2d,
        "d2h_gbps": med_d2h,
        "compute_tflops": med_compute,
    }


def format_result_row(result):
    return (
        f"| {result['overall_rank']} | {result['physical_index']} | {result['logical_index']} | "
        f"{result['pci_bus_id_smi']} | {result['name']} | "
        f"{result['h2d_gbps']:.3f} | {result['h2d_ms']:.3f} | {result['h2d_cv_percent']:.2f} | "
        f"{result['d2h_gbps']:.3f} | {result['d2h_ms']:.3f} | {result['d2h_cv_percent']:.2f} | "
        f"{result['compute_tflops']:.3f} | {result['compute_ms']:.3f} | "
        f"{result['compute_cv_percent']:.2f} | {result['overall_ratio'] * 100:.1f}% |"
    )


def write_reports(report_dir, args, results, errors, medians, env):
    sorted_results = sorted(results, key=lambda item: item["overall_ratio"])
    csv_path = report_dir / "results.csv"
    json_path = report_dir / "results.json"
    md_path = report_dir / "report.md"

    fields = list(sorted_results[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted_results)

    payload = {
        "created_at": dt.datetime.now().astimezone().isoformat(),
        "configuration": {
            "method": "concurrent_phases_v2",
            "transfer_mib": args.transfer_mib,
            "target_ms": args.target_ms,
            "rounds": args.rounds,
            "matrix": args.matrix,
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES", "all"),
            "cuda_device_order": env.get("CUDA_DEVICE_ORDER"),
        },
        "medians": medians,
        "results": sorted_results,
        "errors": errors,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    count = min(max(args.slowest_count, 1), len(sorted_results))
    lines = [
        "# NVIDIA GPU speed diagnostic - concurrent phases v2",
        "",
        "## Method",
        "",
        f"- Transfer buffer: `{args.transfer_mib} MiB`, separately pinned for every tested GPU.",
        "- H2D starts concurrently on all GPUs; only after the entire H2D phase finishes does concurrent D2H start.",
        "- Compute starts concurrently on all GPUs after the D2H phase.",
        f"- Measurement rounds: `{args.rounds}`, target duration per round: `{args.target_ms} ms`.",
        f"- Compute: FP32 cuBLAS SGEMM `{args.matrix} x {args.matrix}`.",
        "- Lower rank means slower. Overall score is the geometric mean relative to fleet medians.",
        "",
        "## All GPUs, slowest first",
        "",
        "| Slow rank | Physical GPU | CUDA logical | PCI bus | Name | H2D GB/s | H2D ms | H2D CV% | D2H GB/s | D2H ms | D2H CV% | FP32 TFLOPS | SGEMM ms | Compute CV% | Overall vs median |",
        "|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(format_result_row(item) for item in sorted_results)
    lines.extend(["", f"## Slowest {count} by category", ""])
    for title, metric, unit in [
        ("H2D", "h2d_gbps", "GB/s"),
        ("D2H", "d2h_gbps", "GB/s"),
        ("FP32 compute", "compute_tflops", "TFLOPS"),
    ]:
        items = sorted(results, key=lambda item: item[metric])[:count]
        values = ", ".join(f"GPU {item['physical_index']} = {item[metric]:.3f} {unit}" for item in items)
        lines.append(f"- **{title}:** {values}")
    if errors:
        lines.extend(["", "## Errors", ""])
        for error in errors:
            lines.append(f"- CUDA logical {error['logical_index']} ({error['pci_bus_id']}): {error['error']}")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, csv_path, json_path


def physical_selection(text):
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def monitor_snapshot(selected_physical):
    fields = ["index", "pci.bus_id", "utilization.gpu", "power.draw", "temperature.gpu", "fan.speed"]
    try:
        rows = query_nvidia_smi(fields)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    selected = set(selected_physical)
    snapshots = []
    for row in rows:
        if len(row) >= 6 and int(row[0]) in selected:
            snapshots.append({
                "physical_index": int(row[0]),
                "pci_bus_id": row[1].strip(),
                "utilization_percent": row[2].strip(),
                "power_w": row[3].strip(),
                "temperature_c": row[4].strip(),
                "fan_percent": row[5].strip(),
            })
    return snapshots


def run_stress_group(group, args, env, report_dir, label):
    logical_ids = [item["logical_index"] for item in group]
    physical_ids = [item["physical_index"] for item in group]
    print("\nSTRESS TARGETS:")
    for item in group:
        print(
            f"  physical GPU {item['physical_index']}, CUDA logical {item['logical_index']}, "
            f"PCI {item['pci_bus_id_smi']}, {item['name']}"
        )
    print(f"Loading these GPUs for {args.stress_seconds} seconds. Watch the listed cards/fans now.")

    command = [
        str(HELPER),
        "stress",
        "--devices", ",".join(str(item) for item in logical_ids),
        "--seconds", str(args.stress_seconds),
        "--matrix", str(args.matrix),
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    monitor_path = report_dir / "stress_monitor.csv"
    write_header = not monitor_path.exists()
    with monitor_path.open("a", newline="", encoding="utf-8") as handle:
        fieldnames = ["timestamp", "label", "physical_index", "pci_bus_id", "utilization_percent", "power_w", "temperature_c", "fan_percent"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        started = time.monotonic()
        while process.poll() is None:
            elapsed = int(time.monotonic() - started)
            snapshots = monitor_snapshot(physical_ids)
            for snapshot in snapshots:
                writer.writerow({"timestamp": dt.datetime.now().astimezone().isoformat(), "label": label, **snapshot})
            handle.flush()
            if snapshots:
                status = " | ".join(
                    f"GPU {row['physical_index']}: util {row['utilization_percent']}%, "
                    f"{row['power_w']} W, {row['temperature_c']} C, fan {row['fan_percent']}%"
                    for row in snapshots
                )
                print(f"  {elapsed:3d}s: {status}")
            time.sleep(2)
        output = process.stdout.read() if process.stdout else ""
        if output:
            print(output.rstrip())
    if process.returncode != 0:
        raise RuntimeError(f"Stress helper exited with status {process.returncode}")


def apply_stress(args, results, env, report_dir):
    if not (args.stress_slowest or args.stress_each_slowest or args.stress_gpus):
        return
    by_physical = {item["physical_index"]: item for item in results}
    slowest = sorted(results, key=lambda item: item["overall_ratio"])

    if args.stress_gpus:
        requested = physical_selection(args.stress_gpus)
        missing = [index for index in requested if index not in by_physical]
        if missing:
            raise RuntimeError(f"Physical GPU indices were not benchmarked: {missing}")
        run_stress_group([by_physical[index] for index in requested], args, env, report_dir, "explicit")
    elif args.stress_slowest:
        count = min(max(args.stress_slowest, 1), len(slowest))
        run_stress_group(slowest[:count], args, env, report_dir, "slowest_simultaneous")
    else:
        count = min(max(args.stress_each_slowest, 1), len(slowest))
        for position, item in enumerate(slowest[:count], start=1):
            run_stress_group([item], args, env, report_dir, f"slowest_{position}")


def main():
    args = parse_args()
    if args.transfer_mib <= 0 or args.target_ms <= 0 or args.rounds <= 0 or args.matrix <= 0:
        raise RuntimeError("Transfer size, target time, rounds and matrix size must be positive.")
    if args.stress_seconds <= 0:
        raise RuntimeError("Stress duration must be positive.")

    compile_helper(args.rebuild)
    inventory = gpu_inventory()
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = Path(args.report_dir).expanduser().resolve() / timestamp
    report_dir.mkdir(parents=True, exist_ok=False)

    results, errors, env = run_benchmark(args, report_dir / "raw_probe.log")
    medians = enrich_and_rank(results, inventory)
    md_path, csv_path, json_path = write_reports(report_dir, args, results, errors, medians, env)

    print("\nSlowest GPUs overall:")
    for item in sorted(results, key=lambda result: result["overall_ratio"])[:args.slowest_count]:
        print(
            f"  rank {item['overall_rank']}: physical GPU {item['physical_index']} "
            f"PCI {item['pci_bus_id_smi']} score={item['overall_ratio'] * 100:.1f}%"
        )
    print(f"\nReport: {md_path}")
    print(f"CSV:    {csv_path}")
    print(f"JSON:   {json_path}")

    apply_stress(args, results, env, report_dir)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
