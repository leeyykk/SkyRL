#!/usr/bin/env python3
import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


FIELDS = [
    "timestamp",
    "mem_available_gib",
    "run_ram_delta_gib",
    "file_cache_delta_gib",
    "anon_delta_gib",
    "slab_delta_gib",
    "ray_system_pss_gib",
    "ray_worker_pss_gib",
    "trainer_pss_gib",
    "sglang_pss_gib",
    "openhands_server_pss_gib",
    "openhands_runtime_container_gib",
    "other_user_pss_gib",
    "unattributed_gib",
]


def meminfo():
    data = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        data[key] = int(value.strip().split()[0]) / 1024 / 1024
    return data


def pss_gib(pid):
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text(errors="ignore").splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 0.0


def cmdline(pid):
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode(errors="ignore")


def proc_uid(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
            if line.startswith("Uid:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def classify(cmd):
    low = cmd.lower()
    if "openhands.runtime.remote_runtime_server" in low:
        return "openhands_server_pss_gib"
    if "verl.trainer.main_ppo" in low:
        return "trainer_pss_gib"
    if "sglang" in low:
        return "sglang_pss_gib"
    if "raylet" in low or "gcs_server" in low or "dashboard" in low or "runtime_env_agent" in low:
        return "ray_system_pss_gib"
    if "ray::" in low or "ray/_private/workers" in low or "default_worker.py" in low:
        return "ray_worker_pss_gib"
    if "worker.py" in low and ("ray" in low or "verl" in low):
        return "ray_worker_pss_gib"
    return "other_user_pss_gib"


def docker_runtime_gib():
    try:
        out = subprocess.check_output(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}},{{.MemUsage}}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return 0.0
    total = 0.0
    for line in out.splitlines():
        if not line.startswith("openhands-runtime-"):
            continue
        match = re.search(r",([0-9.]+)([KMG]i?)B?\s*/", line)
        if not match:
            continue
        value = float(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("k"):
            total += value / 1024 / 1024
        elif unit.startswith("m"):
            total += value / 1024
        else:
            total += value
    return total


def sample(initial, uid):
    info = meminfo()
    row = {field: 0.0 for field in FIELDS}
    row["timestamp"] = datetime.now().astimezone().isoformat(timespec="seconds")
    row["mem_available_gib"] = info.get("MemAvailable", 0.0)
    row["run_ram_delta_gib"] = initial["MemAvailable"] - row["mem_available_gib"]
    cache_now = info.get("Cached", 0.0) + info.get("SReclaimable", 0.0) + info.get("Buffers", 0.0)
    cache_initial = initial.get("Cached", 0.0) + initial.get("SReclaimable", 0.0) + initial.get("Buffers", 0.0)
    row["file_cache_delta_gib"] = cache_now - cache_initial
    row["anon_delta_gib"] = info.get("AnonPages", 0.0) - initial.get("AnonPages", 0.0)
    row["slab_delta_gib"] = info.get("Slab", 0.0) - initial.get("Slab", 0.0)

    groups = process_groups(uid)
    row.update(groups)
    row["openhands_runtime_container_gib"] = docker_runtime_gib()
    positive_parts = sum(
        max(0.0, row[key])
        for key in (
            "file_cache_delta_gib",
            "anon_delta_gib",
            "slab_delta_gib",
            "ray_system_pss_gib",
            "ray_worker_pss_gib",
            "trainer_pss_gib",
            "sglang_pss_gib",
            "openhands_server_pss_gib",
            "openhands_runtime_container_gib",
            "other_user_pss_gib",
        )
    )
    row["unattributed_gib"] = row["run_ram_delta_gib"] - positive_parts
    return row


def process_groups(uid):
    groups = {field: 0.0 for field in FIELDS if field.endswith("_pss_gib")}
    for pid_name in os.listdir("/proc"):
        if not pid_name.isdigit():
            continue
        pid = int(pid_name)
        if proc_uid(pid) != uid:
            continue
        cmd = cmdline(pid)
        if not cmd:
            continue
        groups[classify(cmd)] += pss_gib(pid)
    return groups


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: sample_mem_breakdown.py OUT_CSV INTERVAL_SECONDS")
    out_path = Path(sys.argv[1])
    interval = float(sys.argv[2])
    initial = meminfo()
    uid = os.getuid()
    initial_groups = process_groups(uid)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        while True:
            row = sample(initial, uid)
            for key, value in initial_groups.items():
                row[key] -= value
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items()})
            f.flush()
            time.sleep(interval)


if __name__ == "__main__":
    main()
