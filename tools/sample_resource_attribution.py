#!/usr/bin/env python3
import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PROC_FIELDS = [
    "timestamp",
    "pid",
    "role",
    "pss_gib",
    "rss_gib",
    "private_dirty_gib",
    "anonymous_gib",
    "model_file_pss_gib",
    "dev_shm_pss_gib",
    "work1_pss_gib",
    "docker_overlay_pss_gib",
    "other_file_pss_gib",
    "cmd",
]

GPU_FIELDS = ["timestamp", "gpu_uuid", "pid", "process_name", "used_gpu_memory_mib", "role"]

DOCKER_FIELDS = [
    "timestamp",
    "name",
    "image",
    "mem_usage",
    "cpu_pct",
    "mem_pct",
    "block_read",
    "block_write",
    "pids",
]

DISK_FIELDS = [
    "timestamp",
    "device",
    "read_mib_s",
    "write_mib_s",
    "read_ios_s",
    "write_ios_s",
]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def cmdline(pid):
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode(errors="ignore").strip()


def proc_uid(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
            if line.startswith("Uid:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def role_for_cmd(cmd):
    low = cmd.lower()
    if "openhands.runtime.remote_runtime_server" in low:
        return "openhands_server"
    if "verl.trainer.main_ppo" in low:
        return "trainer"
    if "sglang" in low:
        return "sglang"
    if "raylet" in low or "gcs_server" in low or "dashboard" in low or "runtime_env_agent" in low:
        return "ray_system"
    if "ray::" in low or "ray/_private/workers" in low or "default_worker.py" in low:
        return "ray_worker"
    if "worker.py" in low and ("ray" in low or "verl" in low):
        return "ray_worker"
    return "other_user"


def interesting_role(role):
    return role != "other_user"


def parse_size_mib(value):
    match = re.match(r"^\s*([0-9.]+)\s*([KMGT]i?)?B?\s*$", value)
    if not match:
        return 0.0
    amount = float(match.group(1))
    unit = (match.group(2) or "M").lower()
    if unit.startswith("k"):
        return amount / 1024
    if unit.startswith("g"):
        return amount * 1024
    if unit.startswith("t"):
        return amount * 1024 * 1024
    return amount


def parse_block_io(value):
    parts = [p.strip() for p in value.split("/")]
    if len(parts) != 2:
        return 0.0, 0.0
    return parse_size_mib(parts[0]), parse_size_mib(parts[1])


def read_smaps(pid, model_path):
    totals = {
        "pss_gib": 0.0,
        "rss_gib": 0.0,
        "private_dirty_gib": 0.0,
        "anonymous_gib": 0.0,
        "model_file_pss_gib": 0.0,
        "dev_shm_pss_gib": 0.0,
        "work1_pss_gib": 0.0,
        "docker_overlay_pss_gib": 0.0,
        "other_file_pss_gib": 0.0,
    }
    path = Path(f"/proc/{pid}/smaps")
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return None

    current_path = ""
    current_pss = 0.0

    def commit_mapping():
        nonlocal current_pss
        pss_gib = current_pss / 1024 / 1024
        if pss_gib <= 0 or not current_path:
            current_pss = 0.0
            return
        if model_path and current_path.startswith(model_path):
            totals["model_file_pss_gib"] += pss_gib
        elif current_path.startswith("/dev/shm") or "plasma" in current_path.lower():
            totals["dev_shm_pss_gib"] += pss_gib
        elif current_path.startswith("/work1"):
            totals["work1_pss_gib"] += pss_gib
        elif "/overlay2/" in current_path:
            totals["docker_overlay_pss_gib"] += pss_gib
        elif current_path.startswith("/") and "deleted" not in current_path:
            totals["other_file_pss_gib"] += pss_gib
        current_pss = 0.0

    header_re = re.compile(r"^[0-9a-fA-F]+-[0-9a-fA-F]+")
    for line in lines:
        if header_re.match(line):
            commit_mapping()
            parts = line.split(maxsplit=5)
            current_path = parts[5] if len(parts) >= 6 else ""
            continue
        if line.startswith("Pss:"):
            value = int(line.split()[1])
            current_pss = value
            totals["pss_gib"] += value / 1024 / 1024
        elif line.startswith("Rss:"):
            totals["rss_gib"] += int(line.split()[1]) / 1024 / 1024
        elif line.startswith("Private_Dirty:"):
            totals["private_dirty_gib"] += int(line.split()[1]) / 1024 / 1024
        elif line.startswith("Anonymous:"):
            totals["anonymous_gib"] += int(line.split()[1]) / 1024 / 1024
    commit_mapping()
    return totals


def sample_processes(uid, model_path):
    rows = []
    for pid_name in os.listdir("/proc"):
        if not pid_name.isdigit():
            continue
        pid = int(pid_name)
        if proc_uid(pid) != uid:
            continue
        cmd = cmdline(pid)
        if not cmd:
            continue
        role = role_for_cmd(cmd)
        if not interesting_role(role):
            continue
        mem = read_smaps(pid, model_path)
        if not mem:
            continue
        row = {"timestamp": now(), "pid": pid, "role": role, "cmd": cmd[:240]}
        row.update(mem)
        rows.append(row)
    return rows


def sample_gpu_processes():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        pid = parts[1]
        cmd = cmdline(pid) if pid.isdigit() else parts[2]
        rows.append(
            {
                "timestamp": now(),
                "gpu_uuid": parts[0],
                "pid": pid,
                "process_name": parts[2],
                "used_gpu_memory_mib": parts[3],
                "role": role_for_cmd(cmd),
            }
        )
    return rows


def sample_docker():
    try:
        out = subprocess.check_output(
            [
                "docker",
                "stats",
                "--no-stream",
                "--format",
                "{{.Name}},{{.Container}},{{.MemUsage}},{{.CPUPerc}},{{.MemPerc}},{{.BlockIO}},{{.PIDs}}",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    rows = []
    image_by_name = {}
    try:
        ps = subprocess.check_output(
            ["docker", "ps", "--format", "{{.Names}},{{.Image}}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in ps.splitlines():
            name, _, image = line.partition(",")
            image_by_name[name] = image
    except Exception:
        pass
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",", 6)]
        if len(parts) != 7:
            continue
        name, _container, mem_usage, cpu_pct, mem_pct, block_io, pids = parts
        if not (name.startswith("openhands-runtime-") or "openhands" in image_by_name.get(name, "").lower()):
            continue
        read_mib, write_mib = parse_block_io(block_io)
        rows.append(
            {
                "timestamp": now(),
                "name": name,
                "image": image_by_name.get(name, ""),
                "mem_usage": mem_usage,
                "cpu_pct": cpu_pct,
                "mem_pct": mem_pct,
                "block_read": f"{read_mib:.3f}",
                "block_write": f"{write_mib:.3f}",
                "pids": pids,
            }
        )
    return rows


def diskstats():
    rows = {}
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if len(parts) < 14:
            continue
        dev = parts[2]
        if dev.startswith(("loop", "ram", "dm-")):
            continue
        rows[dev] = {
            "read_ios": int(parts[3]),
            "read_sectors": int(parts[5]),
            "write_ios": int(parts[7]),
            "write_sectors": int(parts[9]),
        }
    return rows


def disk_delta(prev, cur, elapsed):
    rows = []
    if elapsed <= 0:
        return rows
    for dev, vals in cur.items():
        old = prev.get(dev)
        if not old:
            continue
        read_sectors = max(0, vals["read_sectors"] - old["read_sectors"])
        write_sectors = max(0, vals["write_sectors"] - old["write_sectors"])
        read_ios = max(0, vals["read_ios"] - old["read_ios"])
        write_ios = max(0, vals["write_ios"] - old["write_ios"])
        if read_sectors == 0 and write_sectors == 0 and read_ios == 0 and write_ios == 0:
            continue
        rows.append(
            {
                "timestamp": now(),
                "device": dev,
                "read_mib_s": f"{read_sectors * 512 / 1024 / 1024 / elapsed:.3f}",
                "write_mib_s": f"{write_sectors * 512 / 1024 / 1024 / elapsed:.3f}",
                "read_ios_s": f"{read_ios / elapsed:.3f}",
                "write_ios_s": f"{write_ios / elapsed:.3f}",
            }
        )
    return rows


def write_rows(path, fields, rows, write_header=False):
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
        f.flush()


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: sample_resource_attribution.py LOG_DIR INTERVAL_SECONDS MODEL_PATH")
    log_dir = Path(sys.argv[1])
    interval = float(sys.argv[2])
    model_path = str(Path(sys.argv[3]).resolve())
    uid = os.getuid()

    proc_path = log_dir / "proc_mem_detail.csv"
    gpu_path = log_dir / "gpu_process_mem.csv"
    docker_path = log_dir / "docker_io_detail.csv"
    disk_path = log_dir / "disk_io.csv"
    write_rows(proc_path, PROC_FIELDS, [], True)
    write_rows(gpu_path, GPU_FIELDS, [], True)
    write_rows(docker_path, DOCKER_FIELDS, [], True)
    write_rows(disk_path, DISK_FIELDS, [], True)

    prev_disk = diskstats()
    prev_t = time.time()
    while True:
        write_rows(proc_path, PROC_FIELDS, sample_processes(uid, model_path))
        write_rows(gpu_path, GPU_FIELDS, sample_gpu_processes())
        write_rows(docker_path, DOCKER_FIELDS, sample_docker())
        cur_t = time.time()
        cur_disk = diskstats()
        write_rows(disk_path, DISK_FIELDS, disk_delta(prev_disk, cur_disk, cur_t - prev_t))
        prev_disk = cur_disk
        prev_t = cur_t
        time.sleep(interval)


if __name__ == "__main__":
    main()
