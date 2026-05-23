#!/usr/bin/env python3
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests

from openhands.core.config import AppConfig, SandboxConfig
from openhands.runtime.builder.remote import RemoteRuntimeBuilder
from openhands.runtime.plugins import PluginRequirement
from openhands.runtime.utils.command import get_action_execution_server_startup_command
from openhands.runtime.utils.runtime_build import build_runtime_image


MEM_FIELDS = [
    "timestamp",
    "mem_available_gib",
    "mem_free_gib",
    "cached_gib",
    "sreclaimable_gib",
    "buffers_gib",
    "anon_pages_gib",
    "slab_gib",
    "run_ram_delta_gib",
    "file_cache_delta_gib",
    "anon_delta_gib",
]

DOCKER_FIELDS = [
    "timestamp",
    "name",
    "image",
    "mem_usage",
    "cpu_pct",
    "mem_pct",
    "block_read_mib",
    "block_write_mib",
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

GPU_FIELDS = ["timestamp", "gpu_uuid", "pid", "process_name", "used_gpu_memory_mib"]


def iso_now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def write_jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def meminfo():
    data = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        data[key] = int(value.strip().split()[0]) / 1024 / 1024
    return data


def cache_gib(info):
    return info.get("Cached", 0.0) + info.get("SReclaimable", 0.0) + info.get("Buffers", 0.0)


def parse_size_mib(value):
    value = value.strip()
    if not value:
        return 0.0
    number = ""
    unit = ""
    for ch in value:
        if ch.isdigit() or ch == ".":
            number += ch
        elif not ch.isspace():
            unit += ch
    if not number:
        return 0.0
    amount = float(number)
    unit = unit.lower()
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


def docker_stats_rows():
    try:
        out = subprocess.check_output(
            [
                "docker",
                "stats",
                "--no-stream",
                "--format",
                "{{.Name}},{{.MemUsage}},{{.CPUPerc}},{{.MemPerc}},{{.BlockIO}},{{.PIDs}}",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        ps = subprocess.check_output(
            ["docker", "ps", "--format", "{{.Names}},{{.Image}}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    image_by_name = {}
    for line in ps.splitlines():
        name, _, image = line.partition(",")
        image_by_name[name] = image
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",", 5)]
        if len(parts) != 6:
            continue
        name, mem_usage, cpu_pct, mem_pct, block_io, pids = parts
        if not name.startswith("openhands-runtime-"):
            continue
        block_read, block_write = parse_block_io(block_io)
        rows.append(
            {
                "timestamp": iso_now(),
                "name": name,
                "image": image_by_name.get(name, ""),
                "mem_usage": mem_usage,
                "cpu_pct": cpu_pct,
                "mem_pct": mem_pct,
                "block_read_mib": f"{block_read:.3f}",
                "block_write_mib": f"{block_write:.3f}",
                "pids": pids,
            }
        )
    return rows


def gpu_rows():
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
        if len(parts) == 4:
            rows.append(
                {
                    "timestamp": iso_now(),
                    "gpu_uuid": parts[0],
                    "pid": parts[1],
                    "process_name": parts[2],
                    "used_gpu_memory_mib": parts[3],
                }
            )
    return rows


def inspect_openhands_containers():
    try:
        names = subprocess.check_output(
            ["docker", "ps", "--format", "{{.Names}}"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
    except Exception:
        return []
    names = [n for n in names if n.startswith("openhands-runtime-")]
    if not names:
        return []
    try:
        out = subprocess.check_output(["docker", "inspect", *names], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return []
    rows = json.loads(out)
    keep = []
    for row in rows:
        graph = row.get("GraphDriver", {}).get("Data", {})
        keep.append(
            {
                "timestamp": iso_now(),
                "name": row.get("Name", "").lstrip("/"),
                "id": row.get("Id"),
                "image": row.get("Config", {}).get("Image"),
                "pid": row.get("State", {}).get("Pid"),
                "started_at": row.get("State", {}).get("StartedAt"),
                "upper_dir": graph.get("UpperDir"),
                "work_dir": graph.get("WorkDir"),
                "merged_dir": graph.get("MergedDir"),
                "lower_dir_count": len(graph.get("LowerDir", "").split(":")) if graph.get("LowerDir") else 0,
                "memory_limit": row.get("HostConfig", {}).get("Memory"),
                "memory_swap": row.get("HostConfig", {}).get("MemorySwap"),
                "cpu_quota": row.get("HostConfig", {}).get("CpuQuota"),
            }
        )
    return keep


def write_csv(path, fields, rows, header=False):
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def start_docker_events(log_dir):
    out = (log_dir / "docker_events.jsonl").open("a", encoding="utf-8")
    proc = subprocess.Popen(
        ["docker", "events", "--format", "{{json .}}"],
        stdout=out,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, out


def sampler(log_dir, interval, stop_event):
    mem_path = log_dir / "host_mem_lifecycle.csv"
    docker_path = log_dir / "docker_stats_lifecycle.csv"
    disk_path = log_dir / "disk_io_lifecycle.csv"
    gpu_path = log_dir / "gpu_process_lifecycle.csv"
    inspect_path = log_dir / "docker_inspect_lifecycle.jsonl"

    write_csv(mem_path, MEM_FIELDS, [], True)
    write_csv(docker_path, DOCKER_FIELDS, [], True)
    write_csv(disk_path, DISK_FIELDS, [], True)
    write_csv(gpu_path, GPU_FIELDS, [], True)

    initial = meminfo()
    prev_disk = diskstats()
    prev_t = time.time()

    while not stop_event.is_set():
        ts = iso_now()
        info = meminfo()
        write_csv(
            mem_path,
            MEM_FIELDS,
            [
                {
                    "timestamp": ts,
                    "mem_available_gib": f"{info.get('MemAvailable', 0.0):.3f}",
                    "mem_free_gib": f"{info.get('MemFree', 0.0):.3f}",
                    "cached_gib": f"{info.get('Cached', 0.0):.3f}",
                    "sreclaimable_gib": f"{info.get('SReclaimable', 0.0):.3f}",
                    "buffers_gib": f"{info.get('Buffers', 0.0):.3f}",
                    "anon_pages_gib": f"{info.get('AnonPages', 0.0):.3f}",
                    "slab_gib": f"{info.get('Slab', 0.0):.3f}",
                    "run_ram_delta_gib": f"{initial.get('MemAvailable', 0.0) - info.get('MemAvailable', 0.0):.3f}",
                    "file_cache_delta_gib": f"{cache_gib(info) - cache_gib(initial):.3f}",
                    "anon_delta_gib": f"{info.get('AnonPages', 0.0) - initial.get('AnonPages', 0.0):.3f}",
                }
            ],
        )
        write_csv(docker_path, DOCKER_FIELDS, docker_stats_rows())
        write_csv(gpu_path, GPU_FIELDS, gpu_rows())
        for row in inspect_openhands_containers():
            write_jsonl(inspect_path, row)

        cur_t = time.time()
        cur_disk = diskstats()
        disk_rows = []
        elapsed = max(0.001, cur_t - prev_t)
        for dev, vals in cur_disk.items():
            old = prev_disk.get(dev)
            if not old:
                continue
            read_sectors = max(0, vals["read_sectors"] - old["read_sectors"])
            write_sectors = max(0, vals["write_sectors"] - old["write_sectors"])
            read_ios = max(0, vals["read_ios"] - old["read_ios"])
            write_ios = max(0, vals["write_ios"] - old["write_ios"])
            if read_sectors or write_sectors or read_ios or write_ios:
                disk_rows.append(
                    {
                        "timestamp": ts,
                        "device": dev,
                        "read_mib_s": f"{read_sectors * 512 / 1024 / 1024 / elapsed:.3f}",
                        "write_mib_s": f"{write_sectors * 512 / 1024 / 1024 / elapsed:.3f}",
                        "read_ios_s": f"{read_ios / elapsed:.3f}",
                        "write_ios_s": f"{write_ios / elapsed:.3f}",
                    }
                )
        write_csv(disk_path, DISK_FIELDS, disk_rows)
        prev_disk = cur_disk
        prev_t = cur_t
        stop_event.wait(interval)


def wait_server(api_url, api_key, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{api_url}/registry_prefix", headers={"X-API-Key": api_key}, timeout=2)
            if r.ok:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError("OpenHands runtime server did not become ready")


def stop_runtime(api_url, api_key, runtime_id):
    try:
        requests.post(
            f"{api_url}/stop",
            params={"remove": "true"},
            headers={"X-API-Key": api_key},
            json={"runtime_id": runtime_id},
            timeout=10,
        )
    except requests.RequestException:
        pass


def run_one(log_dir, api_url, api_key, base_image, platform, resource_factor, sid_prefix):
    client_path = log_dir / "client_lifecycle_timing.jsonl"
    config = AppConfig(
        runtime="remote",
        default_agent="CodeActAgent",
        file_store_path=str(log_dir / "openhands_file_store"),
        sandbox=SandboxConfig(
            api_key=api_key,
            remote_runtime_api_url=api_url,
            base_container_image=base_image,
            platform=platform,
            remote_runtime_resource_factor=resource_factor,
            remote_runtime_class=None,
            use_host_network=False,
            enable_gpu=False,
        ),
    )
    builder = RemoteRuntimeBuilder(api_url, api_key, requests.Session(), timeout=120)
    session_id = f"{sid_prefix}-{uuid.uuid4().hex[:16]}"

    total_start = time.time()
    registry_start = time.time()
    registry = requests.get(f"{api_url}/registry_prefix", headers={"X-API-Key": api_key}, timeout=10)
    registry.raise_for_status()
    registry_s = time.time() - registry_start
    os.environ["OH_RUNTIME_RUNTIME_IMAGE_REPO"] = registry.json()["registry_prefix"].rstrip("/") + "/runtime"

    build_start = time.time()
    runtime_image = build_runtime_image(
        base_image,
        builder,
        platform=platform,
        extra_deps=None,
        force_rebuild=False,
    )
    build_s = time.time() - build_start

    command = get_action_execution_server_startup_command(
        server_port=88888888,
        plugins=[],
        app_config=config,
    )

    start_req = {
        "image": runtime_image,
        "command": command,
        "working_dir": "/openhands/code/",
        "environment": {},
        "session_id": session_id,
        "resource_factor": resource_factor,
        "enable_gpu": False,
        "use_host_network": False,
    }
    start_start = time.time()
    response = requests.post(
        f"{api_url}/start",
        headers={"X-API-Key": api_key},
        json=start_req,
        timeout=180,
    )
    start_s = time.time() - start_start
    response.raise_for_status()
    data = response.json()

    alive_start = time.time()
    alive_status = None
    try:
        alive = requests.get(f"{data['url']}/alive", timeout=10)
        alive_status = alive.status_code
        alive.raise_for_status()
    finally:
        client_alive_s = time.time() - alive_start

    write_jsonl(
        client_path,
        {
            "timestamp": iso_now(),
            "base_image": base_image,
            "runtime_image": runtime_image,
            "session_id": session_id,
            "runtime_id": data.get("runtime_id"),
            "runtime_url": data.get("url"),
            "registry_s": registry_s,
            "build_or_cache_s": build_s,
            "server_start_post_s": start_s,
            "client_alive_check_s": client_alive_s,
            "client_alive_status": alive_status,
            "connect_build_wait_total_s": time.time() - total_start,
        },
    )
    stop_runtime(api_url, api_key, data.get("runtime_id"))
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--api-url", default="http://127.0.0.1:3000")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--platform", default="linux/amd64")
    parser.add_argument("--resource-factor", type=int, default=1)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--sid-prefix", default="lifecycle-probe")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    wait_server(args.api_url, args.api_key)

    events_proc, events_file = start_docker_events(log_dir)
    stop_event = threading.Event()
    thread = threading.Thread(target=sampler, args=(log_dir, args.interval, stop_event), daemon=True)
    thread.start()
    try:
        for image in args.images:
            run_one(log_dir, args.api_url, args.api_key, image, args.platform, args.resource_factor, args.sid_prefix)
            time.sleep(2)
    finally:
        stop_event.set()
        thread.join(timeout=5)
        events_proc.send_signal(signal.SIGINT)
        try:
            events_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            events_proc.kill()
        events_file.close()


if __name__ == "__main__":
    main()
