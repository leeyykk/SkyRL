#!/usr/bin/env python3
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


MAX_FIELDS = [
    "cuda_allocated_gib",
    "cuda_reserved_gib",
    "cuda_max_allocated_gib",
    "cuda_driver_used_gib",
    "proc_vmrss_gib",
    "proc_rssanon_gib",
    "proc_rssfile_gib",
    "host_mem_available_gib",
    "host_cached_gib",
    "host_anon_pages_gib",
]

SUM_FIELDS = [
    "input_batch_gib",
    "prompts_batch_gib",
    "train_batch_batch_gib",
    "batch_batch_gib",
    "state_dict_gib",
    "weight_tensor_list_gib",
    "gpu_weight_chunk_gib",
    "actor_param_gib",
    "actor_param_cuda_gib",
    "actor_param_cpu_gib",
    "actor_optimizer_state_gib",
    "ref_param_gib",
    "response_gib",
]


def load_rows(path):
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_jsonl")
    parser.add_argument("out_csv")
    args = parser.parse_args()

    groups = defaultdict(list)
    for row in load_rows(args.trace_jsonl):
        key = (row.get("phase"), row.get("role"), row.get("event"))
        groups[key].append(row)

    out_fields = ["phase", "role", "event", "records", "elapsed_s_max", "elapsed_s_mean"]
    out_fields += [f"{field}_max" for field in MAX_FIELDS]
    out_fields += [f"{field}_max" for field in SUM_FIELDS]
    out_fields += ["proc_io_read_bytes_delta_max", "proc_io_write_bytes_delta_max"]

    out_rows = []
    for (phase, role, event), rows in sorted(groups.items()):
        elapsed = [float(r["elapsed_s"]) for r in rows if "elapsed_s" in r]
        out = {
            "phase": phase,
            "role": role,
            "event": event,
            "records": len(rows),
            "elapsed_s_max": max(elapsed) if elapsed else "",
            "elapsed_s_mean": sum(elapsed) / len(elapsed) if elapsed else "",
        }
        for field in MAX_FIELDS + SUM_FIELDS:
            vals = [float(r[field]) for r in rows if field in r and isinstance(r[field], (int, float))]
            out[f"{field}_max"] = max(vals) if vals else ""
        # These are absolute /proc counters inside records. The max range within a grouped phase is a useful rough
        # bound for how much this process read/wrote while samples for that phase were observed.
        for src, dst in (
            ("proc_io_read_bytes", "proc_io_read_bytes_delta_max"),
            ("proc_io_write_bytes", "proc_io_write_bytes_delta_max"),
        ):
            vals = [int(r[src]) for r in rows if src in r]
            out[dst] = max(vals) - min(vals) if len(vals) >= 2 else ""
        out_rows.append(out)

    with Path(args.out_csv).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(out_rows)


if __name__ == "__main__":
    main()
