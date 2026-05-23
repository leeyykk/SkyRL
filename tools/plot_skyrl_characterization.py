#!/usr/bin/env python3
import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape


COLORS = {
    "queue": "#C7C7C7",
    "connect": "#9C755F",
    "docker": "#E45756",
    "alive": "#F58518",
    "init": "#B279A2",
    "turn": "#4C78A8",
    "complete": "#8CD17D",
    "eval": "#BAB0AC",
    "trainer_gen": "#EDC948",
    "return_prep": "#FFBE7D",
    "pack": "#333333",
    "offload": "#A0CBE8",
    "old": "#72B7B2",
    "ref": "#54A24B",
    "actor": "#FF9DA7",
    "ram": "#4C78A8",
    "guard": "#E45756",
    "mem_file": "#F28E2B",
    "mem_anon": "#E15759",
    "mem_ray": "#76B7B2",
    "mem_model": "#59A14F",
    "mem_sglang": "#4E79A7",
    "mem_oh": "#B07AA1",
    "mem_other": "#9C755F",
    "mem_unattr": "#BAB0AC",
}


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_train_metrics(path):
    metrics = []
    pat = re.compile(r"([A-Za-z0-9_./-]+):([-+0-9.eE]+)")
    if not path.exists():
        return metrics
    for line in path.read_text(errors="replace").splitlines():
        if " timing_s/step:" not in line or "step:" not in line:
            continue
        vals = {}
        for key, value in pat.findall(line):
            try:
                vals[key] = float(value)
            except ValueError:
                pass
        if "step" in vals:
            metrics.append(vals)
    return metrics


def parse_log_ts(line, anchor_ts):
    full = re.search(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]", line)
    if full:
        return datetime.fromisoformat(full.group(1)).timestamp()
    clock = re.search(r"(\d{2}):(\d{2}):(\d{2})", line)
    if not clock:
        return None
    anchor = datetime.fromtimestamp(anchor_ts)
    dt = anchor.replace(
        hour=int(clock.group(1)),
        minute=int(clock.group(2)),
        second=int(clock.group(3)),
        microsecond=0,
    )
    ts = dt.timestamp()
    if ts < anchor_ts - 12 * 3600:
        ts += 24 * 3600
    return ts


def parse_train_events(path, anchor_ts):
    events = []
    if not path.exists():
        return events
    completion_starts = []
    completion_ends = []
    eval_starts = {}
    last_ts = None
    for line in path.read_text(errors="replace").splitlines():
        ts = parse_log_ts(line, anchor_ts)
        if ts is not None:
            last_ts = ts
        if ts is not None and "BEGIN Runtime Completion Fn" in line:
            completion_starts.append(ts)
        elif ts is not None and "END Runtime Completion Fn" in line:
            completion_ends.append(ts)
        elif "Successfully completed instance " in line:
            m = re.search(r"Successfully completed instance ([^,]+), trajectory", line)
            if m:
                start = completion_starts.pop(0) if completion_starts else (ts or last_ts)
                while completion_ends and completion_ends[0] < start:
                    completion_ends.pop(0)
                end = completion_ends.pop(0) if completion_ends else (ts or last_ts or start)
                if end < start:
                    end = start
                events.append({"kind": "complete", "instance_id": m.group(1), "start": start, "end": end})
        elif ts is not None and "Evaluating agent for instance " in line:
            m = re.search(r"Evaluating agent for instance ([^,]+), trajectory", line)
            if m:
                eval_starts[m.group(1)] = ts
        elif "Successfully completed evaluating instance " in line:
            m = re.search(r"Successfully completed evaluating instance ([^,]+), trajectory", line)
            if m:
                inst = m.group(1)
                end = ts or last_ts
                dur = re.search(r" in ([0-9.]+)s", line)
                fallback_start = end - float(dur.group(1)) if end is not None and dur else end
                events.append({"kind": "eval", "instance_id": inst, "start": eval_starts.pop(inst, fallback_start), "end": end})
        elif ts is not None and "input_ids shape:" in line:
            events.append({"kind": "pack", "ts": ts})
        elif ts is not None and "nodedup finish generate seq" in line:
            events.append({"kind": "pack", "ts": ts})
        elif ts is not None and "Before sglang offload" in line:
            events.append({"kind": "offload", "ts": ts})
        elif ts is not None and "After sglang offload" in line:
            events.append({"kind": "offload", "ts": ts})
    deduped = []
    seen_markers = set()
    for event in events:
        if event["kind"] in ("pack", "offload"):
            key = (event["kind"], round(event["ts"], 3))
            if key in seen_markers:
                continue
            seen_markers.add(key)
        deduped.append(event)
    return deduped


def short_instance(name):
    if "__" in name:
        return name.split("__", 1)[1]
    return name[-18:]


def bar(svg, x, y, w, h, fill, stroke="#3a3a3a", opacity=1.0):
    w = max(w, 1.2)
    svg.append(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'fill="{fill}" fill-opacity="{opacity:.3f}" stroke="{stroke}" stroke-width="1"/>'
    )


def text(svg, x, y, s, size=12, anchor="start", weight="normal", style=""):
    svg.append(
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Tahoma, Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
        f'font-style="{style}" fill="#222">{escape(str(s))}</text>'
    )


def line(svg, x1, y1, x2, y2, color="#333", width=1, dash=""):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    svg.append(
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color}" stroke-width="{width}"{dash_attr}/>'
    )


def polyline(svg, points, color, width=2):
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    svg.append(
        f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
    )


def write_svg(path, width, height, body):
    Path(path).write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def read_safety_rows(log_dir):
    path = log_dir / "safety_watch.log"
    rows = []
    with path.open() as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        raise SystemExit("No safety watcher rows found")
    ts = [datetime.fromisoformat(r["timestamp"]).timestamp() for r in rows]
    ram = [float(r["available_ram_gb"]) for r in rows]
    delta = [float(r["run_ram_delta_gb"]) for r in rows]
    return ts, ram, delta


def read_mem_breakdown(log_dir):
    path = log_dir / "mem_breakdown.csv"
    if not path.exists():
        return []
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["ts"] = datetime.fromisoformat(row["timestamp"]).timestamp()
        for key, value in list(row.items()):
            if key not in ("timestamp", "ts"):
                row[key] = float(value)
    return rows


def make_timeline(log_dir, out_path, combined_ram=False):
    agent = read_jsonl(log_dir / "agent_timing.jsonl")
    runtime = read_jsonl(log_dir / "runtime_server_timing.jsonl")
    train = parse_train_metrics(log_dir / "train.log")

    queues = [r for r in agent if r.get("phase") == "queue_wait"]
    inits = [r for r in agent if r.get("phase") == "runtime_init_total"]
    turns = [r for r in agent if r.get("phase") == "agent_turn"]
    if not queues and not inits and not turns:
        raise SystemExit("No agent timing records found")
    anchor_ts = min([r["ts"] - r.get("elapsed_s", 0) for r in agent + runtime])
    train_events = parse_train_events(log_dir / "train.log", anchor_ts)
    ram_ts, ram, ram_delta = read_safety_rows(log_dir) if combined_ram else ([], [], [])
    mem_breakdown = read_mem_breakdown(log_dir) if combined_ram else []

    batch_starts = sorted(q["ts"] for q in queues)
    step_starts = []
    for ts in batch_starts:
        if not step_starts or ts - step_starts[-1] > 20:
            step_starts.append(ts)

    min_ts = anchor_ts
    if step_starts:
        min_ts = min(min_ts, step_starts[0])
    if ram_ts:
        min_ts = min(min_ts, min(ram_ts))
    if mem_breakdown:
        min_ts = min(min_ts, min(r["ts"] for r in mem_breakdown))
    max_ts = max([r["ts"] for r in agent + runtime])
    if ram_ts:
        max_ts = max(max_ts, max(ram_ts))
    if mem_breakdown:
        max_ts = max(max_ts, max(r["ts"] for r in mem_breakdown))
    for event in train_events:
        max_ts = max(max_ts, event.get("end", event.get("ts", max_ts)))
    for i, m in enumerate(train):
        if i < len(step_starts):
            max_ts = max(max_ts, step_starts[i] + m.get("timing_s/step", 0))
    span = max(1.0, max_ts - min_ts)

    left, right, top, bottom = 185, 40, 98, 65
    row_h, row_gap = 24, 16
    names = []
    for r in queues + inits + turns:
        name = r.get("instance_id")
        if name and name not in names:
            names.append(name)
    row_labels = [short_instance(n) for n in names] + ["RL step timing"]
    ram_panel_h = 210 if combined_ram else 0
    ram_gap = 72 if combined_ram else 0
    height = top + bottom + len(row_labels) * (row_h + row_gap) + 56 + ram_gap + ram_panel_h
    width = 1180
    plot_w = width - left - right
    plot_h = len(row_labels) * (row_h + row_gap) - row_gap
    y0 = top + 50

    def x(ts):
        return left + (ts - min_ts) / span * plot_w

    def w_s(sec):
        return sec / span * plot_w

    svg = []
    text(svg, width / 2, 25, "SkyRL/OpenHands Characterization Timeline", 17, "middle", "bold")

    # Legend, opaque and above plot.
    lx, ly = left, 42
    legend_rows = [
        [
        ("Queue", COLORS["queue"]),
        ("Connect/build wait", COLORS["connect"]),
        ("Docker run", COLORS["docker"]),
        ("Wait alive", COLORS["alive"]),
        ("Init commands", COLORS["init"]),
        ],
        [
        ("Execution turn", COLORS["turn"]),
        ("Runtime completion", COLORS["complete"]),
        ("Evaluation", COLORS["eval"]),
        ("Trainer rollout/gen", COLORS["trainer_gen"]),
        ("Batch prep", COLORS["return_prep"]),
        ],
        [
        ("Pack tensors", COLORS["pack"]),
        ("SGLang offload", COLORS["offload"]),
        ("Old log prob", COLORS["old"]),
        ("Ref log prob", COLORS["ref"]),
        ("Actor update", COLORS["actor"]),
        ],
    ]
    legend_w = 930
    legend_h = 72
    svg.append(f'<rect x="{lx-10}" y="{ly-17}" width="{legend_w}" height="{legend_h}" fill="white" stroke="#555" stroke-width="1"/>')
    for row_idx, legend in enumerate(legend_rows):
        cx = lx
        cy = ly + row_idx * 20
        for label, color in legend:
            svg.append(f'<rect x="{cx}" y="{cy-10}" width="16" height="12" fill="{color}" stroke="#333" stroke-width="1"/>')
            text(svg, cx + 22, cy, label, 11)
            if label in ("Runtime completion", "Trainer rollout/gen"):
                cx += 150
            elif label in ("Connect/build wait", "SGLang offload"):
                cx += 138
            elif label == "Batch prep":
                cx += 128
            else:
                cx += 118

    # Axes and grid.
    axis_y = y0 + plot_h + 18
    line(svg, left, axis_y, left + plot_w, axis_y)
    line(svg, left, y0 - 12, left, axis_y)
    tick_count = 8
    for i in range(tick_count + 1):
        sec = span * i / tick_count
        tx = left + plot_w * i / tick_count
        line(svg, tx, y0 - 12, tx, axis_y, "#dddddd", 1)
        line(svg, tx, axis_y, tx, axis_y + 5)
        text(svg, tx, axis_y + 20, f"{sec:.0f}", 11, "middle")
    text(svg, left + plot_w / 2, axis_y + 43, "Elapsed time since run start (s)", 13, "middle")

    for i, label in enumerate(row_labels):
        yy = y0 + i * (row_h + row_gap)
        text(svg, left - 12, yy + 16, label, 12, "end")
        line(svg, left, yy + row_h + 6, left + plot_w, yy + row_h + 6, "#eeeeee")

    row_y = {n: y0 + i * (row_h + row_gap) for i, n in enumerate(names)}
    rl_y = y0 + (len(row_labels) - 1) * (row_h + row_gap)

    # Step boundaries.
    for i, ts in enumerate(step_starts, start=1):
        bx = x(ts)
        line(svg, bx, y0 - 18, bx, axis_y, "#555", 1, "4 4")
        text(svg, bx + 4, y0 - 23, f"Step {i}", 11)

    for r in queues:
        yy = row_y.get(r["instance_id"])
        if yy is not None:
            bar(svg, x(r["ts"] - r["elapsed_s"]), yy, w_s(r["elapsed_s"]), row_h, COLORS["queue"])

    # Runtime server Docker bars are mapped only when their interval overlaps an agent runtime init.
    used_runtime = set()
    for init in sorted(inits, key=lambda r: r["ts"]):
        yy = row_y.get(init["instance_id"])
        start = init["ts"] - init["elapsed_s"]
        create = init.get("runtime_create_client", 0)
        connect = init.get("runtime_connect", 0)
        init_cmd = init.get("runtime_initialize_commands", 0)
        if yy is None:
            continue
        bar(svg, x(start + create), yy, w_s(connect), row_h, COLORS["connect"])
        bar(svg, x(start + create + connect), yy, w_s(init_cmd), row_h, COLORS["init"])
        expected_connect_end = start + create + connect
        candidates = []
        for idx, rr in enumerate(runtime):
            if idx in used_runtime:
                continue
            rs = rr["ts"] - rr["elapsed_s"]
            re = rr["ts"]
            if rs <= init["ts"] and re >= start:
                candidates.append((abs(re - expected_connect_end), idx, rr))
        if candidates:
            _, idx, rr = min(candidates)
            used_runtime.add(idx)
            rs = rr["ts"] - rr["elapsed_s"]
            drs = rr.get("runtime_server_port_allocate", 0)
            cr = rr.get("runtime_server_container_run", 0)
            wa = rr.get("runtime_server_wait_alive", 0)
            # Keep Docker management visually inside the same row, overlaid on connect/build wait.
            bar(svg, x(rs + drs), yy, w_s(cr), row_h, COLORS["docker"])
            bar(svg, x(rs + drs + cr), yy, w_s(wa), row_h, COLORS["alive"])

    for r in turns:
        yy = row_y.get(r["instance_id"])
        if yy is not None:
            bar(svg, x(r["ts"] - r["elapsed_s"]), yy, w_s(r["elapsed_s"]), row_h, COLORS["turn"])

    for event in train_events:
        if event["kind"] not in ("complete", "eval"):
            continue
        yy = row_y.get(event["instance_id"])
        if yy is None:
            continue
        fill = COLORS[event["kind"]]
        bar(svg, x(event["start"]), yy, w_s(event["end"] - event["start"]), row_h, fill)

    # Trainer timings use the batch start as chronological anchor.
    for i, m in enumerate(train):
        if i >= len(step_starts):
            continue
        cur = step_starts[i]
        yy = rl_y
        gen = m.get("timing_s/gen", 0)
        old = m.get("timing_s/old_log_prob", 0)
        ref = m.get("timing_s/ref", 0)
        adv = m.get("timing_s/adv", 0)
        actor = m.get("timing_s/update_actor", 0)
        bar(svg, x(cur), yy, w_s(gen), row_h, COLORS["trainer_gen"])
        gen_end = cur + gen
        offload_ts = [
            event["ts"] for event in train_events
            if event.get("kind") == "offload" and cur <= event["ts"] <= gen_end
        ]
        if offload_ts:
            return_start = max(offload_ts)
            return_dur = max(0, gen_end - return_start)
            if return_dur > 0:
                bar(svg, x(return_start), yy, w_s(return_dur), row_h, COLORS["return_prep"])
        for event in train_events:
            event_ts = event.get("ts")
            if event_ts is None or not cur <= event_ts <= gen_end:
                continue
            if event["kind"] == "pack":
                line(svg, x(event_ts), yy - 2, x(event_ts), yy + row_h + 2, COLORS["pack"], 2)
            elif event["kind"] == "offload":
                bar(svg, x(event_ts), yy, w_s(0.5), row_h, COLORS["offload"])
        cur += gen
        bar(svg, x(cur), yy, w_s(old), row_h, COLORS["old"])
        cur += old
        bar(svg, x(cur), yy, w_s(ref), row_h, COLORS["ref"])
        cur += ref + adv
        bar(svg, x(cur), yy, w_s(actor), row_h, COLORS["actor"])

    if combined_ram:
        ram_top = axis_y + 78
        ram_h = 185
        used_ram = ram_delta
        min_y = max(0, math.floor((min(used_ram) - 10) / 10) * 10)
        max_y = math.ceil((max(used_ram) + 10) / 10) * 10
        stack_specs = [
            ("File/page cache", "mem_file"),
            ("Anonymous memory", "mem_anon"),
            ("Kernel slab", "mem_other"),
            ("Other/unattributed", "mem_unattr"),
        ]
        overlay_specs = [
            ("Ray/model PSS", "mem_model", ["ray_worker_pss_gib", "trainer_pss_gib"]),
            ("SGLang PSS", "mem_sglang", ["sglang_pss_gib"]),
            ("OpenHands containers", "mem_oh", ["openhands_runtime_container_gib"]),
        ]

        def stack_values(row):
            file_cache = max(0.0, row.get("file_cache_delta_gib", 0.0))
            anon = max(0.0, row.get("anon_delta_gib", 0.0))
            slab = max(0.0, row.get("slab_delta_gib", 0.0))
            measured_delta = max(0.0, row.get("run_ram_delta_gib", 0.0))
            other = max(0.0, measured_delta - file_cache - anon - slab)
            return [file_cache, anon, slab, other]

        if mem_breakdown:
            stack_totals = [sum(stack_values(row)) for row in mem_breakdown]
            max_y = math.ceil((max(max(used_ram), max(stack_totals)) + 10) / 10) * 10

        def y_ram(v):
            return ram_top + (max_y - v) / (max_y - min_y) * ram_h

        svg.append(
            f'<rect x="{left:.2f}" y="{ram_top:.2f}" width="{plot_w:.2f}" '
            f'height="{ram_h:.2f}" fill="white" stroke="#333" stroke-width="1"/>'
        )
        for i in range(5):
            val = min_y + (max_y - min_y) * i / 4
            yy = y_ram(val)
            line(svg, left, yy, left + plot_w, yy, "#dddddd")
            text(svg, left - 10, yy + 4, f"{val:.0f}", 11, "end")
        for i in range(tick_count + 1):
            sec = span * i / tick_count
            tx = left + plot_w * i / tick_count
            line(svg, tx, ram_top, tx, ram_top + ram_h, "#eeeeee")
            line(svg, tx, ram_top + ram_h, tx, ram_top + ram_h + 5)
            text(svg, tx, ram_top + ram_h + 20, f"{sec:.0f}", 11, "middle")
        if mem_breakdown:
            sample_w = max(1.2, plot_w / max(1, len(mem_breakdown)) * 0.82)
            for row in mem_breakdown:
                baseline = 0.0
                cx = x(row["ts"]) - sample_w / 2
                for value, (_, color_key) in zip(stack_values(row), stack_specs):
                    if value <= 0:
                        continue
                    y_top = y_ram(baseline + value)
                    y_bottom = y_ram(baseline)
                    svg.append(
                        f'<rect x="{cx:.2f}" y="{y_top:.2f}" width="{sample_w:.2f}" '
                        f'height="{max(1.0, y_bottom - y_top):.2f}" fill="{COLORS[color_key]}" '
                        f'stroke="#3a3a3a" stroke-width="0.4"/>'
                    )
                    baseline += value
            # Thin line keeps the original guard-derived run delta visible over the attribution bars.
            ram_points = [(x(ts), y_ram(value)) for ts, value in zip(ram_ts, used_ram)]
            polyline(svg, ram_points, "#222222", 1.6)
            for _, color_key, keys in overlay_specs:
                points = []
                for row in mem_breakdown:
                    value = sum(max(0.0, row.get(key, 0.0)) for key in keys)
                    points.append((x(row["ts"]), y_ram(value)))
                polyline(svg, points, COLORS[color_key], 1.2)
        else:
            ram_points = [(x(ts), y_ram(value)) for ts, value in zip(ram_ts, used_ram)]
            polyline(svg, ram_points, COLORS["ram"], 2.5)
        max_idx = max(range(len(used_ram)), key=lambda i: used_ram[i])
        max_xx, max_yy = x(ram_ts[max_idx]), y_ram(used_ram[max_idx])
        svg.append(f'<circle cx="{max_xx:.2f}" cy="{max_yy:.2f}" r="4.00" fill="{COLORS["guard"]}" stroke="#333" stroke-width="1"/>')
        text(svg, max_xx + 8, max_yy - 8, f"peak {used_ram[max_idx]:.0f} GiB", 11)
        text(svg, left - 12, ram_top + ram_h / 2, "Run RAM Used (GiB)", 12, "end")
        text(svg, left + plot_w / 2, ram_top + ram_h + 43, "Elapsed time since run start (s)", 13, "middle")
        text(svg, left, ram_top - 12, "Run RAM Usage", 13, "start", "bold")
        if mem_breakdown:
            lx, ly = left + plot_w - 235, ram_top + 18
            svg.append(f'<rect x="{lx-12}" y="{ly-18}" width="226" height="183" fill="white" stroke="#555" stroke-width="1"/>')
            for j, (label, color_key) in enumerate(stack_specs):
                yy = ly + j * 20
                svg.append(f'<rect x="{lx}" y="{yy-10}" width="14" height="11" fill="{COLORS[color_key]}" stroke="#333" stroke-width="0.5"/>')
                text(svg, lx + 22, yy, label, 10)
            line_y = ly + len(stack_specs) * 20 - 3
            line(svg, lx, line_y, lx + 18, line_y, "#222222", 2)
            text(svg, lx + 22, line_y + 4, "Run RAM delta", 10)
            for k, (label, color_key, _) in enumerate(overlay_specs):
                yy = line_y + 20 + k * 20
                line(svg, lx, yy - 3, lx + 18, yy - 3, COLORS[color_key], 2)
                text(svg, lx + 22, yy + 1, label, 10)
        else:
            lx, ly = left + plot_w - 165, ram_top + 18
            svg.append(f'<rect x="{lx-12}" y="{ly-18}" width="142" height="32" fill="white" stroke="#555" stroke-width="1"/>')
            line(svg, lx, ly - 3, lx + 22, ly - 3, COLORS["ram"], 3)
            text(svg, lx + 30, ly + 1, "RAM used", 11)

    write_svg(out_path, width, height, svg)


def make_ram(log_dir, out_path):
    ts, ram, delta = read_safety_rows(log_dir)
    min_ts = min(ts)
    xs = [t - min_ts for t in ts]
    max_x = max(xs) or 1
    min_y = max(0, math.floor((min(ram) - 10) / 10) * 10)
    max_y = math.ceil((max(ram) + 10) / 10) * 10

    width, height = 980, 520
    left, right, top, bottom = 85, 170, 52, 70
    plot_w, plot_h = width - left - right, height - top - bottom

    def x(v):
        return left + v / max_x * plot_w

    def y(v):
        return top + (max_y - v) / (max_y - min_y) * plot_h

    svg = []
    text(svg, width / 2, 27, "Host RAM During SkyRL/OpenHands Run", 17, "middle", "bold")
    svg.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="white" stroke="#333" stroke-width="1"/>')

    for i in range(6):
        val = min_y + (max_y - min_y) * i / 5
        yy = y(val)
        line(svg, left, yy, left + plot_w, yy, "#dddddd")
        text(svg, left - 10, yy + 4, f"{val:.0f}", 11, "end")
    for i in range(8):
        val = max_x * i / 7
        xx = x(val)
        line(svg, xx, top, xx, top + plot_h, "#eeeeee")
        text(svg, xx, top + plot_h + 20, f"{val:.0f}", 11, "middle")

    polyline(svg, [(x(a), y(b)) for a, b in zip(xs, ram)], COLORS["ram"], 2.5)
    polyline(svg, [(x(a), y(120.0)) for a in (0, max_x)], COLORS["guard"], 2)
    polyline(svg, [(x(a), y(max_y - c)) for a, c in zip(xs, delta)], "#9C755F", 1.8)

    text(svg, left + plot_w / 2, height - 22, "Elapsed time since run start (s)", 13, "middle")
    text(svg, 18, top + plot_h / 2, "Available RAM (GiB)", 13, "middle")
    svg[-1] = svg[-1].replace('text-anchor="middle"', 'text-anchor="middle" transform="rotate(-90 18.00 %.2f)"' % (top + plot_h / 2), 1)

    lx, ly = width - right + 25, top + 20
    svg.append(f'<rect x="{lx-12}" y="{ly-18}" width="132" height="78" fill="white" stroke="#555" stroke-width="1"/>')
    for j, (label, color) in enumerate([
        ("Available RAM", COLORS["ram"]),
        ("120 GiB guard", COLORS["guard"]),
        ("RAM delta", "#9C755F"),
    ]):
        yy = ly + j * 23
        line(svg, lx, yy - 3, lx + 22, yy - 3, color, 3)
        text(svg, lx + 30, yy + 1, label, 11)

    text(svg, left + plot_w - 4, y(ram[-1]) - 8, f"end {ram[-1]:.0f} GiB", 11, "end")
    text(svg, left + plot_w - 4, y(min(ram)) + 16, f"min {min(ram):.0f} GiB", 11, "end")
    write_svg(out_path, width, height, svg)


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: plot_skyrl_characterization.py LOG_DIR TIMELINE_SVG RAM_SVG [COMBINED_SVG]")
    log_dir = Path(sys.argv[1])
    make_timeline(log_dir, Path(sys.argv[2]))
    make_ram(log_dir, Path(sys.argv[3]))
    if len(sys.argv) == 5:
        make_timeline(log_dir, Path(sys.argv[4]), combined_ram=True)


if __name__ == "__main__":
    main()
