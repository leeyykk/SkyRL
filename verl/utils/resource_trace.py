import contextlib
import json
import os
import socket
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional

import torch


_GIB = 1024 ** 3


def enabled() -> bool:
    return bool(os.environ.get("SKYRL_DEEP_RESOURCE_TRACE_PATH"))


def _trace_path() -> Optional[Path]:
    path = os.environ.get("SKYRL_DEEP_RESOURCE_TRACE_PATH")
    return Path(path) if path else None


def _rank_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            info["rank"] = torch.distributed.get_rank()
            info["world_size"] = torch.distributed.get_world_size()
        except Exception:
            pass
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "CUDA_VISIBLE_DEVICES"):
        if key in os.environ:
            info[key.lower()] = os.environ[key]
    return info


def _meminfo() -> Dict[str, float]:
    wanted = {
        "MemAvailable": "host_mem_available_gib",
        "MemFree": "host_mem_free_gib",
        "Cached": "host_cached_gib",
        "SReclaimable": "host_sreclaimable_gib",
        "Buffers": "host_buffers_gib",
        "AnonPages": "host_anon_pages_gib",
        "Slab": "host_slab_gib",
    }
    out: Dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in wanted:
                out[wanted[key]] = int(value.strip().split()[0]) * 1024 / _GIB
    except OSError:
        pass
    return out


def _proc_io() -> Dict[str, int]:
    out: Dict[str, int] = {}
    try:
        for line in Path(f"/proc/{os.getpid()}/io").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("read_bytes", "write_bytes", "rchar", "wchar", "syscr", "syscw"):
                out[f"proc_io_{key}"] = int(value.strip())
    except OSError:
        pass
    return out


def _proc_status() -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        for line in Path(f"/proc/{os.getpid()}/status").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("VmRSS", "VmHWM", "VmSize", "RssAnon", "RssFile", "RssShmem"):
                out[f"proc_{key.lower()}_gib"] = int(value.strip().split()[0]) * 1024 / _GIB
    except OSError:
        pass
    return out


def _cuda_snapshot() -> Dict[str, Any]:
    out: Dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        return out
    try:
        device = torch.cuda.current_device()
        out.update(
            {
                "cuda_device": device,
                "cuda_device_name": torch.cuda.get_device_name(device),
                "cuda_allocated_gib": torch.cuda.memory_allocated(device) / _GIB,
                "cuda_reserved_gib": torch.cuda.memory_reserved(device) / _GIB,
                "cuda_max_allocated_gib": torch.cuda.max_memory_allocated(device) / _GIB,
                "cuda_max_reserved_gib": torch.cuda.max_memory_reserved(device) / _GIB,
            }
        )
        free_b, total_b = torch.cuda.mem_get_info(device)
        out["cuda_driver_free_gib"] = free_b / _GIB
        out["cuda_driver_total_gib"] = total_b / _GIB
        out["cuda_driver_used_gib"] = (total_b - free_b) / _GIB
    except Exception as exc:
        out["cuda_snapshot_error"] = repr(exc)
    return out


def _base_record(event: str, phase: str, role: Optional[str]) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "ts": time.time(),
        "iso_ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "event": event,
        "phase": phase,
        "role": role,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
    }
    record.update(_rank_info())
    record.update(_meminfo())
    record.update(_proc_status())
    record.update(_proc_io())
    record.update(_cuda_snapshot())
    return record


def emit(event: str, phase: str, role: Optional[str] = None, extra: Optional[Mapping[str, Any]] = None) -> None:
    path = _trace_path()
    if path is None:
        return
    record = _base_record(event=event, phase=phase, role=role)
    if extra:
        record.update(_jsonable_dict(extra))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        # Tracing must never affect training.
        return


@contextlib.contextmanager
def trace_phase(
    phase: str,
    role: Optional[str] = None,
    extra_start: Optional[Callable[[], Mapping[str, Any]] | Mapping[str, Any]] = None,
    extra_end: Optional[Callable[[], Mapping[str, Any]] | Mapping[str, Any]] = None,
    sync_cuda: bool = False,
    reset_peak: bool = False,
):
    if not enabled():
        yield
        return
    if reset_peak and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    start = time.time()
    emit("begin", phase, role, _resolve_extra(extra_start))
    try:
        yield
    finally:
        if sync_cuda and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        extra = {"elapsed_s": time.time() - start}
        extra.update(_resolve_extra(extra_end))
        emit("end", phase, role, extra)


def _resolve_extra(extra: Optional[Callable[[], Mapping[str, Any]] | Mapping[str, Any]]) -> Dict[str, Any]:
    if extra is None:
        return {}
    try:
        value = extra() if callable(extra) else extra
        return dict(value or {})
    except Exception as exc:
        return {"trace_extra_error": repr(exc)}


def _jsonable_dict(data: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, torch.Size):
            out[key] = list(value)
        elif isinstance(value, torch.dtype):
            out[key] = str(value)
        elif isinstance(value, torch.device):
            out[key] = str(value)
        else:
            out[key] = value
    return out


def tensor_bytes(tensor: Any) -> int:
    if not torch.is_tensor(tensor):
        return 0
    try:
        return tensor.numel() * tensor.element_size()
    except Exception:
        return 0


def tensor_collection_summary(prefix: str, values: Mapping[str, Any] | Iterable[Any]) -> Dict[str, Any]:
    items = values.items() if isinstance(values, Mapping) else enumerate(values)
    total = 0
    cuda = 0
    cpu = 0
    count = 0
    shapes: Dict[str, Any] = {}
    for key, value in items:
        if not torch.is_tensor(value):
            continue
        size = tensor_bytes(value)
        total += size
        count += 1
        if value.is_cuda:
            cuda += size
        else:
            cpu += size
        if len(shapes) < 20:
            shapes[str(key)] = {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    return {
        f"{prefix}_tensor_count": count,
        f"{prefix}_bytes": total,
        f"{prefix}_gib": total / _GIB,
        f"{prefix}_cuda_gib": cuda / _GIB,
        f"{prefix}_cpu_gib": cpu / _GIB,
        f"{prefix}_sample_tensors": shapes,
    }


def dataproto_summary(prefix: str, data: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    batch = getattr(data, "batch", None)
    if batch is not None:
        try:
            out.update(tensor_collection_summary(f"{prefix}_batch", dict(batch.items())))
            out[f"{prefix}_batch_size"] = list(batch.batch_size)
        except Exception as exc:
            out[f"{prefix}_batch_summary_error"] = repr(exc)
    non_tensor = getattr(data, "non_tensor_batch", None)
    if non_tensor is not None:
        try:
            out[f"{prefix}_non_tensor_keys"] = sorted(list(non_tensor.keys()))
        except Exception:
            pass
    return out


def module_parameter_summary(prefix: str, module: Any) -> Dict[str, Any]:
    total = 0
    cuda = 0
    cpu = 0
    trainable = 0
    count = 0
    try:
        params = list(module.parameters())
    except Exception as exc:
        return {f"{prefix}_param_summary_error": repr(exc)}
    for param in params:
        size = tensor_bytes(param)
        total += size
        count += 1
        if param.is_cuda:
            cuda += size
        else:
            cpu += size
        if getattr(param, "requires_grad", False):
            trainable += size
    return {
        f"{prefix}_param_count": count,
        f"{prefix}_param_gib": total / _GIB,
        f"{prefix}_param_cuda_gib": cuda / _GIB,
        f"{prefix}_param_cpu_gib": cpu / _GIB,
        f"{prefix}_trainable_param_gib": trainable / _GIB,
    }


def optimizer_state_summary(prefix: str, optimizer: Any) -> Dict[str, Any]:
    total = 0
    cuda = 0
    cpu = 0
    count = 0
    try:
        states = optimizer.state.values()
    except Exception as exc:
        return {f"{prefix}_optimizer_summary_error": repr(exc)}
    for state in states:
        if not isinstance(state, Mapping):
            continue
        for value in state.values():
            if torch.is_tensor(value):
                size = tensor_bytes(value)
                total += size
                count += 1
                if value.is_cuda:
                    cuda += size
                else:
                    cpu += size
    return {
        f"{prefix}_optimizer_tensor_count": count,
        f"{prefix}_optimizer_state_gib": total / _GIB,
        f"{prefix}_optimizer_state_cuda_gib": cuda / _GIB,
        f"{prefix}_optimizer_state_cpu_gib": cpu / _GIB,
    }
