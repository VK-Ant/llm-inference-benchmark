from __future__ import annotations
import math
import time
import subprocess
import psutil

def percentile(values: list[float], p: float):
    if not values:
        return None
    xs = sorted(values)
    idx = (len(xs) - 1) * p
    lo, hi = math.floor(idx), math.ceil(idx)
    return xs[lo] if lo == hi else xs[lo] * (hi - idx) + xs[hi] * (idx - lo)

def summarize(samples: list[dict], elapsed: float) -> dict:
    ok = [s for s in samples if s.get("success")]
    ttft = [s["ttft_ms"] for s in ok if s.get("ttft_ms") is not None]
    total = [s["latency_ms"] for s in ok if s.get("latency_ms") is not None]
    tps = [s["output_tokens_per_sec"] for s in ok if s.get("output_tokens_per_sec") is not None]
    out_tokens = sum(s.get("completion_tokens") or 0 for s in ok)
    tpot = [s["tpot_ms"] for s in ok if s.get("tpot_ms") is not None]
    itl = [g for s in ok for g in (s.get("itl_ms") or [])]
    r = lambda v: round(v, 2) if v is not None else None
    return {
        "success_rate_pct": round(100 * len(ok) / len(samples), 1) if samples else None,
        "ttft_ms_p99": r(percentile(ttft, .99)),
        "tpot_ms_avg": round(sum(tpot)/len(tpot), 2) if tpot else None,
        "tpot_ms_p95": r(percentile(tpot, .95)),
        "itl_ms_p50": r(percentile(itl, .50)),
        "itl_ms_p95": r(percentile(itl, .95)),
        "itl_ms_p99": r(percentile(itl, .99)),
        "completed": len(ok), "failed": len(samples) - len(ok),
        "requests_per_second": round(len(ok) / elapsed, 3) if elapsed > 0 else 0,
        "output_tokens_per_second": round(out_tokens / elapsed, 3) if elapsed > 0 else 0,
        "ttft_ms_avg": round(sum(ttft)/len(ttft), 2) if ttft else None,
        "ttft_ms_p50": round(percentile(ttft, .50), 2) if ttft else None,
        "ttft_ms_p95": round(percentile(ttft, .95), 2) if ttft else None,
        "latency_ms_avg": round(sum(total)/len(total), 2) if total else None,
        "latency_ms_p50": round(percentile(total, .50), 2) if total else None,
        "latency_ms_p95": round(percentile(total, .95), 2) if total else None,
        "latency_ms_p99": round(percentile(total, .99), 2) if total else None,
        "mean_decode_tokens_per_sec": round(sum(tps)/len(tps), 2) if tps else None,
        "completion_tokens": out_tokens,
    }

def host_metrics() -> dict:
    result = {"cpu_percent": psutil.cpu_percent(interval=None), "memory_percent": psutil.virtual_memory().percent}
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True
        )
        row = p.stdout.strip().splitlines()[0].split(",")
        result["gpu"] = {
            "utilization_percent": float(row[0].strip()),
            "memory_used_mb": float(row[1].strip()),
            "memory_total_mb": float(row[2].strip()),
            "power_w": float(row[3].strip()) if row[3].strip() not in ("[N/A]", "N/A") else None,
            "temperature_c": float(row[4].strip())
        }
    except Exception:
        result["gpu"] = None
    return result


class ResourcePeak:
    """Tracks the peak host and GPU usage seen while one engine is being benchmarked."""
    def __init__(self):
        self.peak = {"cpu_percent": 0.0, "memory_percent": 0.0, "gpu_util_percent": None,
                     "vram_used_mb": None, "vram_total_mb": None, "power_w": None, "temperature_c": None}

    def update(self, h: dict):
        pk = self.peak
        pk["cpu_percent"] = max(pk["cpu_percent"], h.get("cpu_percent") or 0)
        pk["memory_percent"] = max(pk["memory_percent"], h.get("memory_percent") or 0)
        g = h.get("gpu")
        if g:
            for key, src in (("gpu_util_percent", "utilization_percent"), ("vram_used_mb", "memory_used_mb"),
                             ("power_w", "power_w"), ("temperature_c", "temperature_c")):
                v = g.get(src)
                if v is not None:
                    pk[key] = v if pk[key] is None else max(pk[key], v)
            pk["vram_total_mb"] = g.get("memory_total_mb")
