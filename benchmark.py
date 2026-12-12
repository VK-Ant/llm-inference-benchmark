"""Single-file LLM inference benchmark for Ollama, vLLM, SGLang and llm-d.

Run from VS Code (press Run) or:  python benchmark.py --help
Needs only:  pip install httpx
Every engine must expose an OpenAI-compatible /v1/chat/completions stream.
"""
import argparse, asyncio, csv, json, statistics, subprocess, time
from datetime import datetime
from pathlib import Path
import httpx

# ---- EDIT THESE (or pass --model / --url on the command line) ----------------
PLATFORMS = {
    "ollama": {"url": "http://localhost:11434", "model": "qwen2.5:1.5b"},
    "vllm":   {"url": "http://localhost:8000",  "model": "Qwen/Qwen2.5-1.5B-Instruct"},
    "sglang": {"url": "http://localhost:30000", "model": "Qwen/Qwen2.5-1.5B-Instruct"},
    "llm-d":  {"url": "http://localhost:8081",  "model": "Qwen/Qwen2.5-1.5B-Instruct"},
}
DEFAULT_RUN = ["ollama"]   # which engines run when you just press Run
PROMPT = "Explain continuous batching in LLM inference in three short paragraphs."
MAX_TOKENS, REQUESTS, CONCURRENCY, WARMUP, TIMEOUT = 128, 10, 1, 1, 180
# ------------------------------------------------------------------------------


async def one_request(client, cfg, prompt, max_tokens, timeout):
    body = {"model": cfg["model"], "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = None
    text, usage, stamps = [], {}, []
    try:
        async with client.stream("POST", cfg["url"].rstrip("/") + "/v1/chat/completions",
                                 json=body, timeout=timeout) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                usage = ev.get("usage") or usage
                ch = ev.get("choices") or []
                piece = (ch[0].get("delta") or {}).get("content") if ch else None
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    stamps.append(now)
                    text.append(piece)
        end = time.perf_counter()
        out = "".join(text)
        tokens = usage.get("completion_tokens")
        estimated = tokens is None
        if estimated:
            tokens = max(1, round(len(out) / 4)) if out else 0
        decode = max(end - first, 1e-3) if first else end - t0
        # Gaps between streamed chunks; servers may batch tokens, so ITL is approximate.
        itl = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
        tpot = decode * 1000 / (tokens - 1) if first and tokens > 1 else None
        return {"ok": True, "itl": itl, "tpot_ms": tpot, "ttft_ms": ((first or end) - t0) * 1000, "latency_ms": (end - t0) * 1000,
                "tokens": tokens, "tok_per_s": tokens / decode, "estimated": estimated}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}


def pct(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def gpu_sample():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3).stdout
        u, m, p, t = [float(x) for x in o.strip().splitlines()[0].split(",")]
        return {"util": u, "vram_mb": m, "power_w": p, "temp_c": t}
    except Exception:
        return None


async def bench(name, cfg, a):
    print(f"\n== {name}  {cfg['url']}  model={cfg['model']}")
    gpu_peak = {"util": 0, "vram_mb": 0, "power_w": 0, "temp_c": 0}
    stop = asyncio.Event()

    async def poll():
        while not stop.is_set():
            s = gpu_sample()
            if s:
                for k in gpu_peak:
                    gpu_peak[k] = max(gpu_peak[k], s[k])
            await asyncio.sleep(1)

    async with httpx.AsyncClient() as client:
        for _ in range(a.warmup):
            w = await one_request(client, cfg, a.prompt, a.max_tokens, a.timeout)
            if not w["ok"]:
                print(f"   FAILED on warmup: {w['error']}\n   Is the server running and the model name correct?")
                return {"platform": name, "error": w["error"]}
        poller = asyncio.create_task(poll())
        sem, results, done = asyncio.Semaphore(a.concurrency), [], 0
        t0 = time.perf_counter()

        async def worker():
            nonlocal done
            async with sem:
                r = await one_request(client, cfg, a.prompt, a.max_tokens, a.timeout)
                results.append(r)
                done += 1
                print(f"   [{done}/{a.requests}] " + (f"ttft={r['ttft_ms']:.0f}ms total={r['latency_ms']:.0f}ms "
                      f"{r['tok_per_s']:.1f} tok/s" if r["ok"] else f"error: {r['error']}"))

        await asyncio.gather(*[worker() for _ in range(a.requests)])
        elapsed = time.perf_counter() - t0
        stop.set()
        await poller

    ok = [r for r in results if r["ok"]]
    row = {"platform": name, "model": cfg["model"], "requests": a.requests, "concurrency": a.concurrency,
           "ok": len(ok), "failed": len(results) - len(ok), "success_pct": round(100 * len(ok) / len(results), 1),
           "elapsed_s": round(elapsed, 2)}
    if ok:
        lat, ttft = [r["latency_ms"] for r in ok], [r["ttft_ms"] for r in ok]
        toks = sum(r["tokens"] for r in ok)
        tpots = [r["tpot_ms"] for r in ok if r["tpot_ms"] is not None]
        itls = [g for r in ok for g in r["itl"]]
        if tpots:
            row.update({"tpot_avg_ms": round(statistics.mean(tpots), 2), "tpot_p95_ms": round(pct(tpots, 95), 2)})
        if itls:
            row.update({"itl_p50_ms": round(pct(itls, 50), 2), "itl_p95_ms": round(pct(itls, 95), 2),
                        "itl_p99_ms": round(pct(itls, 99), 2)})
        row.update({
            "req_per_s": round(len(ok) / elapsed, 2), "out_tok_per_s": round(toks / elapsed, 1),
            "decode_tok_per_s": round(statistics.mean(r["tok_per_s"] for r in ok), 1),
            "ttft_p50_ms": round(pct(ttft, 50)), "ttft_p95_ms": round(pct(ttft, 95)), "ttft_p99_ms": round(pct(ttft, 99)),
            "lat_p50_ms": round(pct(lat, 50)), "lat_p95_ms": round(pct(lat, 95)), "lat_p99_ms": round(pct(lat, 99)),
            "tokens_estimated": any(r["estimated"] for r in ok)})
    if gpu_peak["vram_mb"]:
        row.update({"gpu_util_peak": gpu_peak["util"], "vram_peak_mb": gpu_peak["vram_mb"],
                    "power_peak_w": gpu_peak["power_w"], "temp_peak_c": gpu_peak["temp_c"]})
    return row


def show(rows):
    keys = ["platform", "success_pct", "req_per_s", "out_tok_per_s", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms",
            "tpot_avg_ms", "itl_p95_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms",
            "gpu_util_peak", "vram_peak_mb", "power_peak_w", "temp_peak_c"]
    print("\n" + "  ".join(f"{k:>14}" for k in keys))
    for r in rows:
        print("  ".join(f"{str(r.get(k, '-')):>14}" for k in keys))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platforms", nargs="+", default=DEFAULT_RUN, choices=list(PLATFORMS))
    ap.add_argument("--all", action="store_true", help="run every platform, one after another")
    ap.add_argument("--model", help="override model name (single platform only)")
    ap.add_argument("--url", help="override base URL (single platform only)")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--requests", type=int, default=REQUESTS)
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--timeout", type=int, default=TIMEOUT)
    a = ap.parse_args()
    names = list(PLATFORMS) if a.all else a.platforms
    rows = []
    for n in names:  # sequential on purpose: one engine at a time on an 8 GB GPU
        cfg = dict(PLATFORMS[n])
        if len(names) == 1:
            cfg["model"], cfg["url"] = a.model or cfg["model"], a.url or cfg["url"]
        rows.append(asyncio.run(bench(n, cfg, a)))
    show([r for r in rows if "error" not in r])
    out = Path("results"); out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"bench-{stamp}.json").write_text(json.dumps(rows, indent=2))
    good = [r for r in rows if "error" not in r]
    if good:
        cols = sorted({k for r in good for k in r})
        with open(out / f"bench-{stamp}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(good)
    print(f"\nSaved results/bench-{stamp}.json and .csv")


if __name__ == "__main__":
    main()
