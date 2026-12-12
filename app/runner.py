from __future__ import annotations
import asyncio, json, time, uuid
from datetime import datetime, timezone
from pathlib import Path
import httpx
from .metrics import summarize, host_metrics, ResourcePeak

class BenchmarkRunner:
    def __init__(self, platforms: dict, broadcaster):
        self.platforms = platforms
        self.broadcaster = broadcaster
        self.active = False
        self.cancel_event = asyncio.Event()

    async def _request(self, client, name, cfg, payload, timeout):
        started = time.perf_counter()
        first_token_at = None
        chunks = []
        stamps = []
        usage = {}
        error = None
        try:
            headers = {"Content-Type": "application/json"}
            if cfg.get("api_key"):
                headers["Authorization"] = f"Bearer {cfg['api_key']}"
            url = cfg["base_url"].rstrip("/") + "/v1/chat/completions"
            async with client.stream("POST", url, headers=headers, json=payload, timeout=timeout) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            now = time.perf_counter()
                            if first_token_at is None:
                                first_token_at = now
                            stamps.append(now)
                            chunks.append(content)
            ended = time.perf_counter()
            text = "".join(chunks)
            elapsed = ended - started
            ttft = (first_token_at - started) * 1000 if first_token_at else elapsed * 1000
            completion_tokens = usage.get("completion_tokens")
            # If the server does not return usage, use a clearly labelled rough estimate.
            estimated = completion_tokens is None
            if estimated:
                completion_tokens = max(1, round(len(text) / 4)) if text else 0
            decode_time = max(ended - first_token_at, 0.001) if first_token_at else elapsed
            # Gaps between streamed chunks. Servers may batch several tokens per chunk, so this approximates ITL.
            itl = [round((b - a) * 1000, 2) for a, b in zip(stamps, stamps[1:])]
            tpot = round(decode_time * 1000 / (completion_tokens - 1), 2) if first_token_at and completion_tokens and completion_tokens > 1 else None
            return {
                "tpot_ms": tpot, "itl_ms": itl,
                "platform": name, "success": True, "ttft_ms": round(ttft, 2),
                "latency_ms": round(elapsed * 1000, 2),
                "completion_tokens": int(completion_tokens or 0),
                "prompt_tokens": usage.get("prompt_tokens"),
                "output_tokens_per_sec": round((completion_tokens or 0) / decode_time, 2),
                "token_count_estimated": estimated, "response_preview": text[:160]
            }
        except Exception as exc:
            return {"platform": name, "success": False, "latency_ms": round((time.perf_counter()-started)*1000, 2),
                    "error": (f"{type(exc).__name__}: {exc}".strip(": ") + (" (server not responding; still loading or out of GPU memory?)" if isinstance(exc, httpx.TimeoutException) else ""))[:500]}

    async def run(self, request):
        if self.active:
            raise RuntimeError("A benchmark is already running.")
        self.active = True
        self.cancel_event.clear()
        run_id = str(uuid.uuid4())
        all_results = {}
        try:
            selected = [n for n in request.platforms if n in self.platforms and self.platforms[n].get("enabled")]
            if not selected:
                raise ValueError("Select at least one enabled platform.")
            await self.broadcaster({"type":"run_started", "run_id":run_id, "platforms":selected,
                                    "started_at":datetime.now(timezone.utc).isoformat()})
            for name in selected:
                if self.cancel_event.is_set():
                    break
                cfg = self.platforms[name]
                model = cfg["model"]
                payload = {"model":model, "messages":[{"role":"user","content":request.prompt}],
                           "max_tokens":request.max_tokens, "temperature":request.temperature,
                           "stream":True, "stream_options":{"include_usage":True}}
                peak = ResourcePeak()
                stop_sampling = asyncio.Event()
                async def sample_resources():
                    while not stop_sampling.is_set():
                        peak.update(await asyncio.to_thread(host_metrics))
                        try:
                            await asyncio.wait_for(stop_sampling.wait(), 1.0)
                        except asyncio.TimeoutError:
                            pass
                async with httpx.AsyncClient() as client:
                    for _ in range(request.warmup_requests):
                        if self.cancel_event.is_set(): break
                        await self._request(client, name, cfg, payload, request.timeout_seconds)
                    samples, completed = [], 0
                    sampler = asyncio.create_task(sample_resources())
                    started = time.perf_counter()
                    sem = asyncio.Semaphore(request.concurrency)
                    async def worker(index):
                        nonlocal completed
                        async with sem:
                            if self.cancel_event.is_set(): return
                            sample = await self._request(client, name, cfg, payload, request.timeout_seconds)
                            samples.append(sample)
                            completed += 1
                            elapsed = max(time.perf_counter()-started, .001)
                            snapshot = summarize(samples, elapsed)
                            await self.broadcaster({
                                "type":"sample", "run_id":run_id, "platform":name,
                                "sample":sample, "progress":completed, "target":request.requests,
                                "summary":snapshot, "host":host_metrics(), "resources":peak.peak
                            })
                    tasks = [asyncio.create_task(worker(i)) for i in range(request.requests)]
                    await asyncio.gather(*tasks)
                    elapsed = time.perf_counter()-started
                    stop_sampling.set()
                    await sampler
                    summary = summarize(samples, elapsed)
                    all_results[name] = {"model":model, "elapsed_seconds":round(elapsed,3),
                                         "summary":summary, "resources_peak":peak.peak, "samples":samples}
                    await self.broadcaster({"type":"platform_complete","run_id":run_id,
                                            "platform":name,"result":all_results[name]})
            report = {"run_id":run_id, "created_at":datetime.now(timezone.utc).isoformat(),
                      "configuration":request.model_dump(), "results":all_results}
            Path("results").mkdir(exist_ok=True)
            Path(f"results/{run_id}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            await self.broadcaster({"type":"run_complete","run_id":run_id,"results":all_results})
            return report
        finally:
            self.active = False

    def cancel(self):
        self.cancel_event.set()
