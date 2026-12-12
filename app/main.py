from __future__ import annotations
import asyncio, json, os, time
import httpx
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from .config import load_platforms
from .schemas import RunRequest, PlatformUpdate
from .runner import BenchmarkRunner
from .metrics import host_metrics

app = FastAPI(title="LLM Inference Benchmark", version="0.7.0",
              description="Real-time benchmark dashboard for Ollama, vLLM, SGLang and llm-d.")
platforms = load_platforms()
clients: set[WebSocket] = set()
runner = None
latest_host = host_metrics()

async def broadcast(message):
    dead = []
    for ws in list(clients):
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)

@app.on_event("startup")
async def startup():
    global runner
    runner = BenchmarkRunner(platforms, broadcast)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
async def health():
    return {"status":"ok","active":bool(runner and runner.active)}

@app.get("/api/platforms")
async def get_platforms():
    return {name: {"enabled":cfg.get("enabled",False), "base_url":cfg.get("base_url"),
                   "model":cfg.get("model")} for name,cfg in platforms.items()}

@app.patch("/api/platforms/{name}")
async def update_platform(name: str, update: PlatformUpdate):
    if name not in platforms:
        raise HTTPException(404, "Unknown platform")
    for key, value in update.model_dump(exclude_none=True).items():
        platforms[name][key] = value
    return {"platform":name,"updated":True}

async def _probe(name, cfg):
    """Probe an OpenAI-compatible /v1/models endpoint with a generous startup/read timeout."""
    enabled = cfg.get("enabled", False)
    info = {"name": name, "enabled": enabled, "base_url": cfg.get("base_url"),
            "model": cfg.get("model"), "state": "failed", "latency_ms": None, "models": [], "error": None}
    if not enabled:
        info["state"] = "disabled"
        return info

    headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
    # Model servers can take time to become responsive while loading or warming a model.
    # Override with BENCHMARK_PROBE_TIMEOUT_SECONDS if needed.
    probe_timeout = max(5.0, float(os.getenv("BENCHMARK_PROBE_TIMEOUT_SECONDS", "30")))
    timeout = httpx.Timeout(probe_timeout, connect=min(5.0, probe_timeout))
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(cfg["base_url"].rstrip("/") + "/v1/models", headers=headers)
        info["latency_ms"] = round((time.perf_counter() - t0) * 1000)
        if response.status_code >= 400:
            info["error"] = f"HTTP {response.status_code}: {response.text[:160]}"
            return info
        try:
            info["models"] = [m.get("id") for m in (response.json().get("data") or []) if m.get("id")]
        except (ValueError, AttributeError, TypeError):
            info["error"] = "Endpoint responded, but /v1/models did not return the expected JSON format"
            return info
        info["state"] = "connected"
        if info["models"] and cfg.get("model") not in info["models"]:
            info["state"] = "model_missing"
            info["error"] = "Model not served by this endpoint. Available: " + ", ".join(info["models"][:5])
    except httpx.ConnectError as exc:
        info["error"] = f"Connection failed: {str(exc)[:140]}"
    except httpx.TimeoutException:
        info["error"] = f"Probe timed out after {probe_timeout:g}s; endpoint may still be loading or overloaded"
    except httpx.RequestError as exc:
        info["error"] = f"{type(exc).__name__}: {str(exc)[:140]}"
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {str(exc)[:140]}"
    return info

@app.get("/api/status")
async def status():
    return list(await asyncio.gather(*[_probe(n, c) for n, c in platforms.items()]))

@app.get("/api/results")
async def latest_results():
    """Newest saved result per engine across all reports in results/, so engines run one at a time can be compared."""
    latest = {}
    files = sorted(Path("results").glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    for f in files:
        try:
            report = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        cfg = report.get("configuration", {})
        for name, res in (report.get("results") or {}).items():
            summ = res.get("summary") or {}
            if name in latest or not (summ.get("completed") or summ.get("failed")):
                continue
            latest[name] = {"model": res.get("model"), "summary": summ, "resources_peak": res.get("resources_peak"),
                            "run_id": report.get("run_id"), "created_at": report.get("created_at"),
                            "workload": {k: cfg.get(k) for k in ("max_tokens", "requests", "concurrency", "prompt")}}
    return latest

@app.get("/api/host")
async def get_host():
    return host_metrics()

@app.post("/api/run")
async def run_benchmark(request: RunRequest):
    if runner is None:
        raise HTTPException(503, "Runner is starting")
    if runner.active:
        raise HTTPException(409, "A benchmark is already running")
    try:
        # Background task lets the HTTP request return immediately while WebSocket streams progress.
        asyncio.create_task(_run_guarded(request))
        return {"accepted":True,"message":"Benchmark started. Subscribe to /ws for live events."}
    except Exception as exc:
        raise HTTPException(400, str(exc))

async def _run_guarded(request):
    try:
        await runner.run(request)
    except Exception as exc:
        await broadcast({"type":"run_error","error":str(exc)})

@app.post("/api/stop")
async def stop_benchmark():
    if runner:
        runner.cancel()
    return {"accepted":True,"message":"Cancellation requested"}

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        await ws.send_json({"type":"connected","host":host_metrics()})
        while True:
            # Keep socket open; browser can send ping messages.
            await ws.receive_text()
    except WebSocketDisconnect:
        clients.discard(ws)
