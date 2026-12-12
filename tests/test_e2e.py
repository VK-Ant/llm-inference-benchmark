import asyncio, importlib.util, pathlib, threading, time
import httpx, uvicorn
from app.runner import BenchmarkRunner
from app.schemas import RunRequest

spec = importlib.util.spec_from_file_location("mock", pathlib.Path(__file__).parent.parent / "scripts" / "mock_server.py")
mock = importlib.util.module_from_spec(spec); spec.loader.exec_module(mock)

def test_runner_against_mock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = uvicorn.Server(uvicorn.Config(mock.app, port=9123, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True); t.start()
    for _ in range(50):
        try:
            httpx.get("http://127.0.0.1:9123/docs"); break
        except Exception:
            time.sleep(0.1)
    events = []
    async def bc(m): events.append(m)
    platforms = {"mock": {"enabled": True, "base_url": "http://127.0.0.1:9123", "model": "m"}}
    req = RunRequest(platforms=["mock"], prompt="hi", max_tokens=8, requests=4, concurrency=2, warmup_requests=0, timeout_seconds=10, temperature=0, stream=True)
    report = asyncio.run(BenchmarkRunner(platforms, bc).run(req))
    server.should_exit = True
    assert any(e["type"] == "run_complete" for e in events)
    assert all(x["success"] for x in report["results"]["mock"]["samples"])
