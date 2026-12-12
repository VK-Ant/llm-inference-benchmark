from app.metrics import summarize, percentile

def test_percentile():
    assert percentile([1, 2, 3, 4, 5], .95) == 4.8

def test_summary():
    samples = [
        {"success": True, "ttft_ms": 100, "latency_ms": 500, "completion_tokens": 50, "output_tokens_per_sec": 125},
        {"success": True, "ttft_ms": 200, "latency_ms": 700, "completion_tokens": 70, "output_tokens_per_sec": 140},
        {"success": False, "error": "timeout"},
    ]
    result = summarize(samples, 2)
    assert result["completed"] == 2
    assert result["failed"] == 1
    assert result["output_tokens_per_second"] == 60
    assert result["ttft_ms_avg"] == 150


def test_new_metrics():
    samples = [
        {"success": True, "ttft_ms": 100, "latency_ms": 500, "completion_tokens": 50, "output_tokens_per_sec": 125, "tpot_ms": 8.0, "itl_ms": [7, 8, 9]},
        {"success": False, "error": "x"},
    ]
    r = summarize(samples, 2)
    assert r["success_rate_pct"] == 50
    assert r["tpot_ms_avg"] == 8.0
    assert r["itl_ms_p50"] == 8
    assert r["ttft_ms_p99"] == 100
