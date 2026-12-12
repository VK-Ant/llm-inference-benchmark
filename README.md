<p align="center">
  <img src="assets/llm-inference-benchmark-hero.webp" alt="LLM Inference Benchmark — Compare, Measure, Optimize Ollama, vLLM, SGLang and llm-d" width="100%" />
</p>

<p align="center">
  <strong>Compare. Measure. Optimize.</strong><br/>
  An open-source Python framework for benchmarking LLM inference runtimes and deployments.
</p>

# LLM Inference Benchmark

An open-source Python framework to benchmark and compare **Ollama, vLLM, SGLang, and llm-d** through compatible inference endpoints. Measure latency, throughput, token generation speed, concurrency, and host resource utilization across inference deployments.

The project provides:
- A standalone Python benchmark (`benchmark.py`).
- A FastAPI dashboard with live WebSocket updates.
- Configurable model endpoints and workload settings.
- Latency, throughput, concurrency, and host telemetry summaries.
- JSON/CSV benchmark reports.
- Docker Compose and a basic Kubernetes deployment for the dashboard.

**Created as part of [Arikizui Lab](https://vk-ant.github.io/arikizui-lab/).**

> **Important distinction:** Ollama, vLLM, and SGLang are inference-serving runtimes. llm-d is a Kubernetes-oriented inference routing and orchestration layer. They are not interchangeable components. This benchmark connects to their serving endpoints; it does not install or manage the inference systems themselves.

## Project details

- Version: **0.7.0**
- Python: **3.10+** (Python 3.12 recommended)
- License: **Apache-2.0**
- llm-d is optional and disabled by default in the example configuration.

## Prerequisites

### Benchmark application

- Python 3.10 or newer (Python 3.12 recommended).
- Network access from the benchmark process to the inference endpoint(s).
- Ollama, vLLM, SGLang, or a correctly configured llm-d Gateway/Router endpoint.
- NVIDIA driver and `nvidia-smi` only if you want NVIDIA GPU telemetry.
- Docker Desktop only if you want to run the dashboard in Docker.
- `kubectl` and a Kubernetes cluster only if you want to deploy the dashboard to Kubernetes.

### Inference endpoints

The configured endpoint must be reachable from where the benchmark runs and provide the API expected by the adapter:
- `GET /v1/models`
- `POST /v1/chat/completions` with streaming support

Use the model identifier returned/accepted by the server. A successful connection check confirms endpoint reachability; run an actual benchmark request to verify generation.

### Resource guidance

Start with one inference server at a time if you are using a laptop or a GPU with limited VRAM. Use the same model, precision/quantization, prompt, output-token limit, request count, and concurrency when comparing runtimes. Avoid loading multiple large models simultaneously if they compete for the same GPU memory.

## Quick start — Windows PowerShell

Run these commands from the extracted project directory:

```powershell
# Create and activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install the project
python -m pip install --upgrade pip
pip install -e .

# Create your local platform configuration
Copy-Item .\config\platforms.example.yaml .\config\platforms.yaml

# Start the dashboard
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Open **http://localhost:8080**.

Keep `config/platforms.yaml` local. It is ignored by Git; commit `config/platforms.example.yaml` instead.

## Quick start — Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
cp config/platforms.example.yaml config/platforms.yaml
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Open **http://localhost:8080**.

## Configure inference endpoints

Edit `config/platforms.yaml`. The example configuration is:

```yaml
platforms:
  ollama:
    enabled: true
    base_url: http://localhost:11434
    model: qwen2.5:1.5b
    api_key: ""
    kind: openai_compatible
  vllm:
    enabled: true
    base_url: http://localhost:8000
    model: Qwen/Qwen2.5-1.5B-Instruct
    api_key: ""
    kind: openai_compatible
  sglang:
    enabled: true
    base_url: http://localhost:30000
    model: Qwen/Qwen2.5-1.5B-Instruct
    api_key: ""
    kind: openai_compatible
  llm-d:
    enabled: false
    # Replace with the actual reachable llm-d Gateway/Router inference endpoint.
    base_url: http://localhost:8081
    model: Qwen/Qwen2.5-1.5B-Instruct
    api_key: ""
    kind: openai_compatible
```

Change the URLs and model IDs to match your deployment. Do not assume that a router's metrics, control, or endpoint-picker service port is the inference API. Configure the actual Gateway/Router data-plane address that accepts the OpenAI-compatible chat-completions request.

### Network notes

- When running the dashboard natively on the same host as an inference server, `localhost` is often appropriate.
- When the dashboard runs inside Docker and inference runs on the Windows host, use `host.docker.internal` where supported.
- When the dashboard runs in Kubernetes, configure a service address reachable from the dashboard pod.

## Run a benchmark

1. Start the inference server you want to evaluate.
2. Open the dashboard and check the endpoint status.
3. Select the platform(s) to include.
4. Use the same prompt and output-token limit for each platform.
5. Start with 5–10 requests and concurrency `1`.
6. Increase concurrency gradually after confirming that the machine has sufficient resources.

The runner evaluates selected platforms sequentially to reduce GPU contention. Requests within each platform run use the configured concurrency.

For a fair comparison, keep model weights/revision, quantization, prompt, output-token limit, context length, warmup policy, concurrency, and hardware consistent.

## Standalone benchmark

The repository also includes a command-line benchmark:

```bash
python benchmark.py
python benchmark.py --platforms ollama vllm sglang
python benchmark.py --all --requests 20 --concurrency 4
python benchmark.py --platforms vllm --model Qwen/Qwen2.5-1.5B-Instruct --url http://localhost:8000
```

Use `python benchmark.py --help` to see the options supported by the checked-out version. Update the platform settings in `benchmark.py` as needed.

## Dashboard capabilities

- Endpoint connection status and diagnostics.
- Runtime endpoint and model configuration.
- Workload controls for prompt, output-token limit, request count, concurrency, warmups, timeout, and temperature.
- Live benchmark progress over WebSockets.
- Latency and throughput comparison summaries.
- JSON/CSV result downloads and saved run history.
- Optional host CPU, RAM, and NVIDIA GPU telemetry.

## Metrics and interpretation

| Metric | Meaning |
|---|---|
| TTFT | Time from request start until the first streamed content |
| TPOT | Time per output token after the first token, derived where token usage data is available |
| ITL | Time between streamed chunks; not necessarily token-level timing |
| End-to-end latency | Time from request start until the response stream completes |
| P50 / P95 / P99 | Latency percentiles |
| Requests/sec | Successful requests divided by benchmark elapsed time |
| Output tokens/sec | Output tokens divided by benchmark elapsed time |
| GPU utilization / VRAM / power / temperature | Host GPU samples when `nvidia-smi` is available |
| CPU / RAM | Host resource samples where supported |

### Measurement limitations

- TTFT is measured when the first streamed content arrives, not when the first HTTP byte arrives.
- If the server does not return token usage, output-token counts may be estimated. Check the report's estimate indicator before interpreting token-based metrics.
- ITL measured between streamed chunks is approximate because one chunk may contain multiple tokens. Exact token-level ITL requires token-level timestamps or server-side metrics.
- Host GPU samples are not attributed to an individual request or container.
- Telemetry availability depends on where the benchmark process runs and whether NVIDIA tooling is accessible.

Interpret results as measurements of the tested configuration and workload, not universal rankings of the inference systems.

## llm-d: separate deployment and evaluation

**llm-d is an optional, separately deployed experiment.** It is not installed by this repository and is not required to benchmark Ollama, vLLM, or SGLang. The `llm-d` platform is disabled by default.

Before enabling it, prepare a suitable Kubernetes environment and complete an llm-d deployment independently.

### llm-d prerequisites

The exact requirements depend on the selected llm-d deployment guide, model server, gateway provider, and model. At a minimum, plan for:

- A Kubernetes cluster with sufficient CPU, memory, storage, and supported accelerator resources for the chosen model-serving configuration.
- A working NVIDIA GPU device plugin/operator (for NVIDIA deployments), with GPU resources visible to Kubernetes nodes.
- `kubectl` configured with permissions to create namespaces and deploy the required resources.
- Helm.
- The required Kubernetes Gateway API and Gateway API Inference Extension (GAIE) CRDs for the selected llm-d deployment mode.
- An llm-d Router / Endpoint Picker (EPP), a compatible model server such as vLLM, and the required Gateway or standalone proxy/data plane.
- Model registry access and credentials where required (for example, a Hugging Face token for gated models).
- A reachable inference Gateway/Router endpoint that accepts the API request format used by this benchmark.

The official llm-d quickstart's optimized baseline is resource intensive: its documented default uses **4 NVIDIA GPUs total**, two model-server replicas with tensor parallelism of two, and requests **8 CPU cores and 96 GiB memory per replica**. This is a reference quickstart configuration, not a universal minimum for every llm-d setup. Smaller configurations may be possible by adjusting the deployment recipe, but must be validated against the selected model and hardware.

Useful official documentation:
- [llm-d Quickstart](https://llm-d.ai/docs/dev/getting-started/quickstart)
- [llm-d Infrastructure and Environments](https://llm-d.ai/docs/infrastructure)
- [llm-d Gateway Guides](https://llm-d.ai/docs/infrastructure/gateway)

### Connect a deployed llm-d endpoint to this benchmark

1. Deploy and validate llm-d independently, following the official guide for your Kubernetes and gateway environment.
2. Confirm the actual Gateway/Router inference URL and port. Do not use an EPP metrics or management port as the inference endpoint.
3. From the machine/container running this benchmark, verify that the endpoint is reachable and exposes the expected `/v1/models` and `/v1/chat/completions` APIs.
4. Set `llm-d.enabled: true` and update `base_url` and `model` in `config/platforms.yaml`.
5. Run a small test first, then compare using the same workload as the other runtimes.

If llm-d causes resource pressure on a development machine, leave it disabled and continue with the other inference runtimes. A laptop-based benchmark is not a substitute for a properly provisioned Kubernetes inference environment.

## Docker Compose

Create the local platform configuration:

```powershell
Copy-Item .\config\platforms.example.yaml .\config\platforms.yaml
```

Update endpoint addresses for the Docker network, then run:

```powershell
docker compose up --build
```

Open **http://localhost:8080**.

## Kubernetes

The `k8s/` directory contains a basic deployment for the benchmark dashboard only. It does **not** deploy Ollama, vLLM, SGLang, llm-d, model weights, GPU drivers, or GPU device plugins.

The Kubernetes dashboard pod must be able to reach each configured inference endpoint. llm-d evaluation requires a separately deployed and validated llm-d Gateway/Router path.

## API endpoints

- `GET /api/health` — health check
- `GET /api/platforms` — configured platforms
- `PATCH /api/platforms/{name}` — update platform settings at runtime
- `GET /api/host` — host telemetry
- `POST /api/run` — start a benchmark run
- `POST /api/stop` — request cancellation
- `WS /ws` — live run events and telemetry

## Development and tests

Install development dependencies and run the test suite:

```bash
pip install -e ".[dev]"
pytest -q
```

## Repository structure

```text
llm-inference-benchmark/
├── .github/                 # GitHub workflows
├── app/                     # FastAPI application, runner and metrics
├── config/                  # Example platform and workload configuration
├── docs/                    # Project documentation
├── k8s/                     # Dashboard Kubernetes manifests
├── scripts/                 # Helper scripts
├── static/                  # Dashboard frontend
├── tests/                   # Automated tests
├── benchmark.py             # Standalone benchmark
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Project

Built and maintained as part of **[Arikizui Lab](https://vk-ant.github.io/arikizui-lab/)**.

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE).
