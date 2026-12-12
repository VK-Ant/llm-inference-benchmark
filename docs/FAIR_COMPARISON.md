# Fair comparison checklist

Before comparing engines, record:

- Exact model repository and revision / Ollama tag
- Model quantization and precision
- Context length and max output tokens
- Prompt text and input token count
- GPU model, VRAM, driver, CUDA/runtime versions
- Engine version and launch arguments
- Warmup policy and number of runs
- Concurrency and request arrival pattern
- Whether prompt cache / prefix cache is enabled
- Whether usage counts are server-reported or estimated
- Whether metrics are host-level or server-level

Run each engine sequentially on a shared single GPU. Repeat each scenario at least three times and report median/percentiles rather than selecting the best run. Do not compare different model quantizations as if they were identical. For llm-d, report gateway/routing overhead separately from the model server's generation metrics.


## Precision and model files

Ollama usually runs 4-bit quantized GGUF models. vLLM and SGLang load 16-bit weights by default. The same model name is therefore not the same workload: 4-bit reads less memory per token and often decodes faster on a small GPU. For a strict comparison, run a quantized build in vLLM or SGLang, or report which precision each engine used next to the results.
