# trt-onnx-runner

Clean, lightweight wrapper and benchmark toolkit for running ONNX models with **ONNX Runtime + NVIDIA TensorRT** (with automatic fallback to CUDA and CPU).

## Project Structure

```text
trt-onnx-runner/
├── config/trt_config.yaml         # Sample TensorRT / CUDA YAML configuration
├── src/trt_onnx_runner/
│   ├── config.py                  # ProviderConfig dataclass, YAML loader, provider builder
│   ├── session.py                 # TRTSession wrapper (single-array / dict run, warmup, fallback)
│   ├── benchmark.py               # ModelBenchmark & CLI (`trt-onnx-bench`)
│   └── logger.py                  # Structured stdout logger
├── examples/                      # Reference pipelines (YOLOv10, SAM 2, LLM)
└── tests/                         # Unit + real ONNX inference tests
```

## Quick Start

```python
import numpy as np
from trt_onnx_runner import ProviderConfig, TRTSession

cfg = ProviderConfig(use_tensorrt=True, fp16=True, cache_dir="./trt_cache")
session = TRTSession("model.onnx", config=cfg)

output = session.run(np.random.randn(1, 3, 224, 224).astype(np.float32))
print("Active providers:", session.active_providers)
```

### Benchmark CLI

```bash
python -m trt_onnx_runner.benchmark --model model.onnx --backends cpu cuda tensorrt --runs 50
```

### Run Tests

```bash
pytest -q
```
