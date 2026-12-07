"""trt-onnx-runner: Clean ONNX Runtime + TensorRT inference and benchmarking toolkit."""

from __future__ import annotations

__version__ = "1.0.0"

from trt_onnx_runner.benchmark import BenchmarkResult, ModelBenchmark
from trt_onnx_runner.config import ProviderConfig, build_providers
from trt_onnx_runner.logger import setup_logger
from trt_onnx_runner.session import TensorRTSession, TRTSession

__all__ = [
    "BenchmarkResult",
    "ModelBenchmark",
    "ProviderConfig",
    "TRTSession",
    "TensorRTSession",
    "__version__",
    "build_providers",
    "setup_logger",
]
