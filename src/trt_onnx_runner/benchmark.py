"""Benchmark suite and CLI for comparing CPU, CUDA, and TensorRT backends."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np

from trt_onnx_runner.config import ProviderConfig
from trt_onnx_runner.session import TRTSession


@dataclass(frozen=True)
class BenchmarkResult:
    """Latency and throughput metrics for one backend/precision/shape point."""

    backend: str
    precision: str
    active_providers: list[str]
    batch_size: int
    input_shape: tuple[int, ...]
    avg_latency_ms: float
    std_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    throughput_fps: float


def _config_for(backend: str, precision: str, cache_dir: Path | None) -> ProviderConfig:
    backend = backend.lower()
    precision = precision.upper()
    if backend == "tensorrt":
        return ProviderConfig(
            use_tensorrt=True,
            use_cuda=True,
            fp16=(precision == "FP16"),
            int8=(precision == "INT8"),
            cache_dir=cache_dir,
        )
    if backend == "cuda":
        return ProviderConfig(use_tensorrt=False, use_cuda=True)
    if backend == "cpu":
        return ProviderConfig(use_tensorrt=False, use_cuda=False)
    raise ValueError(f"Unknown backend: {backend!r} (choose cpu, cuda, or tensorrt)")


class ModelBenchmark:
    """Benchmark an ONNX model across backends, precisions, and input shapes."""

    def __init__(
        self,
        model_path: str | Path,
        warmup_runs: int = 10,
        test_runs: int = 50,
        cache_dir: str | Path | None = "./trt_benchmark_cache",
    ) -> None:
        self.model_path = Path(model_path)
        self.warmup_runs = warmup_runs
        self.test_runs = test_runs
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.results: list[BenchmarkResult] = []

    def benchmark_one(
        self,
        backend: str,
        precision: str,
        input_data: np.ndarray | dict[str, np.ndarray],
        batch_size: int,
        input_shape: tuple[int, ...],
    ) -> BenchmarkResult:
        cfg = _config_for(backend, precision, self.cache_dir)
        session = TRTSession(self.model_path, config=cfg)
        session.warmup(input_data, runs=self.warmup_runs)

        latencies_ms: list[float] = []
        for _ in range(self.test_runs):
            t0 = time.perf_counter()
            session.run(input_data)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        avg = float(arr.mean())
        result = BenchmarkResult(
            backend=backend,
            precision=precision,
            active_providers=session.active_providers,
            batch_size=batch_size,
            input_shape=input_shape,
            avg_latency_ms=avg,
            std_latency_ms=float(arr.std()),
            p50_latency_ms=float(np.percentile(arr, 50)),
            p95_latency_ms=float(np.percentile(arr, 95)),
            min_latency_ms=float(arr.min()),
            max_latency_ms=float(arr.max()),
            throughput_fps=float((1000.0 / avg) * batch_size) if avg > 0 else 0.0,
        )
        self.results.append(result)
        return result

    def run_sweep(
        self,
        *,
        backends: list[str] | None = None,
        precisions: dict[str, list[str]] | None = None,
        batch_sizes: list[int] | None = None,
        image_shapes: list[tuple[int, int]] | None = None,
        channels: int = 3,
    ) -> list[BenchmarkResult]:
        backends = backends or ["cpu", "cuda", "tensorrt"]
        precisions = precisions or {
            "cpu": ["FP32"],
            "cuda": ["FP32"],
            "tensorrt": ["FP32", "FP16"],
        }
        batch_sizes = batch_sizes or [1]
        image_shapes = image_shapes or [(224, 224)]

        rng = np.random.default_rng(42)
        for backend in backends:
            for precision in precisions.get(backend, ["FP32"]):
                for batch in batch_sizes:
                    for h, w in image_shapes:
                        shape = (batch, channels, h, w)
                        sample = rng.standard_normal(shape, dtype=np.float32)
                        self.benchmark_one(backend, precision, sample, batch, shape)
        return self.results

    def format_table(self) -> str:
        header = (
            f"{'Backend':<12} {'Prec':<6} {'Batch':<6} {'Shape':<18} "
            f"{'Avg (ms)':>10} {'P50 (ms)':>10} {'FPS':>10}"
        )
        lines = ["=" * len(header), header, "-" * len(header)]
        for r in sorted(self.results, key=lambda x: x.avg_latency_ms):
            shape_str = "x".join(str(d) for d in r.input_shape)
            lines.append(
                f"{r.backend:<12} {r.precision:<6} {r.batch_size:<6} {shape_str:<18} "
                f"{r.avg_latency_ms:>10.2f} {r.p50_latency_ms:>10.2f} {r.throughput_fps:>10.1f}"
            )
        lines.append("=" * len(header))
        return "\n".join(lines)

    def save_json(self, output_path: str | Path) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([asdict(r) for r in self.results], indent=2) + "\n",
            encoding="utf-8",
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark an ONNX model across ORT backends.")
    parser.add_argument("--model", required=True, help="Path to ONNX model")
    parser.add_argument("--backends", nargs="+", default=["cpu", "cuda", "tensorrt"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1])
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    bench = ModelBenchmark(args.model, warmup_runs=args.warmup, test_runs=args.runs)
    bench.run_sweep(
        backends=args.backends,
        batch_sizes=args.batch_sizes,
        image_shapes=[(args.height, args.width)],
        channels=args.channels,
    )
    print(bench.format_table())
    if args.output:
        bench.save_json(args.output)
        print(f"Saved JSON report to {args.output}")


if __name__ == "__main__":
    main()
