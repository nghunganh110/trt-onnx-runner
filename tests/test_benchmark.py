"""Tests for ModelBenchmark and logger utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from trt_onnx_runner import ModelBenchmark, __version__, setup_logger


def test_version_format() -> None:
    parts = __version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)


def test_setup_logger() -> None:
    logger = setup_logger("trt_test_logger", level=logging.DEBUG, format_string="%(message)s")
    assert logger.name == "trt_test_logger"
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 1
    setup_logger("trt_test_logger")
    assert len(logger.handlers) == 1


def test_model_benchmark_cpu_sweep_and_json(tiny_conv_onnx_model: Path, tmp_path: Path) -> None:
    bench = ModelBenchmark(tiny_conv_onnx_model, warmup_runs=2, test_runs=5, cache_dir=None)
    results = bench.run_sweep(
        backends=["cpu"],
        batch_sizes=[1],
        image_shapes=[(16, 16)],
        channels=3,
    )
    assert len(results) == 1
    assert results[0].avg_latency_ms > 0
    assert results[0].throughput_fps > 0
    assert "cpu" in bench.format_table()

    out_json = tmp_path / "report.json"
    bench.save_json(out_json)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload) == 1
    assert payload[0]["backend"] == "cpu"
