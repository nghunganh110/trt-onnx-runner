"""Tests for TRTSession inference and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from trt_onnx_runner import ProviderConfig, TRTSession, TensorRTSession


def test_missing_model_raises() -> None:
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        TRTSession("nonexistent_model.onnx")


def test_invalid_onnx_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.onnx"
    bad.write_bytes(b"not-a-valid-onnx-protobuf")
    with pytest.raises(Exception):
        TRTSession(bad, use_tensorrt=False, use_cuda=False)


def test_cpu_inference_array_and_dict(tiny_onnx_model: Path) -> None:
    session = TRTSession(tiny_onnx_model, use_tensorrt=False, use_cuda=False)
    assert session.input_names == ["input"]
    assert session.output_names == ["output"]
    assert "CPUExecutionProvider" in session.active_providers
    assert "TRTSession(" in repr(session)

    x = np.ones((2, 8), dtype=np.float32)
    y_arr = session.run(x)
    y_dict = session.run({"input": x})
    assert isinstance(y_arr, np.ndarray)
    assert y_arr.shape == (2, 4)
    np.testing.assert_allclose(y_arr, y_dict)


def test_unknown_input_name_raises(tiny_onnx_model: Path) -> None:
    session = TRTSession(tiny_onnx_model, use_tensorrt=False, use_cuda=False)
    with pytest.raises(ValueError, match="Unknown input name"):
        session.run({"wrong": np.ones((1, 8), dtype=np.float32)})


def test_warmup_and_alias(tiny_onnx_model: Path) -> None:
    assert TensorRTSession is TRTSession
    session = TensorRTSession(
        tiny_onnx_model, config=ProviderConfig(use_tensorrt=False, use_cuda=False)
    )
    session.warmup(np.zeros((1, 8), dtype=np.float32), runs=2)


@pytest.mark.skipif(
    "CUDAExecutionProvider" not in ort.get_available_providers(),
    reason="CUDAExecutionProvider not available",
)
def test_cuda_matches_cpu(tiny_onnx_model: Path) -> None:
    cpu = TRTSession(tiny_onnx_model, use_tensorrt=False, use_cuda=False)
    cuda = TRTSession(tiny_onnx_model, use_tensorrt=False, use_cuda=True)
    x = np.random.default_rng(1).standard_normal((3, 8), dtype=np.float32)
    np.testing.assert_allclose(cpu.run(x), cuda.run(x), atol=1e-5)
