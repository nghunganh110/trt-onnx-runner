"""Shared fixtures for trt-onnx-runner tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest


@pytest.fixture
def tiny_onnx_model(tmp_path: Path) -> Path:
    """Create a real valid ONNX linear model y = x @ W + b on disk."""
    rng = np.random.default_rng(0)
    w = rng.standard_normal((8, 4), dtype=np.float32)
    b = rng.standard_normal((4,), dtype=np.float32)

    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 8])
    y_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 4])
    w_init = numpy_helper.from_array(w, name="W")
    b_init = numpy_helper.from_array(b, name="b")

    matmul = helper.make_node("MatMul", inputs=["input", "W"], outputs=["xw"])
    add = helper.make_node("Add", inputs=["xw", "b"], outputs=["output"])
    graph = helper.make_graph([matmul, add], "tiny_linear", [x_info], [y_info], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9

    path = tmp_path / "tiny_linear.onnx"
    onnx.save(model, path)
    return path


@pytest.fixture
def tiny_conv_onnx_model(tmp_path: Path) -> Path:
    """Create a tiny valid ONNX 2D Conv model for image-shape benchmark tests."""
    w = np.ones((4, 3, 3, 3), dtype=np.float32) * 0.05
    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, 16, 16])
    y_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 4, 16, 16])
    w_init = numpy_helper.from_array(w, name="W")

    conv = helper.make_node("Conv", inputs=["input", "W"], outputs=["output"], pads=[1, 1, 1, 1])
    graph = helper.make_graph([conv], "tiny_conv", [x_info], [y_info], [w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9

    path = tmp_path / "tiny_conv.onnx"
    onnx.save(model, path)
    return path
