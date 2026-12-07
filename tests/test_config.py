"""Tests for ProviderConfig and provider list construction."""

from __future__ import annotations

from pathlib import Path

import pytest

from trt_onnx_runner.config import ProviderConfig, build_providers


def test_default_provider_order() -> None:
    providers = build_providers(ProviderConfig())
    assert providers[0][0] == "TensorrtExecutionProvider"
    assert providers[1][0] == "CUDAExecutionProvider"
    assert providers[2] == "CPUExecutionProvider"


def test_cpu_only_providers() -> None:
    providers = build_providers(ProviderConfig(use_tensorrt=False, use_cuda=False))
    assert providers == ["CPUExecutionProvider"]


def test_cache_dir_created(tmp_path: Path) -> None:
    cache_dir = tmp_path / "trt_cache"
    providers = build_providers(ProviderConfig(cache_dir=cache_dir, fp16=True))
    trt_opts = providers[0][1]
    assert cache_dir.is_dir()
    assert trt_opts["trt_fp16_enable"] is True
    assert trt_opts["trt_engine_cache_enable"] is True
    assert trt_opts["trt_engine_cache_path"] == str(cache_dir)


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="workspace_size_gb"):
        ProviderConfig(workspace_size_gb=0)
    with pytest.raises(ValueError, match="device_id"):
        ProviderConfig(device_id=-1)


def test_from_yaml() -> None:
    yaml_path = Path(__file__).resolve().parent.parent / "config" / "trt_config.yaml"
    cfg = ProviderConfig.from_yaml(yaml_path)
    assert cfg.fp16 is True
    assert cfg.int8 is False
    assert cfg.workspace_size_gb == pytest.approx(4.0)
    assert cfg.timing_cache_enable is True


def test_from_yaml_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        ProviderConfig.from_yaml("does_not_exist.yaml")
