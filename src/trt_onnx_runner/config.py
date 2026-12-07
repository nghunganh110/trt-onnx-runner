"""Execution provider configuration for ONNX Runtime + TensorRT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ProviderEntry = str | tuple[str, dict[str, Any]]


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for ONNX Runtime execution providers (TensorRT -> CUDA -> CPU)."""

    use_tensorrt: bool = True
    use_cuda: bool = True
    fp16: bool = False
    int8: bool = False
    workspace_size_gb: float = 4.0
    cache_dir: str | Path | None = None
    timing_cache_enable: bool = False
    device_id: int = 0
    max_partition_iterations: int | None = None
    min_subgraph_size: int | None = None

    def __post_init__(self) -> None:
        if self.workspace_size_gb <= 0:
            raise ValueError(f"workspace_size_gb must be positive, got {self.workspace_size_gb}")
        if self.device_id < 0:
            raise ValueError(f"device_id must be non-negative, got {self.device_id}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ProviderConfig:
        """Load provider settings from a YAML file (reads the `tensorrt` section)."""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        trt = data.get("tensorrt", {})
        workspace_bytes = trt.get("max_workspace_size", int(4 * 1024**3))
        cache_enabled = bool(trt.get("engine_cache_enable", False))

        return cls(
            use_tensorrt=True,
            use_cuda=True,
            fp16=bool(trt.get("fp16_enable", False)),
            int8=bool(trt.get("int8_enable", False)),
            workspace_size_gb=workspace_bytes / (1024**3),
            cache_dir=trt.get("engine_cache_path") if cache_enabled else None,
            timing_cache_enable=bool(trt.get("timing_cache_enable", False)),
            device_id=int(trt.get("device_id", 0)),
            max_partition_iterations=trt.get("max_partition_iterations"),
            min_subgraph_size=trt.get("min_subgraph_size"),
        )


def build_providers(config: ProviderConfig) -> list[ProviderEntry]:
    """Build the ordered ONNX Runtime provider list from a ProviderConfig."""
    providers: list[ProviderEntry] = []

    if config.use_tensorrt:
        trt_options: dict[str, Any] = {
            "device_id": config.device_id,
            "trt_max_workspace_size": int(config.workspace_size_gb * (1024**3)),
            "trt_fp16_enable": config.fp16,
            "trt_int8_enable": config.int8,
            "trt_engine_cache_enable": config.cache_dir is not None,
        }
        if config.cache_dir is not None:
            cache_path = Path(config.cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
            trt_options["trt_engine_cache_path"] = str(cache_path)
        if config.timing_cache_enable:
            trt_options["trt_timing_cache_enable"] = True
        if config.max_partition_iterations is not None:
            trt_options["trt_max_partition_iterations"] = config.max_partition_iterations
        if config.min_subgraph_size is not None:
            trt_options["trt_min_subgraph_size"] = config.min_subgraph_size

        providers.append(("TensorrtExecutionProvider", trt_options))

    if config.use_cuda:
        providers.append(("CUDAExecutionProvider", {"device_id": config.device_id}))

    providers.append("CPUExecutionProvider")
    return providers
