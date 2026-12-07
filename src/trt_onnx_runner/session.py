"""ONNX Runtime inference session wrapper with TensorRT and CUDA fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from trt_onnx_runner.config import ProviderConfig, build_providers


class TRTSession:
    """High-level wrapper around `onnxruntime.InferenceSession`.

    Automatically configures TensorRT -> CUDA -> CPU execution providers,
    validates input names, and provides convenient single-array or dict inference.
    """

    def __init__(
        self,
        model_path: str | Path,
        config: ProviderConfig | None = None,
        *,
        use_tensorrt: bool = True,
        use_cuda: bool = True,
        fp16: bool = False,
        int8: bool = False,
        workspace_size: float = 4.0,
        cache_dir: str | Path | None = None,
        device_id: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.config = config or ProviderConfig(
            use_tensorrt=use_tensorrt,
            use_cuda=use_cuda,
            fp16=fp16,
            int8=int8,
            workspace_size_gb=workspace_size,
            cache_dir=cache_dir,
            device_id=device_id,
        )

        providers = build_providers(self.config)
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)

        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self._output_names = [out.name for out in self.session.get_outputs()]
        self._input_shapes = [inp.shape for inp in self.session.get_inputs()]
        self._output_shapes = [out.shape for out in self.session.get_outputs()]

    def run(
        self,
        inputs: np.ndarray | dict[str, np.ndarray],
        output_names: list[str] | None = None,
    ) -> list[np.ndarray] | np.ndarray:
        """Run inference on a single numpy array or a `{name: array}` dictionary."""
        if isinstance(inputs, np.ndarray):
            if len(self._input_names) != 1:
                raise ValueError(
                    f"Model expects {len(self._input_names)} inputs, "
                    "but a single array was provided. Pass a dict instead."
                )
            input_dict = {self._input_names[0]: inputs}
        else:
            input_dict = inputs

        for name in input_dict:
            if name not in self._input_names:
                raise ValueError(f"Unknown input name: {name!r} (expected {self._input_names})")

        outputs = self.session.run(output_names, input_dict)
        return outputs[0] if len(outputs) == 1 else outputs

    def warmup(self, inputs: np.ndarray | dict[str, np.ndarray], runs: int = 5) -> None:
        """Execute several dry runs to trigger lazy initialization and engine caching."""
        for _ in range(runs):
            self.run(inputs)

    @property
    def active_providers(self) -> list[str]:
        """Execution providers actually active on the underlying ORT session."""
        return list(self.session.get_providers())

    @property
    def input_names(self) -> list[str]:
        return self._input_names

    @property
    def output_names(self) -> list[str]:
        return self._output_names

    @property
    def input_shapes(self) -> list[list[int | str]]:
        return self._input_shapes

    @property
    def output_shapes(self) -> list[list[int | str]]:
        return self._output_shapes

    def __repr__(self) -> str:
        return (
            f"TRTSession(model={self.model_path.name}, "
            f"providers={self.active_providers}, "
            f"inputs={len(self._input_names)}, "
            f"outputs={len(self._output_names)})"
        )


# Backward-compatible alias
TensorRTSession = TRTSession
