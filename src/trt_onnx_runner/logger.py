"""Logging utilities for trt-onnx-runner."""

from __future__ import annotations

import logging
import sys


def setup_logger(
    name: str = "trt_onnx_runner",
    level: int = logging.INFO,
    format_string: str | None = None,
) -> logging.Logger:
    """Create or reconfigure a stdout logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    fmt = format_string or "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)
    return logger
