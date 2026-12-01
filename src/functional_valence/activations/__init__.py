"""Residual-stream capture: read-only hooks and padding-aware token selection."""

from functional_valence.activations.hooks import (
    CaptureError,
    CaptureSession,
    NonFiniteActivationError,
    assert_no_hooks,
    capture_residual,
    count_hooks,
    get_decoder_layers,
    parameter_checksum,
)
from functional_valence.activations.tokens import select_positions

__all__ = [
    "CaptureError",
    "CaptureSession",
    "NonFiniteActivationError",
    "assert_no_hooks",
    "capture_residual",
    "count_hooks",
    "get_decoder_layers",
    "parameter_checksum",
    "select_positions",
]
