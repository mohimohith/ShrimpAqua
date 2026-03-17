"""
Inference module for shrimp detection models.

This module provides GPU-accelerated inference capabilities for shrimp detection
with automatic device detection, memory management, and batch processing optimization.
"""

from .gpu_inference_engine import (
    GPUInferenceEngine,
    InferenceConfig,
    GPUDeviceInfo,
    create_gpu_inference_engine,
    benchmark_gpu_inference
)

__all__ = [
    'GPUInferenceEngine',
    'InferenceConfig',
    'GPUDeviceInfo',
    'create_gpu_inference_engine',
    'benchmark_gpu_inference'
]