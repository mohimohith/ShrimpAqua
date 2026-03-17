"""
Model optimization package for shrimp detection models.

This package provides functionality to optimize YOLOv8 models for faster inference
through various techniques including FP16 precision, ONNX export, and TensorRT conversion.
"""

from .model_optimizer import ModelOptimizer, OptimizationConfig, optimize_shrimp_model

__all__ = [
    'ModelOptimizer',
    'OptimizationConfig', 
    'optimize_shrimp_model'
]