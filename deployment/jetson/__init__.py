#!/usr/bin/env python3
"""
NVIDIA Jetson deployment module for shrimp counting system.

This module provides optimized deployment capabilities for running the shrimp counting
system on NVIDIA Jetson edge devices with TensorRT acceleration and minimal resource usage.
"""

from .jetson_optimizer import JetsonModelOptimizer, optimize_model_for_jetson
from .jetson_inference import JetsonInferenceEngine, run_edge_inference
from .jetson_deployer import JetsonDeployer, deploy_to_jetson

__all__ = [
    'JetsonModelOptimizer',
    'optimize_model_for_jetson',
    'JetsonInferenceEngine', 
    'run_edge_inference',
    'JetsonDeployer',
    'deploy_to_jetson'
]


def get_jetson_optimizer(model_path: str, precision: str = 'fp16') -> JetsonModelOptimizer:
    """Get a pre-configured Jetson model optimizer."""
    return JetsonModelOptimizer(model_path, precision=precision)


def get_jetson_inference_engine(model_path: str, device: str = 'jetson') -> JetsonInferenceEngine:
    """Get a pre-configured Jetson inference engine."""
    return JetsonInferenceEngine(model_path, device=device)


if __name__ == "__main__":
    print("NVIDIA Jetson Deployment Module for Shrimp Counting System")
    print("===========================================================")
    print("Available classes:")
    print("- JetsonModelOptimizer: TensorRT model optimization")
    print("- JetsonInferenceEngine: Optimized inference execution")
    print("- JetsonDeployer: Complete deployment pipeline")
    print("\nFeatures:")
    print("- TensorRT acceleration for real-time performance")
    print("- FP16/INT8 quantization for memory optimization")
    print("- Edge device deployment with minimal dependencies")
    print("- Real-time video processing capabilities")