#!/usr/bin/env python3
"""
Hybrid Shrimp Counting Engine.

This module provides a hybrid counting system that combines object detection (YOLOv8)
with density estimation for improved accuracy in high-density scenarios where shrimp overlap heavily.
"""

from .hybrid_engine import (
    HybridCountingEngine,
    HybridCountingResult,
    create_hybrid_engine
)

__all__ = [
    'HybridCountingEngine',
    'HybridCountingResult',
    'create_hybrid_engine'
]


def get_hybrid_engine(detection_model_path: str = "yolov8_shrimp.pt",
                     density_model_path: str = None,
                     device: str = 'auto',
                     density_threshold: float = 20.0,
                     overlap_threshold: float = 0.3) -> HybridCountingEngine:
    """Get a pre-configured hybrid counting engine."""
    return create_hybrid_engine(
        detection_model_path=detection_model_path,
        density_model_path=density_model_path,
        device=device,
        density_threshold=density_threshold,
        overlap_threshold=overlap_threshold
    )


if __name__ == "__main__":
    print("Hybrid Shrimp Counting Engine")
    print("=============================")
    print("Available classes:")
    print("- HybridCountingEngine: Main hybrid counting interface")
    print("- HybridCountingResult: Result data structure")
    print("- create_hybrid_engine(): Factory function for engine creation")
    print("\nFeatures:")
    print("- Automatic model selection based on scene density")
    print("- Confidence-based decision making")
    print("- Fallback mechanisms for robust counting")
    print("- Performance optimization for different scenarios")