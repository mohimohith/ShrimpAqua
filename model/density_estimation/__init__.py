#!/usr/bin/env python3
"""
Density estimation models for shrimp counting in high-density scenarios.

This module provides density estimation capabilities as an alternative to
object detection when shrimp overlap heavily in the frame.
"""

from .density_model import (
    CSRNet,
    DensityCountingModel,
    create_density_model
)

__all__ = [
    'CSRNet',
    'DensityCountingModel',
    'create_density_model'
]


def get_density_model(model_path: str = None, device: str = 'auto') -> DensityCountingModel:
    """Get a pre-configured density counting model."""
    return create_density_model(model_path, device)


if __name__ == "__main__":
    print("Density Estimation Models for Shrimp Counting")
    print("============================================")
    print("Available classes:")
    print("- CSRNet: CSRNet architecture for density estimation")
    print("- DensityCountingModel: Main density counting interface")
    print("- create_density_model(): Factory function for model creation")