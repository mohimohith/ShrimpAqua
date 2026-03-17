"""
Dataset module for shrimp counting system.

This module provides functionality for dataset loading, augmentation, and validation.
"""

from .dataset_loader import DatasetLoader
from .dataset_validator import DatasetValidator
from .augmentation import ShrimpAugmentationPipeline
from .shrimp_augmentation import (
    ShrimpAugmentationPipeline as ShrimpAugmentationPipelineNew,
    create_default_augmentation_pipeline,
    create_minimal_augmentation_pipeline,
    create_aggressive_augmentation_pipeline
)

__all__ = [
    'DatasetLoader',
    'DatasetValidator',
    'ShrimpAugmentationPipeline',
    'ShrimpAugmentationPipelineNew',
    'create_default_augmentation_pipeline',
    'create_minimal_augmentation_pipeline',
    'create_aggressive_augmentation_pipeline'
]