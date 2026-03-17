#!/usr/bin/env python3
"""
Model Versioning System for Shrimp Detection Models.

This module provides comprehensive model versioning capabilities including
model registry, metadata management, version tracking, and rollback functionality
for shrimp detection models.
"""

from core.config import config
from .model_registry import ModelRegistry, ModelMetadata, ModelVersion
from .model_loader import VersionedModelLoader
from .model_deployment import ModelDeploymentManager

__all__ = [
    'ModelRegistry',
    'ModelMetadata', 
    'ModelVersion',
    'VersionedModelLoader',
    'ModelDeploymentManager'
]


def get_model_registry() -> ModelRegistry:
    """Get a configured model registry instance."""
    return ModelRegistry(
        db_url=config.database.url,
        models_dir="models/"
    )


def get_versioned_model_loader() -> VersionedModelLoader:
    """Get a configured versioned model loader instance."""
    registry = get_model_registry()
    return VersionedModelLoader(registry)


if __name__ == "__main__":
    print("Shrimp Detection Model Versioning System")
    print("=========================================")
    print("Available classes:")
    print("- ModelRegistry: Model registration and management")
    print("- ModelMetadata: Model metadata structure")
    print("- ModelVersion: Version information and metrics")
    print("- VersionedModelLoader: Model loading with version control")
    print("- ModelDeploymentManager: Deployment and rollback management")
    print("\nFeatures:")
    print("- Model version tracking and metadata storage")
    print("- Database-backed model registry")
    print("- Automatic model loading and switching")
    print("- Rollback capabilities for failed deployments")
    print("- Comprehensive logging and audit trails")