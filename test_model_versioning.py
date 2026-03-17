#!/usr/bin/env python3
"""
Test script for the Model Versioning System.

This script tests all components of the model versioning system including
model registry, versioned model loader, and model deployment manager.
"""

import os
import sys
import tempfile
import shutil
import time
from pathlib import Path
from datetime import datetime, timezone

# Add the project root to the Python path
sys.path.insert(0, str(Path(__file__).parent))

from model.versioning import get_model_registry, get_versioned_model_loader
from model.versioning.model_registry import create_model_metadata, ModelRegistry
from model.versioning.model_deployment import ModelDeploymentManager


def create_test_model_file(model_path: str, model_version: str):
    """Create a dummy model file for testing."""
    import torch
    
    # Create a simple dummy model
    model = torch.nn.Sequential(
        torch.nn.Linear(10, 5),
        torch.nn.ReLU(),
        torch.nn.Linear(5, 1)
    )
    
    # Save the model
    torch.save(model, model_path)
    print(f"Created test model file: {model_path}")


def test_model_registry():
    """Test the model registry functionality."""
    print("\n=== Testing Model Registry ===")
    
    # Create a temporary directory for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        db_url = f"sqlite:///{temp_dir}/test_models.db"
        models_dir = f"{temp_dir}/models"
        
        # Initialize registry
        registry = ModelRegistry(db_url=db_url, models_dir=models_dir)
        
        # Test 1: Create and register a model
        print("Test 1: Creating and registering a model...")
        model_path = f"{models_dir}/shrimp_detector_v1.0.0.pt"
        create_test_model_file(model_path, "v1.0.0")
        
        metadata, version_info = create_model_metadata(
            model_version="v1.0.0",
            model_path=model_path,
            dataset_version="dataset_v1.2",
            accuracy_metrics={"mAP": 0.85, "precision": 0.92, "recall": 0.88},
            performance_metrics={"inference_time_ms": 25.5, "fps": 39.2, "memory_mb": 150.0}
        )
        
        success = registry.register_model(metadata, version_info)
        assert success, "Model registration should succeed"
        print("✓ Model registration successful")
        
        # Test 2: Set model as active first, then get latest model
        print("Test 2: Setting model as active and getting latest model...")
        success = registry.set_model_active("v1.0.0")
        assert success, "Setting model as active should succeed"
        
        latest = registry.get_latest_model()
        assert latest is not None, "Latest model should be found"
        assert latest['model_version'] == "v1.0.0", "Model version should match"
        print("✓ Latest model retrieval successful")
        
        # Test 3: Get model by version
        print("Test 3: Getting model by version...")
        model_info = registry.get_model_by_version("v1.0.0")
        assert model_info is not None, "Model should be found by version"
        assert model_info['model_version'] == "v1.0.0", "Model version should match"
        print("✓ Model by version retrieval successful")
        
        # Test 4: Get all models
        print("Test 4: Getting all models...")
        all_models = registry.get_all_models()
        assert len(all_models) == 1, "Should have exactly one model"
        print("✓ All models retrieval successful")
        
        # Test 5: Set model active
        print("Test 5: Setting model active...")
        success = registry.set_model_active("v1.0.0")
        assert success, "Setting model active should succeed"
        print("✓ Model activation successful")
        
        # Test 6: Validate model integrity
        print("Test 6: Validating model integrity...")
        integrity_valid = registry.validate_model_integrity("v1.0.0")
        assert integrity_valid, "Model integrity should be valid"
        print("✓ Model integrity validation successful")
        
        # Test 7: Update model metrics
        print("Test 7: Updating model metrics...")
        new_metrics = {"mAP": 0.87, "precision": 0.94, "recall": 0.90}
        success = registry.update_model_metrics("v1.0.0", new_metrics, {"inference_time_ms": 23.1, "fps": 42.5, "memory_mb": 145.0})
        assert success, "Updating model metrics should succeed"
        print("✓ Model metrics update successful")
        
        # Test 8: Rollback model
        print("Test 8: Testing model rollback...")
        # First register another model version
        model_path_v2 = f"{models_dir}/shrimp_detector_v2.0.0.pt"
        create_test_model_file(model_path_v2, "v2.0.0")
        
        metadata_v2, version_info_v2 = create_model_metadata(
            model_version="v2.0.0",
            model_path=model_path_v2,
            dataset_version="dataset_v1.3",
            accuracy_metrics={"mAP": 0.88, "precision": 0.95, "recall": 0.91},
            performance_metrics={"inference_time_ms": 22.0, "fps": 45.0, "memory_mb": 140.0}
        )
        
        success = registry.register_model(metadata_v2, version_info_v2)
        assert success, "Second model registration should succeed"
        
        success = registry.set_model_active("v2.0.0")
        assert success, "Setting v2.0.0 as active should succeed"
        
        # Now rollback to v1.0.0
        success = registry.rollback_model("v1.0.0", "Performance issues with v2.0.0")
        assert success, "Model rollback should succeed"
        print("✓ Model rollback successful")
        
        # Test 9: Delete model (soft delete)
        print("Test 9: Testing model deletion...")
        success = registry.delete_model("v2.0.0")
        assert success, "Model deletion should succeed"
        print("✓ Model deletion successful")
        
        # Test 10: Get active models
        print("Test 10: Getting active models...")
        active_models = registry.get_active_models()
        assert len(active_models) == 1, "Should have exactly one active model"
        assert active_models[0]['model_version'] == "v1.0.0", "Active model should be v1.0.0"
        print("✓ Active models retrieval successful")
        
        # Close registry
        registry.close()
        print("✓ All model registry tests passed!")


def test_versioned_model_loader():
    """Test the versioned model loader functionality."""
    print("\n=== Testing Versioned Model Loader ===")
    
    # Create a temporary directory for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        db_url = f"sqlite:///{temp_dir}/test_models.db"
        models_dir = f"{temp_dir}/models"
        
        # Initialize registry and loader
        registry = ModelRegistry(db_url=db_url, models_dir=models_dir)
        loader = get_versioned_model_loader()
        loader.registry = registry  # Override with test registry
        
        # Create test models
        model_path_v1 = f"{models_dir}/shrimp_detector_v1.0.0.pt"
        model_path_v2 = f"{models_dir}/shrimp_detector_v2.0.0.pt"
        create_test_model_file(model_path_v1, "v1.0.0")
        create_test_model_file(model_path_v2, "v2.0.0")
        
        # Register models
        metadata_v1, version_info_v1 = create_model_metadata(
            model_version="v1.0.0",
            model_path=model_path_v1,
            dataset_version="dataset_v1.2",
            accuracy_metrics={"mAP": 0.85, "precision": 0.92, "recall": 0.88},
            performance_metrics={"inference_time_ms": 25.5, "fps": 39.2, "memory_mb": 150.0}
        )
        metadata_v2, version_info_v2 = create_model_metadata(
            model_version="v2.0.0",
            model_path=model_path_v2,
            dataset_version="dataset_v1.3",
            accuracy_metrics={"mAP": 0.88, "precision": 0.95, "recall": 0.91},
            performance_metrics={"inference_time_ms": 22.0, "fps": 45.0, "memory_mb": 140.0}
        )
        
        registry.register_model(metadata_v1, version_info_v1)
        registry.register_model(metadata_v2, version_info_v2)
        registry.set_model_active("v2.0.0")
        
        # Test 1: Load latest model
        print("Test 1: Loading latest model...")
        model = loader.load_latest_model()
        assert model is not None, "Latest model should load successfully"
        print("✓ Latest model loading successful")
        
        # Test 2: Load specific version
        print("Test 2: Loading specific version...")
        model = loader.load_specific_version("v1.0.0")
        assert model is not None, "Specific version should load successfully"
        print("✓ Specific version loading successful")
        
        # Test 3: Get loaded model info
        print("Test 3: Getting loaded model info...")
        info = loader.get_loaded_model_info("v1.0.0")
        assert info is not None, "Model info should be retrieved"
        assert info['model_version'] == "v1.0.0", "Model version should match"
        print("✓ Loaded model info retrieval successful")
        
        # Test 4: Get model versions
        print("Test 4: Getting model versions...")
        versions = loader.get_model_versions()
        assert len(versions) == 2, "Should have two model versions"
        print("✓ Model versions retrieval successful")
        
        # Test 5: Get active model version
        print("Test 5: Getting active model version...")
        active_version = loader.get_active_model_version()
        assert active_version == "v2.0.0", "Active version should be v2.0.0"
        print("✓ Active model version retrieval successful")
        
        # Test 6: Switch model
        print("Test 6: Switching model...")
        success = loader.switch_model("v1.0.0")
        assert success, "Model switch should succeed"
        print("✓ Model switch successful")
        
        # Test 7: Rollback model
        print("Test 7: Rolling back model...")
        success = loader.rollback_model(reason="Testing rollback")
        assert success, "Model rollback should succeed"
        print("✓ Model rollback successful")
        
        # Test 8: Validate model
        print("Test 8: Validating model...")
        validation_result = loader.validate_model("v2.0.0")
        assert validation_result['registry_entry'], "Model should have registry entry"
        assert validation_result['file_exists'], "Model file should exist"
        assert validation_result['file_integrity'], "Model integrity should be valid"
        print("✓ Model validation successful")
        
        # Test 9: Get load history
        print("Test 9: Getting load history...")
        history = loader.get_load_history()
        assert len(history) > 0, "Load history should not be empty"
        print("✓ Load history retrieval successful")
        
        # Test 10: Clear cache
        print("Test 10: Clearing cache...")
        loader.clear_cache()
        cache_info = loader.get_cache_info()
        assert cache_info['cache_size'] == 0, "Cache should be cleared"
        print("✓ Cache clearing successful")
        
        # Close registry
        registry.close()
        print("✓ All versioned model loader tests passed!")


def test_model_deployment_manager():
    """Test the model deployment manager functionality."""
    print("\n=== Testing Model Deployment Manager ===")
    
    # Create a temporary directory for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        db_url = f"sqlite:///{temp_dir}/test_models.db"
        models_dir = f"{temp_dir}/models"
        deployment_dir = f"{temp_dir}/deployments"
        
        # Initialize registry and deployment manager
        registry = ModelRegistry(db_url=db_url, models_dir=models_dir)
        deployment_manager = ModelDeploymentManager(registry, deployment_dir)
        
        # Create test model
        model_path = f"{models_dir}/shrimp_detector_v1.0.0.pt"
        create_test_model_file(model_path, "v1.0.0")
        
        # Register model
        metadata, version_info = create_model_metadata(
            model_version="v1.0.0",
            model_path=model_path,
            dataset_version="dataset_v1.2",
            accuracy_metrics={"mAP": 0.85, "precision": 0.92, "recall": 0.88},
            performance_metrics={"inference_time_ms": 25.5, "fps": 39.2, "memory_mb": 150.0}
        )
        registry.register_model(metadata, version_info)
        registry.set_model_active("v1.0.0")
        
        # Test 1: Deploy model
        print("Test 1: Deploying model...")
        success = deployment_manager.deploy_model("v1.0.0")
        assert success, "Model deployment should succeed"
        print("✓ Model deployment successful")
        
        # Test 2: Get deployment status
        print("Test 2: Getting deployment status...")
        status = deployment_manager.get_deployment_status()
        assert status is not None, "Deployment status should be retrieved"
        assert status['model_version'] == "v1.0.0", "Model version should match"
        assert status['deployment_status'] == "active", "Deployment status should be active"
        print("✓ Deployment status retrieval successful")
        
        # Test 3: Get deployment history
        print("Test 3: Getting deployment history...")
        history = deployment_manager.get_deployment_history()
        assert len(history) > 0, "Deployment history should not be empty"
        print("✓ Deployment history retrieval successful")
        
        # Test 4: Set validation config
        print("Test 4: Setting validation configuration...")
        config = {
            'min_accuracy_threshold': 0.80,
            'max_inference_time_ms': 100.0,
            'min_fps': 10.0,
            'auto_rollback_enabled': True
        }
        deployment_manager.set_validation_config(config)
        retrieved_config = deployment_manager.get_validation_config()
        assert retrieved_config['min_accuracy_threshold'] == 0.80, "Validation config should be updated"
        print("✓ Validation configuration update successful")
        
        # Test 5: Monitor deployment (short duration for testing)
        print("Test 5: Monitoring deployment...")
        monitoring_results = deployment_manager.monitor_deployment(duration_minutes=1)
        assert monitoring_results['success'], "Deployment monitoring should succeed"
        assert len(monitoring_results['metrics']) > 0, "Should have collected metrics"
        print("✓ Deployment monitoring successful")
        
        # Test 6: Rollback deployment (only if there are multiple versions)
        print("Test 6: Rolling back deployment...")
        # First register another model version for rollback testing
        model_path_v2 = f"{models_dir}/shrimp_detector_v2.0.0.pt"
        create_test_model_file(model_path_v2, "v2.0.0")
        
        metadata_v2, version_info_v2 = create_model_metadata(
            model_version="v2.0.0",
            model_path=model_path_v2,
            dataset_version="dataset_v1.3",
            accuracy_metrics={"mAP": 0.88, "precision": 0.95, "recall": 0.91},
            performance_metrics={"inference_time_ms": 22.0, "fps": 45.0, "memory_mb": 140.0}
        )
        registry.register_model(metadata_v2, version_info_v2)
        registry.set_model_active("v2.0.0")
        
        # Deploy the second version
        success = deployment_manager.deploy_model("v2.0.0")
        assert success, "Second model deployment should succeed"
        
        # Now rollback to v1.0.0
        success = deployment_manager.rollback_deployment(reason="Testing rollback")
        assert success, "Deployment rollback should succeed"
        print("✓ Deployment rollback successful")
        
        # Close registry
        registry.close()
        print("✓ All model deployment manager tests passed!")


def test_integration():
    """Test integration between all components."""
    print("\n=== Testing Integration ===")
    
    # Create a temporary directory for testing
    with tempfile.TemporaryDirectory() as temp_dir:
        db_url = f"sqlite:///{temp_dir}/test_models.db"
        models_dir = f"{temp_dir}/models"
        deployment_dir = f"{temp_dir}/deployments"
        
        # Initialize all components
        registry = ModelRegistry(db_url=db_url, models_dir=models_dir)
        loader = get_versioned_model_loader()
        loader.registry = registry  # Override with test registry
        deployment_manager = ModelDeploymentManager(registry, deployment_dir)
        
        # Create and register multiple model versions
        versions = ["v1.0.0", "v1.1.0", "v2.0.0"]
        for version in versions:
            model_path = f"{models_dir}/shrimp_detector_{version}.pt"
            create_test_model_file(model_path, version)
            
            metadata, version_info = create_model_metadata(
                model_version=version,
                model_path=model_path,
                dataset_version=f"dataset_v{version}",
                accuracy_metrics={"mAP": 0.8 + (int(version.split('.')[1]) * 0.05), "precision": 0.9, "recall": 0.85},
                performance_metrics={"inference_time_ms": 30 - (int(version.split('.')[1]) * 2), "fps": 35 + (int(version.split('.')[1]) * 2), "memory_mb": 150.0}
            )
            registry.register_model(metadata, version_info)
        
        # Set latest version as active
        registry.set_model_active("v2.0.0")
        
        # Test complete workflow: load -> deploy -> monitor -> rollback
        print("Test 1: Complete workflow test...")
        
        # Load latest model
        model = loader.load_latest_model()
        assert model is not None, "Should load latest model"
        
        # Deploy model
        success = deployment_manager.deploy_model("v2.0.0")
        assert success, "Should deploy model successfully"
        
        # Get deployment status
        status = deployment_manager.get_deployment_status()
        assert status['model_version'] == "v2.0.0", "Deployed model should be v2.0.0"
        
        # Monitor deployment briefly
        monitoring_results = deployment_manager.monitor_deployment(duration_minutes=1)
        assert monitoring_results['success'], "Should monitor deployment successfully"
        
        # Rollback to previous version
        success = deployment_manager.rollback_deployment(reason="Integration test rollback")
        assert success, "Should rollback deployment successfully"
        
        # Verify rollback
        status = deployment_manager.get_deployment_status()
        assert status['model_version'] != "v2.0.0", "Should have rolled back from v2.0.0"
        
        print("✓ Complete workflow test successful")
        
        # Test model validation across components
        print("Test 2: Cross-component validation...")
        validation_result = loader.validate_model("v1.1.0")
        assert validation_result['registry_entry'], "Model should be valid across components"
        assert validation_result['file_exists'], "Model file should exist"
        print("✓ Cross-component validation successful")
        
        # Close registry
        registry.close()
        print("✓ All integration tests passed!")


def main():
    """Run all tests."""
    print("Starting Model Versioning System Tests")
    print("=" * 50)
    
    try:
        # Run all test suites
        test_model_registry()
        test_versioned_model_loader()
        test_model_deployment_manager()
        test_integration()
        
        print("\n" + "=" * 50)
        print("🎉 ALL TESTS PASSED! 🎉")
        print("Model Versioning System is working correctly!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()