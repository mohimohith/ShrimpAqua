#!/usr/bin/env python3
"""
Example script demonstrating the usage of the centralized configuration system.

This script shows how to:
1. Load configuration from YAML file
2. Use environment variable overrides
3. Access configuration values
4. Validate configuration
5. Save configuration changes
"""

import os
import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.config_loader import (
    get_config, get_config_loader, load_config, save_config,
    get_camera_config, get_model_config, get_system_config,
    get_storage_config, get_api_config
)


def demonstrate_basic_usage():
    """Demonstrate basic configuration usage."""
    print("=== Basic Configuration Usage ===")
    
    # Load configuration
    config = get_config()
    
    # Access configuration values
    print(f"Camera FPS: {config.camera.fps}")
    print(f"Camera Resolution: {config.camera.resolution_width}x{config.camera.resolution_height}")
    print(f"Model weights path: {config.model.weights_path}")
    print(f"Model input size: {config.model.input_image_size}")
    print(f"System device: {config.system.device}")
    print(f"API host: {config.api.host}:{config.api.port}")
    
    print()


def demonstrate_environment_overrides():
    """Demonstrate environment variable overrides."""
    print("=== Environment Variable Overrides ===")
    
    # Set some environment variables
    os.environ['SHRIMP_CAMERA__FPS'] = '60'
    os.environ['SHRIMP_MODEL__CONFIDENCE_THRESHOLD'] = '0.7'
    os.environ['SHRIMP_SYSTEM__DEVICE'] = 'cpu'
    os.environ['SHRIMP_API__PORT'] = '8080'
    os.environ['SHRIMP_STORAGE__VIDEO_STORAGE_PATH'] = '/tmp/shrimp_videos'
    
    print("Set environment variables:")
    print("  SHRIMP_CAMERA__FPS=60")
    print("  SHRIMP_MODEL__CONFIDENCE_THRESHOLD=0.7")
    print("  SHRIMP_SYSTEM__DEVICE=cpu")
    print("  SHRIMP_API__PORT=8080")
    print("  SHRIMP_STORAGE__VIDEO_STORAGE_PATH=/tmp/shrimp_videos")
    
    # Reload configuration to see overrides
    config_loader = get_config_loader()
    config = config_loader.reload_config()
    
    print(f"\nAfter reload - Camera FPS: {config.camera.fps}")
    print(f"After reload - Model confidence threshold: {config.model.confidence_threshold}")
    print(f"After reload - System device: {config.system.device}")
    print(f"After reload - API port: {config.api.port}")
    print(f"After reload - Video storage path: {config.storage.video_storage_path}")
    
    print()


def demonstrate_convenience_functions():
    """Demonstrate convenience functions for accessing configuration."""
    print("=== Convenience Functions ===")
    
    # Use convenience functions
    camera_config = get_camera_config()
    model_config = get_model_config()
    system_config = get_system_config()
    storage_config = get_storage_config()
    api_config = get_api_config()
    
    print(f"Camera FPS (via convenience function): {camera_config.fps}")
    print(f"Model weights path (via convenience function): {model_config.weights_path}")
    print(f"System batch size (via convenience function): {system_config.batch_size}")
    print(f"Storage video path (via convenience function): {storage_config.video_storage_path}")
    print(f"API host (via convenience function): {api_config.host}")
    
    print()


def demonstrate_validation():
    """Demonstrate configuration validation."""
    print("=== Configuration Validation ===")
    
    try:
        # Try to create invalid configuration
        from core.config_loader import CameraConfig, SystemConfig
        
        # This should work
        valid_camera = CameraConfig(fps=30, resolution_width=1920, resolution_height=1080)
        print("✓ Valid camera configuration created")
        
        # This should fail validation
        try:
            invalid_camera = CameraConfig(fps=-1, resolution_width=0, resolution_height=0)
            print("✗ Invalid camera configuration should have failed")
        except ValueError as e:
            print(f"✓ Invalid camera configuration correctly rejected: {e}")
        
        # Test system configuration validation
        try:
            invalid_system = SystemConfig(device="invalid", batch_size=0)
            print("✗ Invalid system configuration should have failed")
        except ValueError as e:
            print(f"✓ Invalid system configuration correctly rejected: {e}")
        
    except Exception as e:
        print(f"Validation test failed: {e}")
    
    print()


def demonstrate_config_modification():
    """Demonstrate configuration modification and saving."""
    print("=== Configuration Modification and Saving ===")
    
    # Load current configuration
    config = get_config()
    
    # Modify some values
    print("Modifying configuration:")
    print(f"  Original camera FPS: {config.camera.fps}")
    print(f"  Original model confidence: {config.model.confidence_threshold}")
    
    # Create a new configuration with modifications
    from dataclasses import replace
    from core.config_loader import CameraConfig, ModelConfig
    
    new_camera = replace(config.camera, fps=45)
    new_model = replace(config.model, confidence_threshold=0.6)
    
    # Create new config object
    from core.config_loader import ShrimpCountingConfig
    new_config = replace(config, camera=new_camera, model=new_model)
    
    print(f"  Modified camera FPS: {new_config.camera.fps}")
    print(f"  Modified model confidence: {new_config.model.confidence_threshold}")
    
    # Save the modified configuration
    save_config(new_config, "modified_config.yaml")
    print("✓ Configuration saved to modified_config.yaml")
    
    print()


def demonstrate_type_safety():
    """Demonstrate type safety and enum usage."""
    print("=== Type Safety and Enum Usage ===")
    
    config = get_config()
    
    # Show enum usage
    print(f"Current tracker type: {config.tracking.tracker_type}")
    print(f"Current device: {config.system.device}")
    print(f"Current frame sampling method: {config.video_processing.frame_sampling_method}")
    
    # Show that enums provide type safety
    from core.config_loader import TrackerType, DeviceType, FrameSamplingMethod
    
    print(f"\nAvailable tracker types: {[t.value for t in TrackerType]}")
    print(f"Available devices: {[d.value for d in DeviceType]}")
    print(f"Available frame sampling methods: {[f.value for f in FrameSamplingMethod]}")
    
    print()


def demonstrate_advanced_config():
    """Demonstrate advanced configuration access."""
    print("=== Advanced Configuration ===")
    
    config = get_config()
    
    # Access advanced configuration
    advanced = config.advanced
    
    print(f"Logging level: {advanced.logging.level}")
    print(f"Logging file path: {advanced.logging.file_path}")
    print(f"Performance caching enabled: {advanced.performance.enable_caching}")
    print(f"Security rate limiting enabled: {advanced.security.enable_rate_limiting}")
    print(f"Monitoring metrics enabled: {advanced.monitoring.enable_metrics}")
    
    print()


def demonstrate_error_handling():
    """Demonstrate error handling."""
    print("=== Error Handling ===")
    
    # Test loading non-existent config
    try:
        non_existent_config = load_config("non_existent_config.yaml")
        print("✓ Non-existent config handled gracefully")
    except Exception as e:
        print(f"✗ Error loading non-existent config: {e}")
    
    # Test invalid environment variable conversion
    os.environ['SHRIMP_CAMERA__FPS'] = 'invalid_number'
    
    try:
        config_loader = get_config_loader()
        config = config_loader.reload_config()
        print("✓ Invalid environment variable handled gracefully")
    except Exception as e:
        print(f"✗ Error with invalid environment variable: {e}")
    
    print()


def main():
    """Main demonstration function."""
    print("Shrimp Counting System - Configuration Usage Examples")
    print("=" * 60)
    print()
    
    # Run all demonstrations
    demonstrate_basic_usage()
    demonstrate_environment_overrides()
    demonstrate_convenience_functions()
    demonstrate_validation()
    demonstrate_config_modification()
    demonstrate_type_safety()
    demonstrate_advanced_config()
    demonstrate_error_handling()
    
    print("=== Summary ===")
    print("✓ Configuration loaded from YAML file")
    print("✓ Environment variable overrides working")
    print("✓ Type safety with enums and dataclasses")
    print("✓ Validation and error handling")
    print("✓ Global access patterns")
    print("✓ Configuration modification and saving")
    print()
    print("The centralized configuration system is ready for production use!")


if __name__ == "__main__":
    main()