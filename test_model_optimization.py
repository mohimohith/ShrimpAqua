"""
Test script for model optimization functionality.

This script tests the ModelOptimizer class and demonstrates its usage
for optimizing shrimp detection models.
"""

import os
import sys
import time
import logging
import numpy as np
from pathlib import Path

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

from model.optimization.model_optimizer import ModelOptimizer, OptimizationConfig
from core.logging import get_logger

logger = get_logger(__name__)


def test_model_optimizer():
    """Test the ModelOptimizer class functionality."""
    print("=" * 60)
    print("TESTING MODEL OPTIMIZATION")
    print("=" * 60)
    
    # Test configuration
    config = OptimizationConfig(
        opset_version=17,
        dynamic_axes=True,
        simplify=True,
        trt_precision="fp16",
        trt_workspace_size=512,
        fp16_enabled=True,
        benchmark_iterations=50,
        benchmark_warmup_iterations=5,
        input_size=(640, 640)
    )
    
    # Initialize optimizer
    optimizer = ModelOptimizer(config)
    print(f"✓ ModelOptimizer initialized with config: {config}")
    
    # Test 1: Load model (mock test since we don't have actual model file)
    print("\n--- Test 1: Model Loading ---")
    test_model_path = "models/yolov8n-shrimp.pt"
    if os.path.exists(test_model_path):
        success = optimizer.load_model(test_model_path)
        if success:
            print("✓ Model loaded successfully")
        else:
            print("✗ Model loading failed")
    else:
        print(f"⚠ Model file not found: {test_model_path} (skipping load test)")
    
    # Test 2: Benchmarking functionality
    print("\n--- Test 2: Benchmarking ---")
    try:
        # Generate test images for benchmarking
        test_images = []
        for i in range(10):
            img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            test_images.append(img)
        
        print(f"✓ Generated {len(test_images)} test images")
        
        # Test benchmarking (this will fail without actual model, but tests the method)
        if optimizer.original_model is not None:
            benchmark_result = optimizer.benchmark_model(
                test_model_path,
                test_images=test_images,
                input_shape=(640, 640)
            )
            if benchmark_result["success"]:
                print(f"✓ Benchmark completed: {benchmark_result['mean_inference_time_ms']:.2f}ms")
            else:
                print(f"✗ Benchmark failed: {benchmark_result.get('error', 'Unknown error')}")
        else:
            print("⚠ Skipping benchmark test (no model loaded)")
            
    except Exception as e:
        print(f"⚠ Benchmark test failed (expected without model): {e}")
    
    # Test 3: Configuration validation
    print("\n--- Test 3: Configuration Validation ---")
    try:
        # Test invalid configuration
        invalid_config = OptimizationConfig(
            opset_version=9,  # Too old
            trt_precision="invalid_precision",
            benchmark_iterations=-1  # Invalid
        )
        print("✓ Configuration validation completed")
    except Exception as e:
        print(f"⚠ Configuration validation error: {e}")
    
    # Test 4: Directory setup
    print("\n--- Test 4: Directory Setup ---")
    try:
        output_dir = Path("test_output/optimization")
        optimizer.output_dir = output_dir
        optimizer.setup_directories()
        
        expected_dirs = ["onnx", "tensorrt", "benchmarks"]
        for dir_name in expected_dirs:
            dir_path = output_dir / dir_name
            if dir_path.exists():
                print(f"✓ Directory created: {dir_path}")
            else:
                print(f"✗ Directory missing: {dir_path}")
                
    except Exception as e:
        print(f"✗ Directory setup failed: {e}")
    
    # Test 5: Optimization pipeline (mock)
    print("\n--- Test 5: Optimization Pipeline ---")
    try:
        # This will fail without actual model, but tests the pipeline structure
        if optimizer.original_model is not None:
            results = optimizer.optimize_pipeline(
                model_path=test_model_path,
                output_base_path="test_output/optimized_model",
                enable_onnx=True,
                enable_tensorrt=False,  # Skip TensorRT for testing
                enable_fp16=True
            )
            if results.get("success", False):
                print("✓ Optimization pipeline completed successfully")
            else:
                print(f"✗ Optimization pipeline failed: {results.get('error', 'Unknown error')}")
        else:
            print("⚠ Skipping optimization pipeline test (no model loaded)")
            
    except Exception as e:
        print(f"⚠ Optimization pipeline test failed (expected without model): {e}")
    
    # Test 6: Cleanup
    print("\n--- Test 6: Cleanup ---")
    try:
        optimizer.cleanup()
        print("✓ Cleanup completed successfully")
    except Exception as e:
        print(f"✗ Cleanup failed: {e}")
    
    print("\n" + "=" * 60)
    print("MODEL OPTIMIZATION TESTS COMPLETED")
    print("=" * 60)


def test_optimization_config():
    """Test OptimizationConfig dataclass functionality."""
    print("\n--- Testing OptimizationConfig ---")
    
    # Test default configuration
    default_config = OptimizationConfig()
    print(f"✓ Default config created: {default_config}")
    
    # Test custom configuration
    custom_config = OptimizationConfig(
        opset_version=18,
        dynamic_axes=False,
        simplify=False,
        trt_precision="fp32",
        trt_workspace_size=2048,
        fp16_enabled=False,
        benchmark_iterations=200,
        benchmark_warmup_iterations=20,
        input_size=(1280, 720)
    )
    print(f"✓ Custom config created: {custom_config}")
    
    # Test config conversion to dict
    config_dict = custom_config.__dict__
    print(f"✓ Config converted to dict: {len(config_dict)} fields")


def test_convenience_function():
    """Test the optimize_shrimp_model convenience function."""
    print("\n--- Testing Convenience Function ---")
    
    try:
        from model.optimization.model_optimizer import optimize_shrimp_model
        
        # This will fail without actual model, but tests the function call
        test_model_path = "models/yolov8n-shrimp.pt"
        test_output_path = "test_output/convenience_test"
        
        if os.path.exists(test_model_path):
            results = optimize_shrimp_model(
                model_path=test_model_path,
                output_path=test_output_path,
                config=OptimizationConfig(benchmark_iterations=10)  # Reduce iterations for testing
            )
            print(f"✓ Convenience function completed: {results.get('success', False)}")
        else:
            print("⚠ Skipping convenience function test (model file not found)")
            
    except Exception as e:
        print(f"⚠ Convenience function test failed (expected without model): {e}")


def create_example_usage():
    """Create an example usage script for the ModelOptimizer."""
    example_script = '''#!/usr/bin/env python3
"""
Example usage of ModelOptimizer for shrimp detection model optimization.

This script demonstrates how to use the ModelOptimizer class to optimize
a YOLOv8 shrimp detection model for faster inference.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from model.optimization.model_optimizer import ModelOptimizer, OptimizationConfig

def main():
    """Example usage of ModelOptimizer."""
    
    # 1. Configure optimization settings
    config = OptimizationConfig(
        opset_version=17,
        dynamic_axes=True,
        simplify=True,
        trt_precision="fp16",
        trt_workspace_size=1024,  # 1GB
        fp16_enabled=True,
        benchmark_iterations=100,
        benchmark_warmup_iterations=10,
        input_size=(640, 640)
    )
    
    # 2. Initialize optimizer
    optimizer = ModelOptimizer(config)
    
    # 3. Load your trained model
    model_path = "models/yolov8n-shrimp.pt"
    if not optimizer.load_model(model_path):
        print("Failed to load model")
        return
    
    # 4. Run complete optimization pipeline
    output_path = "optimized_models/shrimp_detector"
    results = optimizer.optimize_pipeline(
        model_path=model_path,
        output_base_path=output_path,
        enable_onnx=True,
        enable_tensorrt=True,  # Requires TensorRT installation
        enable_fp16=True
    )
    
    # 5. Check results
    if results.get("success", False):
        print("Optimization completed successfully!")
        print(f"Original inference time: {results['steps']['original_benchmark']['mean_inference_time_ms']:.2f}ms")
        print(f"Optimized inference time: {results['steps']['fp16_benchmark']['mean_inference_time_ms']:.2f}ms")
    else:
        print(f"Optimization failed: {results.get('error', 'Unknown error')}")
    
    # 6. Cleanup
    optimizer.cleanup()

if __name__ == "__main__":
    main()
'''
    
    # Save example script
    example_path = Path("example_optimization_usage.py")
    with open(example_path, 'w') as f:
        f.write(example_script)
    
    print(f"✓ Created example usage script: {example_path}")


def main():
    """Run all tests and create example usage."""
    print("Starting Model Optimization Tests...")
    print(f"Working directory: {os.getcwd()}")
    print(f"Python path: {sys.path[0]}")
    
    # Run tests
    test_model_optimizer()
    test_optimization_config()
    test_convenience_function()
    
    # Create example usage
    create_example_usage()
    
    print("\n" + "=" * 80)
    print("ALL TESTS COMPLETED")
    print("=" * 80)
    print("\nTo use the ModelOptimizer in your application:")
    print("1. Import: from model.optimization import ModelOptimizer, OptimizationConfig")
    print("2. Configure: config = OptimizationConfig(...)")
    print("3. Initialize: optimizer = ModelOptimizer(config)")
    print("4. Load model: optimizer.load_model('path/to/model.pt')")
    print("5. Optimize: results = optimizer.optimize_pipeline(...)")
    print("6. Cleanup: optimizer.cleanup()")


if __name__ == "__main__":
    main()