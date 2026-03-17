#!/usr/bin/env python3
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
