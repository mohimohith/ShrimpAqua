# Model Optimization Guide

This guide explains how to use the ModelOptimizer class to optimize YOLOv8 shrimp detection models for faster inference in production environments.

## Overview

The `ModelOptimizer` class provides three main optimization techniques:

1. **FP16 Half Precision Inference** - Reduces model precision from FP32 to FP16 for faster inference
2. **ONNX Export** - Converts PyTorch models to ONNX format for cross-platform deployment
3. **TensorRT Engine Generation** - Creates optimized TensorRT engines for maximum performance on NVIDIA GPUs

## Quick Start

### Basic Usage

```python
from model.optimization import ModelOptimizer, OptimizationConfig

# Configure optimization settings
config = OptimizationConfig(
    opset_version=17,
    dynamic_axes=True,
    simplify=True,
    trt_precision="fp16",
    fp16_enabled=True,
    benchmark_iterations=100
)

# Initialize optimizer
optimizer = ModelOptimizer(config)

# Load your trained model
model_path = "models/yolov8n-shrimp.pt"
optimizer.load_model(model_path)

# Run complete optimization pipeline
output_path = "optimized_models/shrimp_detector"
results = optimizer.optimize_pipeline(
    model_path=model_path,
    output_base_path=output_path,
    enable_onnx=True,
    enable_tensorrt=True,
    enable_fp16=True
)

# Check results
if results.get("success", False):
    print("Optimization completed successfully!")
    print(f"Original: {results['steps']['original_benchmark']['mean_inference_time_ms']:.2f}ms")
    print(f"Optimized: {results['steps']['fp16_benchmark']['mean_inference_time_ms']:.2f}ms")
```

### Using the Convenience Function

```python
from model.optimization import optimize_shrimp_model

results = optimize_shrimp_model(
    model_path="models/yolov8n-shrimp.pt",
    output_path="optimized_models/shrimp_detector"
)
```

## Configuration Options

### OptimizationConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `opset_version` | int | 17 | ONNX opset version |
| `dynamic_axes` | bool | True | Enable dynamic input shapes |
| `simplify` | bool | True | Simplify ONNX model |
| `trt_precision` | str | "fp16" | TensorRT precision (fp16, fp32, int8) |
| `trt_workspace_size` | int | 1024 | TensorRT workspace size in MB |
| `trt_max_batch_size` | int | 32 | Maximum batch size for TensorRT |
| `fp16_enabled` | bool | True | Enable FP16 optimization |
| `benchmark_iterations` | int | 100 | Number of iterations for benchmarking |
| `benchmark_warmup_iterations` | int | 10 | Warmup iterations before benchmarking |
| `input_size` | tuple | (640, 640) | Input image size (height, width) |

## Optimization Techniques

### 1. FP16 Half Precision

FP16 optimization reduces model precision from 32-bit floating point to 16-bit, which can:

- **Reduce inference time by 30-50%** on compatible hardware
- **Halve memory usage** for model weights
- **Maintain accuracy** for most computer vision tasks

```python
# Enable FP16 optimization
optimizer.enable_fp16_inference(model_path)
```

**Requirements:**
- NVIDIA GPU with compute capability 7.0+
- PyTorch with CUDA support

### 2. ONNX Export

ONNX export converts PyTorch models to the Open Neural Network Exchange format:

- **Cross-platform compatibility** - Run on different frameworks
- **Model optimization** - ONNX provides built-in optimizations
- **Deployment flexibility** - Use with various inference engines

```python
# Export to ONNX
onnx_result = optimizer.export_to_onnx(
    model_path="models/yolov8n-shrimp.pt",
    output_path="optimized_models/shrimp_detector.onnx"
)
```

**Features:**
- Dynamic input shapes support
- Model simplification
- Multiple opset versions

### 3. TensorRT Conversion

TensorRT provides the highest performance optimization:

- **Maximum inference speed** - Up to 10x faster than PyTorch
- **INT8 quantization** - Further speed improvements with calibration
- **Hardware optimization** - NVIDIA GPU-specific optimizations

```python
# Convert ONNX to TensorRT
trt_result = optimizer.convert_to_tensorrt(
    onnx_path="optimized_models/shrimp_detector.onnx",
    engine_path="optimized_models/shrimp_detector.trt",
    precision="fp16"
)
```

**Requirements:**
- NVIDIA GPU with TensorRT support
- TensorRT installation
- CUDA toolkit

## Benchmarking

The ModelOptimizer includes comprehensive benchmarking capabilities:

```python
# Benchmark original model
original_benchmark = optimizer.benchmark_model(model_path)

# Benchmark optimized model
fp16_benchmark = optimizer.benchmark_model(model_path)

# Compare results
speedup = original_benchmark["mean_inference_time_ms"] / fp16_benchmark["mean_inference_time_ms"]
print(f"Speed improvement: {speedup:.2f}x")
```

**Benchmark Metrics:**
- Mean inference time
- Standard deviation
- Min/max inference times
- Frames per second (FPS)
- Total benchmark time

## Expected Performance Improvements

### Typical Results

| Optimization | Speed Improvement | Memory Reduction | Accuracy Impact |
|--------------|------------------|------------------|-----------------|
| FP16 | 30-50% | 50% | <1% |
| ONNX | 10-30% | 0% | 0% |
| TensorRT (FP16) | 2-5x | 50% | <1% |
| TensorRT (INT8) | 3-10x | 75% | 1-3% |

### Example Output

```json
{
  "original_inference_time_ms": 45.2,
  "optimized_inference_time_ms": 18.7,
  "speed_improvement": 2.4x,
  "fps_improvement": 47.6
}
```

## Production Deployment

### File Structure

```
optimized_models/
├── shrimp_detector/
│   ├── optimized_model.onnx          # ONNX export
│   ├── optimized_model.trt           # TensorRT engine
│   ├── optimization_results.json     # Benchmark results
│   └── benchmarks/
│       ├── original_benchmark.json
│       └── fp16_benchmark.json
```

### Integration with Existing Pipeline

```python
from model.optimization import ModelOptimizer

class OptimizedShrimpDetector:
    def __init__(self, model_path, optimization_type="fp16"):
        self.optimizer = ModelOptimizer()
        self.model_path = model_path
        self.optimization_type = optimization_type
        
        # Load optimized model
        if optimization_type == "fp16":
            self.optimizer.enable_fp16_inference(model_path)
            self.model = self.optimizer.original_model
        elif optimization_type == "onnx":
            # Load ONNX model with ONNX Runtime
            import onnxruntime
            self.session = onnxruntime.InferenceSession("optimized_model.onnx")
    
    def predict(self, image):
        if self.optimization_type == "fp16":
            return self.model.predict(image)
        elif self.optimization_type == "onnx":
            # ONNX inference logic
            pass
```

## Troubleshooting

### Common Issues

1. **TensorRT Not Available**
   ```
   Warning: TensorRT not available. Skipping TensorRT conversion.
   ```
   **Solution:** Install TensorRT from NVIDIA's official website.

2. **FP16 Not Supported**
   ```
   Warning: FP16 not supported on this platform, using FP32
   ```
   **Solution:** Use a newer NVIDIA GPU or stick with FP32.

3. **ONNX Export Failed**
   ```
   Error: Failed to export model to ONNX
   ```
   **Solution:** Check model compatibility and ONNX version.

### Performance Tips

1. **Warmup Models**: Always run warmup iterations before benchmarking
2. **Batch Processing**: Use batch processing for better throughput
3. **Memory Management**: Clean up models after use
4. **Hardware Selection**: Choose appropriate precision for your hardware

## Dependencies

### Required
- PyTorch >= 1.12
- Ultralytics YOLOv8
- NumPy
- OpenCV

### Optional (for full functionality)
- TensorRT (for TensorRT conversion)
- ONNX Runtime (for ONNX inference)
- CUDA Toolkit (for GPU acceleration)

## Example Results

### Before Optimization
```
Original inference time: 45.20ms
FPS: 22.1 fps
Memory usage: 1.2 GB
```

### After FP16 Optimization
```
FP16 inference time: 18.70ms
FPS: 53.5 fps
Memory usage: 0.6 GB
Speed improvement: 2.4x
```

### After TensorRT Optimization
```
TensorRT inference time: 9.80ms
FPS: 102.0 fps
Memory usage: 0.3 GB
Speed improvement: 4.6x
```

## Best Practices

1. **Test Accuracy**: Always verify that optimization doesn't significantly impact accuracy
2. **Benchmark Multiple Times**: Run multiple benchmarks for stable results
3. **Monitor Memory**: Keep track of memory usage during optimization
4. **Version Control**: Keep track of optimization configurations
5. **Documentation**: Document optimization results for future reference

## Support

For issues related to model optimization:

1. Check the logs for detailed error messages
2. Verify hardware compatibility
3. Ensure all dependencies are installed
4. Test with smaller models first
5. Consult NVIDIA documentation for TensorRT issues