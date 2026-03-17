# GPU Inference Guide

This guide explains how to use the GPUInferenceEngine for GPU-accelerated shrimp detection inference with automatic device detection, memory management, and batch processing optimization.

## Overview

The `GPUInferenceEngine` provides automatic GPU acceleration for shrimp detection models with the following features:

- **Automatic Device Detection** - Detects available GPU devices and capabilities
- **Smart Fallback** - Automatically falls back to CPU if GPU unavailable
- **Memory Management** - Optimizes GPU memory usage and cleanup
- **Batch Processing** - Efficient batch inference for multiple images
- **FP16 Support** - Half-precision inference when GPU supports it
- **Performance Monitoring** - Comprehensive performance metrics and logging

## Quick Start

### Basic Usage

```python
from model.inference import GPUInferenceEngine, InferenceConfig

# Configure inference settings
config = InferenceConfig(
    batch_size=4,
    enable_fp16=True,
    enable_cudnn_benchmark=True
)

# Initialize engine
engine = GPUInferenceEngine(config)

# Load and optimize your model
model = load_your_shrimp_detection_model()
model = engine.optimize_for_inference(model)

# Run inference on images
images = load_test_images()  # List of numpy arrays
results = engine.run_inference(model, images)

# Check device information
device_info = engine.detect_device()
print(f"Using device: {device_info['device_name']}")
print(f"GPU available: {device_info['is_available']}")
print(f"FP16 support: {device_info['supports_fp16']}")

# Cleanup
engine.cleanup()
```

### Device Detection

```python
# Get comprehensive device information
device_status = engine.get_device_status()
print(f"Device used: {device_status['inference_device']}")
print(f"Memory usage: {device_status['memory_usage_mb']:.1f} MB")
print(f"GPU available: {device_status['gpu_available']}")
print(f"FP16 support: {device_status['supports_fp16']}")

# Get detailed GPU information
if device_status['device_info']['is_available']:
    gpu_info = device_status['device_info']
    print(f"GPU: {gpu_info['device_name']}")
    print(f"Memory: {gpu_info['total_memory_gb']:.1f} GB total")
    print(f"Compute capability: {gpu_info['compute_capability']}")
```

## Configuration Options

### InferenceConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `preferred_device` | str | "auto" | Preferred device (auto, cuda, cpu) |
| `device_index` | int | 0 | GPU device index to use |
| `allow_cpu_fallback` | bool | True | Allow fallback to CPU if GPU unavailable |
| `enable_fp16` | bool | True | Enable FP16 inference when supported |
| `batch_size` | int | 4 | Batch size for inference |
| `num_workers` | int | 4 | Number of data loading workers |
| `enable_cudnn_benchmark` | bool | True | Enable CUDNN benchmark mode |
| `enable_cudnn_deterministic` | bool | False | Enable deterministic CUDNN mode |
| `pin_memory` | bool | True | Pin memory for faster GPU transfers |
| `max_memory_usage_gb` | float | None | Maximum GPU memory to use |
| `memory_fraction` | float | 0.8 | Fraction of GPU memory to use |

### Device Selection

```python
# Auto-detect best device (default)
config = InferenceConfig(preferred_device="auto")

# Force GPU usage
config = InferenceConfig(preferred_device="cuda")

# Force CPU usage
config = InferenceConfig(preferred_device="cpu")

# Use specific GPU device
config = InferenceConfig(device_index=1)  # Use GPU 1
```

### Memory Management

```python
# Limit GPU memory usage
config = InferenceConfig(
    max_memory_usage_gb=4.0,  # Use max 4GB
    memory_fraction=0.5       # Use 50% of available memory
)

# Monitor memory usage
engine = GPUInferenceEngine(config)
initial_memory = engine._get_memory_usage()
# ... run inference ...
final_memory = engine._get_memory_usage()
print(f"Memory used: {final_memory - initial_memory:.1f} MB")
```

## Performance Optimization

### FP16 Inference

FP16 (half-precision) inference can provide significant speed improvements:

```python
# Check if FP16 is supported
engine = GPUInferenceEngine()
if engine.supports_fp16:
    print("FP16 inference available")
    config = InferenceConfig(enable_fp16=True)
    engine = GPUInferenceEngine(config)
else:
    print("FP16 not supported on this GPU")

# Expected performance improvements:
# - 30-50% faster inference
# - 50% reduction in memory usage
# - <1% accuracy loss for most models
```

### Batch Processing

Batch processing improves throughput significantly:

```python
# Process images in batches
images = load_large_image_dataset()
batch_size = 8

for i in range(0, len(images), batch_size):
    batch = images[i:i+batch_size]
    results = engine.run_inference(model, batch)
    process_results(results)

# Performance benefits:
# - Better GPU utilization
# - Reduced overhead per image
# - Higher throughput (FPS)
```

### CUDNN Optimization

Enable CUDNN optimizations for maximum performance:

```python
config = InferenceConfig(
    enable_cudnn_benchmark=True,      # Optimize kernel selection
    enable_cudnn_deterministic=False  # Allow non-deterministic optimizations
)
engine = GPUInferenceEngine(config)
```

## Device Information

### GPU Device Detection

The engine automatically detects and reports GPU capabilities:

```python
device_info = engine.detect_device()

# Key information provided:
print(f"Device name: {device_info['device_name']}")
print(f"Device index: {device_info['device_index']}")
print(f"CUDA capability: {device_info['cuda_capability']}")
print(f"Total memory: {device_info['total_memory_gb']:.1f} GB")
print(f"Available memory: {device_info['available_memory_gb']:.1f} GB")
print(f"Driver version: {device_info['driver_version']}")
print(f"Is available: {device_info['is_available']}")
print(f"FP16 support: {device_info['supports_fp16']}")
print(f"Compute capability: {device_info['compute_capability']}")
```

### Common GPU Capabilities

| GPU Model | Compute Capability | FP16 Support | Recommended Settings |
|-----------|-------------------|--------------|---------------------|
| GTX 1080 Ti | 6.1 | No | FP32 only |
| RTX 2080 Ti | 7.5 | Yes | FP16 enabled |
| RTX 3080 | 8.6 | Yes | FP16 enabled |
| RTX 4090 | 8.9 | Yes | FP16 enabled |
| Tesla V100 | 7.0 | Yes | FP16 enabled |
| Tesla A100 | 8.0 | Yes | FP16 enabled |

## Error Handling and Fallback

### Automatic CPU Fallback

The engine automatically falls back to CPU if GPU fails:

```python
config = InferenceConfig(
    preferred_device="auto",
    allow_cpu_fallback=True
)
engine = GPUInferenceEngine(config)

# If GPU fails, engine automatically uses CPU
# No code changes needed - it just works
```

### Manual Device Selection

```python
# Check if GPU is available before inference
if torch.cuda.is_available():
    config = InferenceConfig(preferred_device="cuda")
else:
    config = InferenceConfig(preferred_device="cpu")
    print("GPU not available, using CPU")

engine = GPUInferenceEngine(config)
```

### Error Recovery

```python
try:
    results = engine.run_inference(model, images)
except Exception as e:
    print(f"Inference failed: {e}")
    
    # Cleanup and retry with CPU
    engine.cleanup()
    config = InferenceConfig(preferred_device="cpu")
    engine = GPUInferenceEngine(config)
    results = engine.run_inference(model, images)
```

## Performance Monitoring

### Built-in Metrics

The engine provides comprehensive performance metrics:

```python
results = engine.run_inference(model, images)

# Per-inference metrics
for result in results:
    print(f"Inference time: {result['inference_time_ms']:.2f} ms")
    print(f"Device used: {result['device_used']}")
    print(f"Memory usage: {result['memory_usage_mb']:.1f} MB")

# Engine-level metrics (logged automatically)
# Example log output:
# "Inference: 4 images, 45.20ms, 88.5 FPS, 0.25 GB/s, Device: cuda:0, Memory: 156.2MB"
```

### Benchmarking

Use the built-in benchmarking function:

```python
from model.inference import benchmark_gpu_inference

# Create test images
test_images = [create_test_image() for _ in range(100)]

# Run benchmark
benchmark_config = InferenceConfig(batch_size=8)
results = benchmark_gpu_inference(model, test_images, benchmark_config)

if results["success"]:
    print(f"Total images: {results['total_images']}")
    print(f"Total time: {results['total_time_ms']:.2f} ms")
    print(f"Average time per image: {results['avg_time_per_image_ms']:.2f} ms")
    print(f"FPS: {results['fps']:.1f}")
    print(f"Device used: {results['device_used']}")
    print(f"Memory usage: {results['memory_usage_mb']:.1f} MB")
```

### Performance Tips

1. **Warmup**: Run a few inference iterations before benchmarking
2. **Batch Size**: Optimize batch size for your GPU memory
3. **Memory**: Monitor memory usage to avoid OOM errors
4. **CUDNN**: Enable benchmark mode for best performance

## Integration with Existing Pipeline

### Integration Example

```python
class OptimizedShrimpDetector:
    def __init__(self, model_path, use_gpu=True):
        # Configure inference
        if use_gpu:
            config = InferenceConfig(
                batch_size=8,
                enable_fp16=True,
                enable_cudnn_benchmark=True
            )
        else:
            config = InferenceConfig(
                preferred_device="cpu",
                batch_size=4
            )
        
        self.engine = GPUInferenceEngine(config)
        self.model = self._load_and_optimize_model(model_path)
    
    def _load_and_optimize_model(self, model_path):
        # Load your model
        model = load_model(model_path)
        
        # Optimize for inference
        model = self.engine.optimize_for_inference(model)
        
        return model
    
    def detect_shrimp(self, images):
        """Detect shrimp in a batch of images."""
        results = self.engine.run_inference(
            self.model, 
            images, 
            return_format="dict"
        )
        
        # Process results
        detections = []
        for result in results:
            detections.append({
                'boxes': result.get('detections', []),
                'inference_time': result['inference_time_ms'],
                'device': result['device_used']
            })
        
        return detections
    
    def get_performance_stats(self):
        """Get current performance statistics."""
        return self.engine.get_device_status()
    
    def cleanup(self):
        """Clean up resources."""
        self.engine.cleanup()

# Usage
detector = OptimizedShrimpDetector("models/shrimp_detector.pt", use_gpu=True)
images = load_test_images()
detections = detector.detect_shrimp(images)
stats = detector.get_performance_stats()
detector.cleanup()
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```python
   # Solution: Reduce batch size or memory usage
   config = InferenceConfig(
       batch_size=2,  # Reduce batch size
       max_memory_usage_gb=2.0  # Limit memory
   )
   ```

2. **FP16 Not Working**
   ```python
   # Solution: Check GPU support and disable FP16
   engine = GPUInferenceEngine()
   if not engine.supports_fp16:
       config = InferenceConfig(enable_fp16=False)
   ```

3. **Slow Inference**
   ```python
   # Solution: Enable optimizations
   config = InferenceConfig(
       enable_cudnn_benchmark=True,
       batch_size=optimized_batch_size
   )
   ```

### Performance Optimization Checklist

- [ ] Enable CUDNN benchmark mode
- [ ] Use appropriate batch size for GPU memory
- [ ] Enable FP16 if GPU supports it
- [ ] Use pin_memory for faster transfers
- [ ] Monitor memory usage to avoid OOM
- [ ] Warmup model before benchmarking
- [ ] Use deterministic mode only when needed

## Expected Performance Improvements

### GPU vs CPU Performance

| Operation | CPU Time | GPU Time | Speedup |
|-----------|----------|----------|---------|
| Single image | 150ms | 25ms | 6x |
| Batch (8 images) | 1200ms | 60ms | 20x |
| Memory usage | 2GB | 0.5GB | 4x less |

### FP16 vs FP32 Performance

| Metric | FP32 | FP16 | Improvement |
|--------|------|------|-------------|
| Inference time | 25ms | 15ms | 40% faster |
| Memory usage | 1GB | 0.5GB | 50% less |
| Accuracy loss | 0% | <1% | Minimal |

## Best Practices

1. **Always cleanup**: Call `engine.cleanup()` when done
2. **Monitor memory**: Check memory usage during long runs
3. **Handle fallbacks**: Design for CPU fallback scenarios
4. **Batch wisely**: Optimize batch size for your hardware
5. **Warmup models**: Run inference a few times before measuring
6. **Log performance**: Use built-in logging for monitoring
7. **Test thoroughly**: Validate accuracy with optimizations

## Support

For issues related to GPU inference:

1. Check device detection: `engine.detect_device()`
2. Verify memory usage: `engine._get_memory_usage()`
3. Test with smaller batches
4. Enable debug logging for detailed information
5. Consult NVIDIA documentation for GPU-specific issues