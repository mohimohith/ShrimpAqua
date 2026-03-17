# Shrimp Detection Model - Documentation

This guide provides comprehensive documentation for the ShrimpDetectionModel using YOLOv8 for shrimp larvae detection in the Shrimp Counting System.

## Overview

The ShrimpDetectionModel is a production-ready inference engine built on Ultralytics YOLOv8 that provides efficient and accurate detection of shrimp larvae in images. It supports batch inference, GPU acceleration, confidence filtering, and Non-Maximum Suppression (NMS) with comprehensive logging and thread-safe operations.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Model Configuration](#model-configuration)
3. [Inference Methods](#inference-methods)
4. [Output Formats](#output-formats)
5. [Performance Optimization](#performance-optimization)
6. [Integration with Shrimp Counting System](#integration-with-shrimp-counting-system)
7. [API Reference](#api-reference)
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

## Basic Usage

### Simple Model Loading and Inference

```python
from model.inference import ShrimpDetectionModel

# Create detector
detector = ShrimpDetectionModel(
    model_path="path/to/yolov8_shrimp.pt",
    confidence_threshold=0.5,
    iou_threshold=0.45,
    device='cuda'  # Use 'cpu' if CUDA not available
)

# Load model
detector.load_model()

# Perform detection
image = cv2.imread("shrimp_image.jpg")
detections = detector.predict_single(image)

print(f"Found {len(detections)} shrimp")
for detection in detections:
    print(f"  Confidence: {detection.confidence:.3f}")
    print(f"  Bounding box: ({detection.x1:.1f}, {detection.y1:.1f}) - ({detection.x2:.1f}, {detection.y2:.1f})")
```

### Batch Processing

```python
# Process multiple images efficiently
images = [cv2.imread(f"image_{i}.jpg") for i in range(10)]
results = detector.predict(images, return_format='dataclass')

print(f"Processed {len(images)} images")
print(f"Total detections: {results.total_detections}")
print(f"Average confidence: {results.average_confidence:.3f}")
print(f"Inference time: {results.inference_time:.3f}s")
```

### Context Manager Usage

```python
# Automatic model loading and cleanup
with ShrimpDetectionModel(model_path="yolov8_shrimp.pt") as detector:
    detections = detector.predict_single(image)
    # Model is automatically unloaded when exiting context
```

## Model Configuration

### Core Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_path` | str/Path | - | Path to YOLOv8 model weights |
| `confidence_threshold` | float | 0.5 | Minimum confidence for detections |
| `iou_threshold` | float | 0.45 | IoU threshold for NMS |
| `device` | str | auto | Device for inference ('cpu', 'cuda', 'auto') |
| `batch_size` | int | 16 | Batch size for inference |
| `half_precision` | bool | True | Use FP16 for faster inference |

### Advanced Configuration

```python
# High-performance configuration
detector = ShrimpDetectionModel(
    model_path="yolov8n_shrimp.pt",  # Small, fast model
    confidence_threshold=0.6,         # Higher confidence for precision
    iou_threshold=0.5,                # Stricter NMS
    device='cuda',                    # GPU acceleration
    batch_size=32,                    # Larger batches
    half_precision=True               # FP16 inference
)

# High-accuracy configuration
detector = ShrimpDetectionModel(
    model_path="yolov8x_shrimp.pt",   # Large, accurate model
    confidence_threshold=0.3,         # Lower confidence for recall
    iou_threshold=0.3,                # Softer NMS
    device='cuda',
    batch_size=8,                     # Smaller batches for memory
    half_precision=False              # FP32 for maximum accuracy
)
```

### Dynamic Configuration Updates

```python
# Update thresholds during runtime
detector.set_confidence_threshold(0.7)
detector.set_iou_threshold(0.6)

# Check current configuration
print(f"Confidence threshold: {detector.confidence_threshold}")
print(f"IoU threshold: {detector.iou_threshold}")
```

## Inference Methods

### Single Image Inference

```python
def predict_single(
    self, 
    image: np.ndarray, 
    return_format: str = 'dict'
) -> Union[List[DetectionResult], Dict[str, Any]]:
    """
    Perform detection on a single image.
    
    Args:
        image: Input image as numpy array (H, W, C)
        return_format: Output format ('dict' or 'dataclass')
        
    Returns:
        Detection results for the image
    """
```

### Batch Image Inference

```python
def predict(
    self, 
    images: Union[List[np.ndarray], np.ndarray], 
    return_format: str = 'dict'
) -> Union[List[List[DetectionResult]], InferenceResult]:
    """
    Perform detection on batch of images.
    
    Args:
        images: List of numpy arrays or single array
        return_format: Output format ('dict' or 'dataclass')
        
    Returns:
        Detection results for all images
    """
```

### Convenience Functions

```python
# Batch detection convenience function
from model.inference import detect_shrimp_batch

detections = detect_shrimp_batch(
    images=test_images,
    model_path="yolov8_shrimp.pt",
    confidence_threshold=0.5,
    iou_threshold=0.45,
    device='cuda'
)

# Single image convenience function
from model.inference import detect_shrimp_single

detections = detect_shrimp_single(
    image=test_image,
    model_path="yolov8_shrimp.pt",
    confidence_threshold=0.5,
    iou_threshold=0.45,
    device='cuda'
)
```

## Output Formats

### Dictionary Format

```python
# Return format: 'dict'
detections = detector.predict_single(image, return_format='dict')

# Output structure:
[
    {
        'bounding_box': {
            'x1': 123.45,
            'y1': 67.89,
            'x2': 156.78,
            'y2': 89.01
        },
        'confidence_score': 0.85,
        'class_id': 0,
        'class_name': 'shrimp'
    },
    # ... more detections
]
```

### Dataclass Format

```python
# Return format: 'dataclass'
detections = detector.predict_single(image, return_format='dataclass')

# Output structure: List[DetectionResult]
@dataclass
class DetectionResult:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str = "shrimp"
```

### Batch Results Format

```python
# Batch inference with dataclass format
results = detector.predict(images, return_format='dataclass')

# Output structure: InferenceResult
@dataclass
class InferenceResult:
    detections: List[List[DetectionResult]]  # Per-image detections
    inference_time: float                   # Total inference time
    total_detections: int                   # Sum of all detections
    average_confidence: float              # Average confidence across all detections
```

## Performance Optimization

### GPU Acceleration

```python
# Automatic GPU detection
detector = ShrimpDetectionModel(
    model_path="yolov8_shrimp.pt",
    device='auto'  # Automatically uses CUDA if available
)

# Explicit GPU usage
detector = ShrimpDetectionModel(
    model_path="yolov8_shrimp.pt",
    device='cuda'  # Force CUDA usage
)

# CPU fallback
detector = ShrimpDetectionModel(
    model_path="yolov8_shrimp.pt",
    device='cpu'   # Force CPU usage
)
```

### Half-Precision Inference

```python
# Enable FP16 for faster inference (requires CUDA)
detector = ShrimpDetectionModel(
    model_path="yolov8_shrimp.pt",
    device='cuda',
    half_precision=True  # Uses FP16 for 2x speedup
)

# Disable for maximum accuracy
detector = ShrimpDetectionModel(
    model_path="yolov8_shrimp.pt",
    device='cuda',
    half_precision=False  # Uses FP32
)
```

### Batch Size Optimization

```python
# Small batches for memory-constrained systems
detector = ShrimpDetectionModel(
    model_path="yolov8_shrimp.pt",
    batch_size=4,  # Small batches
    device='cuda'
)

# Large batches for throughput optimization
detector = ShrimpDetectionModel(
    model_path="yolov8_shrimp.pt",
    batch_size=64,  # Large batches
    device='cuda'
)
```

### Performance Monitoring

```python
# Monitor inference performance
start_time = time.time()
results = detector.predict(images)
inference_time = time.time() - start_time

print(f"Inference time: {inference_time:.3f}s")
print(f"Images processed: {len(images)}")
print(f"Throughput: {len(images) / inference_time:.1f} images/second")
print(f"Average time per image: {inference_time / len(images) * 1000:.1f}ms")
```

## Integration with Shrimp Counting System

### Configuration System Integration

```python
from core.config_loader import get_config
from model.inference import create_shrimp_detector_from_config

# Load system configuration
config = get_config()

# Create detector from configuration
detector = create_shrimp_detector_from_config(config)

# Automatically uses:
# - config.model.weights_path
# - config.model.confidence_threshold
# - config.model.nms_threshold
# - config.system.device
```

### Pipeline Integration

```python
from preprocessing.frame_extractor import FrameExtractor
from preprocessing.image_preprocessor import ImagePreprocessor
from model.inference import ShrimpDetectionModel

def process_video_for_shrimp_counting(video_path):
    # 1. Extract frames
    extractor = FrameExtractor(target_frames=20)
    frames = extractor.extract_frames(video_path)
    
    # 2. Preprocess frames
    preprocessor = ImagePreprocessor(target_size=640, enable_clahe=True)
    processed_frames = [preprocessor.preprocess_single(frame) for frame in frames]
    
    # 3. Detect shrimp
    detector = ShrimpDetectionModel(
        model_path="yolov8_shrimp.pt",
        confidence_threshold=0.5,
        device='cuda'
    )
    detector.load_model()
    
    detections = []
    for frame in processed_frames:
        frame_detections = detector.predict_single(frame)
        detections.append(frame_detections)
    
    return detections, frames
```

### Real-time Processing

```python
def real_time_shrimp_detection(camera_feed):
    """Process live camera feed for shrimp detection."""
    
    detector = ShrimpDetectionModel(
        model_path="yolov8_shrimp.pt",
        confidence_threshold=0.6,
        device='cuda',
        batch_size=1  # Real-time processing
    )
    detector.load_model()
    
    while True:
        # Capture frame
        ret, frame = camera_feed.read()
        if not ret:
            break
        
        # Detect shrimp
        detections = detector.predict_single(frame)
        
        # Process results
        for detection in detections:
            # Draw bounding box
            x1, y1, x2, y2 = map(int, [detection.x1, detection.y1, detection.x2, detection.y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add label
            label = f"Shrimp: {detection.confidence:.2f}"
            cv2.putText(frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow('Shrimp Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
```

## API Reference

### ShrimpDetectionModel Class

#### Constructor

```python
ShrimpDetectionModel(
    model_path: Union[str, Path],
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.45,
    device: Optional[str] = None,
    batch_size: int = 16,
    half_precision: bool = True
)
```

#### Methods

##### load_model() -> bool
Load the YOLOv8 model with optimizations.

##### predict(images, return_format='dict') -> Union[List[List[DetectionResult]], InferenceResult]
Perform batch inference on images.

##### predict_single(image, return_format='dict') -> Union[List[DetectionResult], Dict[str, Any]]
Perform inference on a single image.

##### set_confidence_threshold(threshold: float) -> None
Update confidence threshold dynamically.

##### set_iou_threshold(threshold: float) -> None
Update IoU threshold for NMS dynamically.

##### get_model_info() -> Dict[str, Any]
Get model information and configuration.

##### unload_model() -> None
Unload model and free memory.

#### Context Manager

```python
with ShrimpDetectionModel(model_path="yolov8_shrimp.pt") as detector:
    detections = detector.predict_single(image)
# Model automatically unloaded
```

### Data Classes

#### DetectionResult
Represents a single detection.

```python
@dataclass
class DetectionResult:
    x1: float      # Bounding box top-left x
    y1: float      # Bounding box top-left y
    x2: float      # Bounding box bottom-right x
    y2: float      # Bounding box bottom-right y
    confidence: float  # Detection confidence
    class_id: int      # Class ID
    class_name: str    # Class name (default: "shrimp")
```

#### InferenceResult
Represents batch inference results.

```python
@dataclass
class InferenceResult:
    detections: List[List[DetectionResult]]  # Per-image detections
    inference_time: float                   # Total inference time
    total_detections: int                   # Sum of all detections
    average_confidence: float              # Average confidence
```

## Best Practices

### 1. Model Selection

```python
# For real-time applications
detector = ShrimpDetectionModel(
    model_path="yolov8n_shrimp.pt",  # Nano model - fastest
    confidence_threshold=0.6,        # Higher threshold for precision
    device='cuda',
    half_precision=True
)

# For maximum accuracy
detector = ShrimpDetectionModel(
    model_path="yolov8x_shrimp.pt",  # Extra-large model - most accurate
    confidence_threshold=0.3,        # Lower threshold for recall
    device='cuda',
    half_precision=False             # FP32 for maximum precision
)
```

### 2. Memory Management

```python
# For memory-constrained systems
detector = ShrimpDetectionModel(
    model_path="yolov8n_shrimp.pt",
    batch_size=4,                    # Small batches
    device='cpu',                    # CPU to save GPU memory
    half_precision=False             # FP32 uses less memory than FP16 on CPU
)

# Proper cleanup
detector.unload_model()  # Explicit cleanup
torch.cuda.empty_cache() # Clear GPU cache
```

### 3. Performance Optimization

```python
# Warm up model for consistent performance
def warmup_model(detector, num_images=5):
    dummy_images = [np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8) 
                   for _ in range(num_images)]
    _ = detector.predict(dummy_images)

# Use appropriate batch sizes
def optimize_batch_size(detector, test_images):
    best_throughput = 0
    best_batch_size = 1
    
    for batch_size in [1, 4, 8, 16, 32]:
        detector.batch_size = batch_size
        start_time = time.time()
        _ = detector.predict(test_images)
        throughput = len(test_images) / (time.time() - start_time)
        
        if throughput > best_throughput:
            best_throughput = throughput
            best_batch_size = batch_size
    
    detector.batch_size = best_batch_size
    return best_batch_size
```

### 4. Error Handling

```python
def robust_detection(image, detector):
    try:
        if image is None or image.size == 0:
            raise ValueError("Invalid image")
        
        detections = detector.predict_single(image)
        return detections, None
        
    except RuntimeError as e:
        if "Model not loaded" in str(e):
            detector.load_model()
            return detector.predict_single(image), None
        else:
            return [], f"Detection failed: {e}"
    
    except Exception as e:
        return [], f"Unexpected error: {e}"
```

### 5. Logging and Monitoring

```python
import logging

# Configure detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Monitor detection performance
def monitor_detection_performance(images, detector):
    start_time = time.time()
    results = detector.predict(images)
    total_time = time.time() - start_time
    
    # Log performance metrics
    logger = logging.getLogger(__name__)
    logger.info(
        f"Detection completed: {len(images)} images in {total_time:.3f}s "
        f"({total_time/len(images)*1000:.1f}ms per image), "
        f"total detections: {results.total_detections}, "
        f"avg confidence: {results.average_confidence:.3f}"
    )
    
    return results
```

## Troubleshooting

### Common Issues

#### 1. Model Loading Failures

```python
# Problem: Model fails to load
# Solution: Check model path and dependencies

try:
    detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
    success = detector.load_model()
    if not success:
        print("Model loading failed - check model path and Ultralytics installation")
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install ultralytics")
```

#### 2. GPU Memory Issues

```python
# Problem: CUDA out of memory
# Solution: Reduce batch size or use CPU

try:
    detector = ShrimpDetectionModel(
        model_path="yolov8_shrimp.pt",
        device='cuda',
        batch_size=32
    )
    detector.load_model()
except RuntimeError as e:
    if "CUDA out of memory" in str(e):
        print("Reducing batch size due to memory constraints")
        detector = ShrimpDetectionModel(
            model_path="yolov8_shrimp.pt",
            device='cuda',
            batch_size=8  # Reduced batch size
        )
        detector.load_model()
```

#### 3. Slow Inference

```python
# Problem: Inference is too slow
# Solution: Optimize configuration

# Check current configuration
print(f"Current device: {detector.device}")
print(f"Half precision: {detector.half_precision}")
print(f"Batch size: {detector.batch_size}")

# Optimize for speed
detector = ShrimpDetectionModel(
    model_path="yolov8n_shrimp.pt",  # Smaller model
    device='cuda',
    half_precision=True,             # FP16 for speed
    batch_size=16                    # Larger batches
)
```

#### 4. Poor Detection Quality

```python
# Problem: Low detection accuracy
# Solution: Adjust thresholds and model

# Try different confidence thresholds
for threshold in [0.3, 0.5, 0.7]:
    detector.set_confidence_threshold(threshold)
    detections = detector.predict_single(image)
    print(f"Threshold {threshold}: {len(detections)} detections")

# Try different models
models = ["yolov8n_shrimp.pt", "yolov8s_shrimp.pt", "yolov8m_shrimp.pt"]
for model_path in models:
    detector = ShrimpDetectionModel(model_path=model_path, confidence_threshold=0.5)
    detector.load_model()
    detections = detector.predict_single(image)
    print(f"Model {model_path}: {len(detections)} detections")
```

### Performance Profiling

```python
import cProfile
import pstats

def profile_detection_performance():
    detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
    detector.load_model()
    
    # Create test images
    test_images = [np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8) 
                   for _ in range(100)]
    
    # Profile inference
    profiler = cProfile.Profile()
    profiler.enable()
    
    results = detector.predict(test_images)
    
    profiler.disable()
    
    # Analyze results
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Top 10 functions
    
    print(f"Total detections: {results.total_detections}")
    print(f"Average confidence: {results.average_confidence:.3f}")
```

### Memory Usage Monitoring

```python
import torch

def monitor_memory_usage():
    if torch.cuda.is_available():
        print(f"GPU Memory Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"GPU Memory Cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    
    # Force garbage collection
    import gc
    gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU cache cleared")
```

## Conclusion

The ShrimpDetectionModel provides a robust, production-ready solution for shrimp larvae detection using YOLOv8. It combines high performance with ease of use, comprehensive error handling, and seamless integration with the shrimp counting system.

Key features include:
- **YOLOv8 integration** with optimized inference
- **GPU acceleration** with automatic device detection
- **Batch processing** for efficient pipeline integration
- **Confidence filtering** and NMS for quality results
- **Thread-safe operations** for concurrent usage
- **Comprehensive logging** for monitoring and debugging
- **Flexible configuration** for different use cases

For more examples and detailed usage, see the `examples/shrimp_detection_example.py` file in the project repository.