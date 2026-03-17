# Image Preprocessing Module - Documentation

This guide provides comprehensive documentation for the ImagePreprocessor module optimized for shrimp larvae detection in the Shrimp Counting System.

## Overview

The ImagePreprocessor module is specifically designed to enhance visibility of small, semi-transparent shrimp post-larvae (PL) through optimized preprocessing techniques. It provides efficient image processing with CLAHE contrast enhancement, aspect ratio preservation, and PyTorch integration while maintaining strict performance requirements.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Configuration Options](#configuration-options)
3. [Performance Optimization](#performance-optimization)
4. [CLAHE Enhancement](#clahe-enhancement)
5. [Aspect Ratio Preservation](#aspect-ratio-preservation)
6. [API Reference](#api-reference)
7. [Integration Examples](#integration-examples)
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

## Basic Usage

### Single Image Preprocessing

```python
from preprocessing.image_preprocessor import ImagePreprocessor
import cv2
import numpy as np

# Load image
image = cv2.imread("shrimp_image.jpg")

# Create preprocessor
preprocessor = ImagePreprocessor(
    target_image_size=1280,
    enable_clahe=True,
    device='cuda'  # Use GPU if available
)

# Preprocess image
tensor = preprocessor.preprocess_single(image)

print(f"Original shape: {image.shape}")
print(f"Processed shape: {tensor.shape}")
print(f"Tensor range: [{tensor.min():.3f}, {tensor.max():.3f}]")
```

### Batch Image Preprocessing

```python
# List of images
images = [cv2.imread(f"image_{i}.jpg") for i in range(10)]

# Batch preprocessing
batch_tensor = preprocessor.preprocess_batch(images)

print(f"Batch shape: {batch_tensor.shape}")  # (10, 3, 1280, 1280)
```

### Convenience Functions

```python
from preprocessing.image_preprocessor import preprocess_shrimp_image, preprocess_shrimp_batch

# Single image
tensor = preprocess_shrimp_image(
    image, 
    target_size=640, 
    enable_clahe=True, 
    device='cpu'
)

# Batch processing
batch_tensor = preprocess_shrimp_batch(
    images, 
    target_size=1280, 
    enable_clahe=True, 
    device='cuda'
)
```

## Configuration Options

### Core Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `target_image_size` | int or tuple | 1280 | Target size for resizing |
| `enable_clahe` | bool | True | Enable CLAHE contrast enhancement |
| `clahe_clip_limit` | float | 2.0 | CLAHE clip limit for contrast |
| `clahe_tile_grid_size` | tuple | (8, 8) | CLAHE tile grid size |
| `device` | str | 'cpu' | Target device ('cpu' or 'cuda') |

### Advanced Configuration

```python
# Custom configuration for shrimp detection
preprocessor = ImagePreprocessor(
    target_image_size=(1280, 1280),  # Square format
    enable_clahe=True,
    clahe_clip_limit=3.0,  # Higher contrast for low-visibility shrimp
    clahe_tile_grid_size=(16, 16),  # Larger tiles for smoother enhancement
    device='cuda' if torch.cuda.is_available() else 'cpu'
)
```

## Performance Optimization

### Timing Requirements

The ImagePreprocessor is optimized to meet strict performance requirements:

- **Single image**: < 10ms per image
- **Batch processing**: Linear scaling with batch size
- **Memory efficiency**: Minimal memory overhead

### Performance Monitoring

```python
import time

# Monitor single image performance
start_time = time.time()
tensor = preprocessor.preprocess_single(image)
processing_time = time.time() - start_time

if processing_time > 0.01:  # 10ms threshold
    print(f"Warning: Processing took {processing_time*1000:.1f}ms")
else:
    print(f"Processing time: {processing_time*1000:.1f}ms")
```

### Optimization Tips

1. **Reuse preprocessor instances** for batch processing
2. **Use GPU acceleration** when available
3. **Choose appropriate target sizes** based on model requirements
4. **Enable CLAHE** only when needed for contrast enhancement

```python
# Efficient batch processing
preprocessor = ImagePreprocessor(target_size=640, enable_clahe=True, device='cuda')

# Process multiple batches efficiently
for batch in image_batches:
    batch_tensor = preprocessor.preprocess_batch(batch)
    # Process batch_tensor...
```

## CLAHE Enhancement

### What is CLAHE?

CLAHE (Contrast Limited Adaptive Histogram Equalization) is an advanced contrast enhancement technique that:

- **Adaptively enhances contrast** in local regions
- **Limits over-amplification** to prevent noise enhancement
- **Preserves natural appearance** while improving visibility

### CLAHE for Shrimp Detection

For shrimp larvae detection, CLAHE is particularly effective because:

- **Enhances low-contrast shrimp** against water background
- **Preserves shrimp transparency** characteristics
- **Reduces water turbidity effects**
- **Improves model detection accuracy**

### CLAHE Configuration

```python
# Conservative CLAHE settings
preprocessor = ImagePreprocessor(
    enable_clahe=True,
    clahe_clip_limit=2.0,  # Moderate enhancement
    clahe_tile_grid_size=(8, 8)  # Standard tile size
)

# Aggressive CLAHE for low-contrast images
preprocessor = ImagePreprocessor(
    enable_clahe=True,
    clahe_clip_limit=4.0,  # Strong enhancement
    clahe_tile_grid_size=(16, 16)  # Larger tiles
)
```

### CLAHE Implementation Details

The preprocessor applies CLAHE in LAB color space for better results:

1. **Convert RGB to LAB**: Separates luminance from color
2. **Apply CLAHE to L channel**: Enhances contrast without affecting colors
3. **Convert back to RGB**: Maintains natural color appearance

```python
def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel
    l_enhanced = self.clahe.apply(l)
    
    # Merge and convert back
    enhanced_lab = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
```

## Aspect Ratio Preservation

### Why Preserve Aspect Ratio?

Preserving aspect ratio is crucial for shrimp detection because:

- **Maintains shrimp proportions** for accurate detection
- **Prevents distortion** that could affect model performance
- **Preserves spatial relationships** in the image

### Resizing Strategy

The preprocessor uses a smart resizing strategy:

1. **Calculate scaling factor** to fit within target size
2. **Resize while preserving aspect ratio**
3. **Pad with zeros** to reach exact target dimensions
4. **Center the image** on the padded canvas

```python
def _resize_with_aspect_ratio(self, image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    
    # Calculate scaling factor
    scale = min(self.target_height / h, self.target_width / w)
    
    # Calculate new dimensions
    new_h = int(h * scale)
    new_w = int(w * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create padded canvas
    canvas = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)
    
    # Center image on canvas
    top = (self.target_height - new_h) // 2
    left = (self.target_width - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = resized
    
    return canvas
```

### Example: Aspect Ratio Preservation

```python
# Original image: 1920x1080 (16:9 aspect ratio)
# Target size: 1280x1280 (1:1 aspect ratio)

# Result: Image resized to 1280x720, centered on 1280x1280 canvas
# Top and bottom padding: 280 pixels each
```

## API Reference

### ImagePreprocessor Class

#### Constructor

```python
ImagePreprocessor(
    target_image_size: Union[int, Tuple[int, int]] = 1280,
    enable_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
    device: str = 'cpu'
)
```

**Parameters:**
- `target_image_size`: Target size for resizing (int for square, tuple for custom)
- `enable_clahe`: Enable CLAHE contrast enhancement
- `clahe_clip_limit`: CLAHE clip limit (higher = more contrast)
- `clahe_tile_grid_size`: CLAHE tile grid size (larger = smoother)
- `device`: Target device for tensor conversion

#### Methods

##### preprocess_single(image, return_original_size=False)

Preprocess a single image.

**Parameters:**
- `image`: Input image as numpy array (H, W, C) in BGR format
- `return_original_size`: Return original image size

**Returns:**
- `torch.Tensor`: Preprocessed image tensor (C, H, W) normalized to [0,1]
- Optional: `(tensor, (orig_h, orig_w))` if `return_original_size=True`

##### preprocess_batch(images)

Preprocess a batch of images efficiently.

**Parameters:**
- `images`: List of input images as numpy arrays

**Returns:**
- `torch.Tensor`: Batch tensor (N, C, H, W) normalized to [0,1]

##### set_device(device)

Change target device for tensor conversion.

**Parameters:**
- `device`: Target device ('cpu' or 'cuda')

##### toggle_clahe(enable)

Enable or disable CLAHE enhancement.

**Parameters:**
- `enable`: Whether to enable CLAHE

##### get_config()

Get current configuration.

**Returns:**
- `dict`: Current configuration parameters

### Convenience Functions

#### preprocess_shrimp_image(image, target_size=1280, enable_clahe=True, device='cpu')

Convenience function for single image preprocessing.

#### preprocess_shrimp_batch(images, target_size=1280, enable_clahe=True, device='cpu')

Convenience function for batch image preprocessing.

### ShrimpImageProcessor Class

High-level processor for shrimp counting workflows.

#### process_video_frames(frames)

Process video frames for shrimp detection.

**Returns:**
- `(batch_tensor, original_sizes)`: Batch tensor and original sizes

#### process_and_save(images, output_dir)

Process images and save as tensors for later use.

**Returns:**
- `List[Path]`: List of saved tensor file paths

## Integration Examples

### Integration with Configuration System

```python
from core.config_loader import get_config
from preprocessing.image_preprocessor import ImagePreprocessor

def create_preprocessor_from_config():
    config = get_config()
    
    return ImagePreprocessor(
        target_image_size=config.model.input_image_size[0],  # Use model config
        enable_clahe=config.advanced.performance.enable_caching,  # Use advanced config
        device=config.system.device  # Use system config
    )

# Usage
preprocessor = create_preprocessor_from_config()
tensor = preprocessor.preprocess_single(image)
```

### Integration with Model Inference

```python
from preprocessing.image_preprocessor import ImagePreprocessor
import torch

def preprocess_and_infer(image, model, preprocessor):
    # Preprocess image
    tensor = preprocessor.preprocess_single(image)
    
    # Add batch dimension
    batch_tensor = tensor.unsqueeze(0)
    
    # Run inference
    model.eval()
    with torch.no_grad():
        predictions = model(batch_tensor)
    
    return predictions

# Usage
preprocessor = ImagePreprocessor(target_size=640, enable_clahe=True)
predictions = preprocess_and_infer(image, model, preprocessor)
```

### Integration with Frame Extraction Pipeline

```python
from preprocessing.frame_extractor import FrameExtractor
from preprocessing.image_preprocessor import ImagePreprocessor

def process_video_for_shrimp_counting(video_path):
    # Extract frames
    extractor = FrameExtractor(target_frames=20)
    frames = extractor.extract_frames(video_path)
    
    # Preprocess frames
    preprocessor = ImagePreprocessor(target_size=1280, enable_clahe=True)
    batch_tensor, original_sizes = preprocessor.process_video_frames(frames)
    
    return batch_tensor, original_sizes, frames

# Usage
batch_tensor, sizes, frames = process_video_for_shrimp_counting("video.mp4")
```

### Batch Processing Pipeline

```python
def process_shrimp_images_batch(image_paths, output_dir):
    # Load images
    images = [cv2.imread(path) for path in image_paths]
    
    # Preprocess
    preprocessor = ImagePreprocessor(target_size=640, enable_clahe=True)
    batch_tensor = preprocessor.preprocess_batch(images)
    
    # Save processed tensors
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    for i, tensor in enumerate(batch_tensor):
        torch.save(tensor.cpu(), output_dir / f"image_{i:04d}.pt")
    
    return batch_tensor

# Usage
batch_tensor = process_shrimp_images_batch(image_paths, "processed_tensors/")
```

## Best Practices

### 1. Configuration Selection

```python
# For high-resolution images with small shrimp
preprocessor = ImagePreprocessor(
    target_image_size=1280,  # Larger size for small objects
    enable_clahe=True,       # Enhance low-contrast shrimp
    clahe_clip_limit=3.0,    # Moderate enhancement
    device='cuda'            # GPU acceleration
)

# For real-time processing
preprocessor = ImagePreprocessor(
    target_image_size=640,   # Smaller size for speed
    enable_clahe=False,      # Skip enhancement for speed
    device='cuda'            # GPU acceleration
)
```

### 2. Memory Management

```python
# For large batches, process in chunks
def process_large_batch(images, chunk_size=16):
    preprocessor = ImagePreprocessor()
    results = []
    
    for i in range(0, len(images), chunk_size):
        chunk = images[i:i+chunk_size]
        batch_tensor = preprocessor.preprocess_batch(chunk)
        results.append(batch_tensor)
    
    return torch.cat(results, dim=0)
```

### 3. Error Handling

```python
def robust_preprocess(image, preprocessor):
    try:
        return preprocessor.preprocess_single(image)
    except ValueError as e:
        print(f"Preprocessing failed: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None
```

### 4. Performance Monitoring

```python
def monitor_preprocessing_performance(images, preprocessor):
    import time
    
    times = []
    for image in images:
        start_time = time.time()
        tensor = preprocessor.preprocess_single(image)
        times.append(time.time() - start_time)
    
    avg_time = sum(times) / len(times)
    max_time = max(times)
    
    print(f"Average processing time: {avg_time*1000:.2f}ms")
    print(f"Maximum processing time: {max_time*1000:.2f}ms")
    
    if max_time > 0.01:  # 10ms threshold
        print("Warning: Some images exceeded 10ms processing time")
    
    return times
```

## Troubleshooting

### Common Issues

#### 1. Slow Processing

```python
# Problem: Processing takes too long
# Solution: Optimize configuration

# Before (slow)
preprocessor = ImagePreprocessor(
    target_image_size=2048,  # Too large
    enable_clahe=True,       # CLAHE adds overhead
    device='cpu'             # CPU is slower
)

# After (optimized)
preprocessor = ImagePreprocessor(
    target_image_size=640,   # Appropriate size
    enable_clahe=False,      # Skip if not needed
    device='cuda'            # Use GPU
)
```

#### 2. Memory Issues

```python
# Problem: High memory usage for large batches
# Solution: Process in smaller chunks

def process_memory_efficient(images, batch_size=8):
    preprocessor = ImagePreprocessor()
    results = []
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        batch_tensor = preprocessor.preprocess_batch(batch)
        results.append(batch_tensor.cpu())  # Move to CPU to save GPU memory
    
    return torch.cat(results, dim=0)
```

#### 3. Poor Shrimp Visibility

```python
# Problem: Shrimp not visible after preprocessing
# Solution: Adjust CLAHE settings

preprocessor = ImagePreprocessor(
    enable_clahe=True,
    clahe_clip_limit=4.0,        # Increase contrast
    clahe_tile_grid_size=(16, 16),  # Larger tiles for smoother enhancement
    target_image_size=1280       # Larger size for small shrimp
)
```

#### 4. Aspect Ratio Issues

```python
# Problem: Images appear distorted
# Solution: Ensure proper aspect ratio handling

# The preprocessor automatically handles aspect ratio preservation
# But you can verify:
original_h, original_w = image.shape[:2]
tensor = preprocessor.preprocess_single(image)
processed_h, processed_w = tensor.shape[1], tensor.shape[2]

print(f"Original aspect ratio: {original_w/original_h:.2f}")
print(f"Processed aspect ratio: {processed_w/processed_h:.2f}")
```

### Debug Information

Enable debug logging to troubleshoot issues:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# This will show detailed preprocessing logs
preprocessor = ImagePreprocessor()
tensor = preprocessor.preprocess_single(image)
```

### Performance Profiling

```python
import cProfile
import pstats

def profile_preprocessing():
    preprocessor = ImagePreprocessor()
    images = [create_sample_shrimp_image() for _ in range(100)]
    
    profiler = cProfile.Profile()
    profiler.enable()
    
    for image in images:
        preprocessor.preprocess_single(image)
    
    profiler.disable()
    
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Show top 10 functions

profile_preprocessing()
```

## Conclusion

The ImagePreprocessor module provides a robust, optimized solution for preprocessing images in the Shrimp Counting System. It combines advanced contrast enhancement techniques with efficient processing to meet the specific challenges of detecting small, semi-transparent shrimp larvae.

Key features include:
- **CLAHE enhancement** for improved shrimp visibility
- **Aspect ratio preservation** for accurate detection
- **Performance optimization** meeting 10ms per image requirements
- **PyTorch integration** for seamless model workflows
- **Comprehensive error handling** for production reliability

For more examples and detailed usage, see the `examples/image_preprocessing_example.py` file in the project repository.