# Shrimp Augmentation Pipeline Guide

This guide provides comprehensive information about the ShrimpAugmentationPipeline, a specialized data augmentation system designed for shrimp larvae detection and counting tasks.

## Overview

The ShrimpAugmentationPipeline uses the Albumentations library to apply realistic augmentations that simulate hatchery environment variations while maintaining correct bounding box coordinates. It's specifically designed for shrimp larvae detection where:

- Shrimp are very small and semi-transparent
- Models must be robust to environmental variations
- Augmentations should simulate real hatchery environments

## Features

### Required Augmentations
- **Brightness/contrast adjustment**: Simulates lighting variations in hatchery environments
- **Gaussian blur**: Represents water movement and camera focus variations
- **Image noise**: Simulates sensor noise and water particles
- **Rotation (-10° to +10°)**: Accounts for camera movement and positioning
- **Horizontal flip**: Provides additional training data diversity
- **Slight perspective distortion**: Simulates water surface effects

### Additional Features
- **Bounding box validation and clipping**: Ensures boxes remain within image boundaries
- **YOLO format support**: Compatible with popular object detection formats
- **Hatchery environment simulation**: Realistic augmentation for aquaculture applications
- **Configurable probabilities**: Fine-tune augmentation application rates
- **PyTorch integration**: Seamless integration with training pipelines
- **Error handling and logging**: Robust error management and detailed logging

## Installation

The augmentation pipeline requires the Albumentations library:

```bash
pip install albumentations
```

## Basic Usage

### Creating a Pipeline

```python
from dataset.augmentation import ShrimpAugmentationPipeline

# Create a basic pipeline
pipeline = ShrimpAugmentationPipeline(
    enable_brightness_contrast=True,
    brightness_limit=0.2,
    contrast_limit=0.2,
    
    enable_gaussian_blur=True,
    blur_limit=(1, 3),
    blur_probability=0.3,
    
    enable_noise=True,
    noise_limit=0.05,
    noise_probability=0.3,
    
    enable_rotation=True,
    rotation_limit=10.0,
    rotation_probability=0.5,
    
    enable_horizontal_flip=True,
    flip_probability=0.5,
    
    enable_perspective=True,
    perspective_scale=0.05,
    perspective_probability=0.3,
    
    image_size=(640, 640),
    normalize=True,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    p=1.0
)
```

### Applying Augmentation

```python
import cv2
import numpy as np

# Load image
image = cv2.imread('shrimp_image.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Define bounding boxes in YOLO format (normalized)
bounding_boxes = [
    (0.5, 0.5, 0.1, 0.05),  # (x_center, y_center, width, height)
    (0.3, 0.7, 0.08, 0.04)
]
class_labels = [0, 0]  # shrimp_larvae class

# Apply augmentation
result = pipeline.augment(image, bounding_boxes, class_labels)

# Access results
augmented_image = result['image']
augmented_bboxes = result['bounding_boxes']
augmented_labels = result['class_labels']
```

### Using Image Paths

```python
# You can also pass image paths directly
result = pipeline.augment('path/to/image.jpg', bounding_boxes, class_labels)
```

## Predefined Pipeline Configurations

The module provides three predefined pipeline configurations:

### Default Pipeline
```python
from dataset.augmentation import create_default_augmentation_pipeline

pipeline = create_default_augmentation_pipeline(
    image_size=(640, 640),
    enable_all=True
)
```

### Minimal Pipeline
```python
from dataset.augmentation import create_minimal_augmentation_pipeline

pipeline = create_minimal_augmentation_pipeline(
    image_size=(640, 640)
)
```

### Aggressive Pipeline
```python
from dataset.augmentation import create_aggressive_augmentation_pipeline

pipeline = create_aggressive_augmentation_pipeline(
    image_size=(640, 640)
)
```

## Configuration Options

### Individual Augmentation Control

```python
# Enable/disable specific augmentations
pipeline.enable_augmentation('gaussian_blur')
pipeline.disable_augmentation('noise')

# Set probabilities for specific augmentations
pipeline.set_probability('rotation', 0.8)
pipeline.set_probability('horizontal_flip', 0.2)
```

### Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable_brightness_contrast` | bool | True | Enable brightness/contrast adjustment |
| `brightness_limit` | float | 0.2 | Brightness adjustment limit (-limit to +limit) |
| `contrast_limit` | float | 0.2 | Contrast adjustment limit (-limit to +limit) |
| `enable_gaussian_blur` | bool | True | Enable Gaussian blur |
| `blur_limit` | tuple | (1, 3) | Blur kernel size range (min, max) |
| `blur_probability` | float | 0.3 | Probability of applying blur |
| `enable_noise` | bool | True | Enable image noise |
| `noise_limit` | float | 0.05 | Noise intensity limit |
| `noise_probability` | float | 0.3 | Probability of applying noise |
| `enable_rotation` | bool | True | Enable rotation |
| `rotation_limit` | float | 10.0 | Maximum rotation angle in degrees |
| `rotation_probability` | float | 0.5 | Probability of applying rotation |
| `enable_horizontal_flip` | bool | True | Enable horizontal flip |
| `flip_probability` | float | 0.5 | Probability of applying flip |
| `enable_perspective` | bool | True | Enable perspective distortion |
| `perspective_scale` | float | 0.05 | Perspective distortion scale |
| `perspective_probability` | float | 0.3 | Probability of applying perspective |
| `image_size` | tuple | (640, 640) | Target image size (height, width) |
| `normalize` | bool | True | Whether to normalize image |
| `mean` | tuple | (0.485, 0.456, 0.406) | Normalization mean values |
| `std` | tuple | (0.229, 0.224, 0.225) | Normalization standard deviation values |
| `p` | float | 1.0 | Overall probability of applying augmentations |

## Advanced Usage

### Hatchery Environment Simulation

Create a pipeline that simulates realistic hatchery conditions:

```python
hatchery_pipeline = ShrimpAugmentationPipeline(
    # Lighting variations common in hatcheries
    enable_brightness_contrast=True,
    brightness_limit=0.3,  # Stronger lighting variations
    contrast_limit=0.2,
    
    # Water movement and bubbles
    enable_gaussian_blur=True,
    blur_limit=(1, 5),  # More blur for water movement
    blur_probability=0.6,
    
    # Sensor noise and water particles
    enable_noise=True,
    noise_limit=0.08,  # More noise
    noise_probability=0.7,
    
    # Camera movement
    enable_rotation=True,
    rotation_limit=5.0,  # Small rotations
    rotation_probability=0.4,
    
    # Reflections and shadows
    enable_horizontal_flip=True,
    flip_probability=0.3,
    
    # Water surface distortion
    enable_perspective=True,
    perspective_scale=0.08,  # More perspective distortion
    perspective_probability=0.5,
    
    image_size=(640, 640),
    normalize=True
)
```

### Bounding Box Validation

The pipeline automatically validates and clips bounding boxes:

```python
# Get augmentation summary
summary = pipeline.get_augmentation_summary()
print(f"Enabled augmentations: {summary['enabled_augmentations']}")
print(f"Disabled augmentations: {summary['disabled_augmentations']}")

# Validate bounding boxes manually
validated_bboxes, validated_labels = pipeline._validate_bounding_boxes(
    bounding_boxes, class_labels, (640, 640)
)
```

### Visualization

Visualize augmentation effects:

```python
# Create visualization
visualization = pipeline.visualize_augmentation(image)

# Access original and augmented images
original_image = visualization['original_image']
augmented_image = visualization['augmented_image']
```

## Integration with Training Pipelines

### PyTorch Integration

The pipeline outputs tensors compatible with PyTorch:

```python
import torch

# Apply augmentation
result = pipeline.augment(image, bounding_boxes, class_labels)

# The image is already a PyTorch tensor
augmented_image = result['image']  # torch.Tensor
print(f"Image shape: {augmented_image.shape}")  # [3, H, W]

# Convert back to numpy if needed
if isinstance(augmented_image, torch.Tensor):
    augmented_image_np = augmented_image.permute(1, 2, 0).cpu().numpy()
```

### DataLoader Integration

```python
from torch.utils.data import Dataset

class ShrimpDataset(Dataset):
    def __init__(self, images, annotations, augmentation_pipeline=None):
        self.images = images
        self.annotations = annotations
        self.augmentation_pipeline = augmentation_pipeline
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        annotations = self.annotations[idx]
        
        if self.augmentation_pipeline:
            result = self.augmentation_pipeline.augment(
                image, 
                annotations['bboxes'], 
                annotations['labels']
            )
            image = result['image']
            annotations['bboxes'] = result['bounding_boxes']
            annotations['labels'] = result['class_labels']
        
        return image, annotations
```

## Error Handling

The pipeline includes comprehensive error handling:

```python
try:
    result = pipeline.augment('nonexistent.jpg', bounding_boxes, class_labels)
except ValueError as e:
    print(f"Error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

## Best Practices

### 1. Bounding Box Format

Use YOLO format for bounding boxes:
- Format: `(x_center, y_center, width, height)`
- All values should be normalized (0.0 to 1.0)
- Coordinates are relative to image dimensions

### 2. Image Format

- Input images should be in RGB format (not BGR)
- Use numpy arrays or valid image paths
- Ensure images are properly loaded before augmentation

### 3. Configuration

- Start with the default pipeline for most use cases
- Use minimal pipeline for testing and debugging
- Use aggressive pipeline for maximum robustness
- Adjust probabilities based on your dataset characteristics

### 4. Performance

- The pipeline is optimized for training-time augmentation
- Consider caching augmented images for inference
- Use appropriate image sizes to balance quality and performance

## Examples

### Complete Training Example

```python
from dataset.augmentation import create_default_augmentation_pipeline
import cv2
import numpy as np

# Create pipeline
pipeline = create_default_augmentation_pipeline()

# Load and augment training data
def augment_training_data(image_path, bboxes, labels):
    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Apply augmentation
    result = pipeline.augment(image, bboxes, labels)
    
    return result['image'], result['bounding_boxes'], result['class_labels']

# Example usage
augmented_image, augmented_bboxes, augmented_labels = augment_training_data(
    'train_image.jpg', 
    [(0.5, 0.5, 0.1, 0.05)], 
    [0]
)
```

### Batch Processing

```python
def augment_batch(images, bounding_boxes_batch, labels_batch):
    """Augment a batch of images and annotations."""
    augmented_images = []
    augmented_bboxes = []
    augmented_labels = []
    
    for image, bboxes, labels in zip(images, bounding_boxes_batch, labels_batch):
        result = pipeline.augment(image, bboxes, labels)
        augmented_images.append(result['image'])
        augmented_bboxes.append(result['bounding_boxes'])
        augmented_labels.append(result['class_labels'])
    
    return augmented_images, augmented_bboxes, augmented_labels
```

## Troubleshooting

### Common Issues

1. **Import Error**: Ensure Albumentations is installed
   ```bash
   pip install albumentations
   ```

2. **Bounding Box Issues**: Ensure boxes are in YOLO format and normalized
   ```python
   # Correct format
   bboxes = [(0.5, 0.5, 0.1, 0.05)]  # (x_center, y_center, width, height)
   
   # Incorrect format
   bboxes = [(100, 100, 50, 25)]  # Pixel coordinates (not normalized)
   ```

3. **Image Format Issues**: Ensure images are in RGB format
   ```python
   # Correct
   image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
   
   # Incorrect
   image = cv2.imread('image.jpg')  # Still in BGR format
   ```

### Debugging

Enable detailed logging to debug issues:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# This will show detailed augmentation logs
result = pipeline.augment(image, bounding_boxes, class_labels)
```

## API Reference

### ShrimpAugmentationPipeline Class

#### Methods

- `__init__(**kwargs)`: Initialize the augmentation pipeline
- `augment(image, bounding_boxes=None, class_labels=None)`: Apply augmentation to image and bounding boxes
- `get_augmentation_summary()`: Get summary of current configuration
- `enable_augmentation(augmentation_type)`: Enable a specific augmentation
- `disable_augmentation(augmentation_type)`: Disable a specific augmentation
- `set_probability(augmentation_type, probability)`: Set probability for a specific augmentation
- `visualize_augmentation(image)`: Visualize augmentation effects

#### Properties

- `image_size`: Target image size
- `normalize`: Whether normalization is enabled
- `mean`: Normalization mean values
- `std`: Normalization standard deviation values
- `config`: Current configuration dictionary

### Utility Functions

- `create_default_augmentation_pipeline()`: Create default pipeline configuration
- `create_minimal_augmentation_pipeline()`: Create minimal pipeline configuration
- `create_aggressive_augmentation_pipeline()`: Create aggressive pipeline configuration

## Conclusion

The ShrimpAugmentationPipeline provides a comprehensive solution for data augmentation in shrimp larvae detection tasks. It combines realistic hatchery environment simulation with robust bounding box handling and seamless integration with modern deep learning frameworks.

For more examples and detailed usage, see the `examples/augmentation_example.py` file in the project repository.