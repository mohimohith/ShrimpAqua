# Shrimp Augmentation Pipeline Guide

This guide provides comprehensive documentation for the ShrimpAugmentationPipeline, a specialized data augmentation system designed for shrimp larvae detection training.

## Overview

The ShrimpAugmentationPipeline is designed specifically for augmenting shrimp larvae images to improve model robustness. It addresses the unique challenges of shrimp detection:

- **Small and semi-transparent shrimp**: Require careful augmentation to maintain visibility
- **Environmental variations**: Must simulate real hatchery conditions
- **Bounding box preservation**: Critical for accurate object detection training

## Features

### Core Augmentations

1. **Brightness/Contrast Adjustment**
   - Simulates varying lighting conditions in hatcheries
   - Configurable brightness and contrast limits
   - Applied with full probability when enabled

2. **Gaussian Blur**
   - Simulates camera focus variations and water clarity changes
   - Configurable blur kernel size and probability
   - Preserves object shapes while adding realism

3. **Image Noise**
   - Adds realistic sensor noise and water particle effects
   - Configurable noise intensity and probability
   - Maintains shrimp visibility

4. **Rotation (-10° to +10°)**
   - Simulates slight camera movements and tank positioning
   - Configurable rotation limits and probability
   - Bounding boxes automatically adjusted

5. **Horizontal Flip**
   - Data augmentation by mirroring images
   - Configurable probability
   - Bounding boxes correctly mirrored

6. **Perspective Distortion**
   - Simulates viewing angle variations
   - Configurable distortion scale and probability
   - Maintains object proportions

### Advanced Features

- **Bounding Box Validation**: Ensures all bounding boxes remain within image boundaries
- **YOLO Format Support**: Native support for YOLO bounding box format
- **Configuration Management**: Enable/disable augmentations dynamically
- **Comprehensive Logging**: Detailed logging for debugging and monitoring
- **Factory Functions**: Pre-configured pipelines for different use cases

## Installation

The augmentation pipeline requires the following dependencies:

```bash
pip install albumentations numpy opencv-python
```

## Basic Usage

### Creating a Pipeline

```python
from dataset.shrimp_augmentation import ShrimpAugmentationPipeline

# Create pipeline with default settings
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
    std=(0.229, 0.224, 0.225)
)
```

### Applying Augmentation

```python
import numpy as np

# Your input image (numpy array in RGB format)
image = np.array(your_image)  # Shape: (H, W, 3)

# Bounding boxes in YOLO format: (x_center, y_center, width, height) - normalized
bounding_boxes = [
    (0.5, 0.5, 0.1, 0.05),  # Example bounding box
    (0.3, 0.7, 0.08, 0.04)
]

# Class labels (optional, defaults to 0)
class_labels = [0, 0]

# Apply augmentation
result = pipeline.augment(image, bounding_boxes, class_labels)

# Access results
augmented_image = result['image']
augmented_bboxes = result['bounding_boxes']
augmented_labels = result['class_labels']
```

### Loading from File

```python
# You can also load images directly from file paths
result = pipeline.augment('path/to/your/image.jpg', bounding_boxes, class_labels)
```

## Configuration Options

### Augmentation Control

Each augmentation can be individually enabled or disabled:

```python
# Disable specific augmentations
pipeline = ShrimpAugmentationPipeline(
    enable_brightness_contrast=True,
    enable_gaussian_blur=False,  # Disabled
    enable_noise=False,          # Disabled
    enable_rotation=True,
    enable_horizontal_flip=True,
    enable_perspective=False     # Disabled
)
```

### Dynamic Configuration

Enable/disable augmentations at runtime:

```python
# Enable an augmentation
pipeline.enable_augmentation('gaussian_blur')

# Disable an augmentation
pipeline.disable_augmentation('rotation')

# Set probability for an augmentation
pipeline.set_probability('noise', 0.7)  # 70% probability
```

### Configuration Summary

Get current configuration status:

```python
summary = pipeline.get_augmentation_summary()
print("Enabled augmentations:", summary['enabled_augmentations'])
print("Disabled augmentations:", summary['disabled_augmentations'])
print("Image size:", summary['image_size'])
```

## Factory Functions

### Default Pipeline

Creates a pipeline with all augmentations enabled for comprehensive training:

```python
from dataset.shrimp_augmentation import create_default_augmentation_pipeline

pipeline = create_default_augmentation_pipeline(
    image_size=(640, 640),
    enable_all=True
)
```

### Minimal Pipeline

Creates a conservative pipeline for testing or when minimal augmentation is desired:

```python
from dataset.shrimp_augmentation import create_minimal_augmentation_pipeline

pipeline = create_minimal_augmentation_pipeline(image_size=(640, 640))
```

### Aggressive Pipeline

Creates a pipeline with maximum augmentation for maximum model robustness:

```python
from dataset.shrimp_augmentation import create_aggressive_augmentation_pipeline

pipeline = create_aggressive_augmentation_pipeline(image_size=(640, 640))
```

## Bounding Box Handling

### YOLO Format Support

The pipeline natively supports YOLO bounding box format:

- **Format**: `(x_center, y_center, width, height)`
- **Normalization**: All values are normalized to [0, 1] range
- **Validation**: Automatic validation and clipping to image boundaries

### Bounding Box Validation

The pipeline automatically validates and clips bounding boxes:

```python
# Example of bounding box validation
original_bbox = (0.5, 0.5, 0.2, 0.1)  # Valid bbox
result = pipeline.augment(image, [original_bbox])

# After augmentation, bbox is automatically validated
validated_bbox = result['bounding_boxes'][0]
```

### Validation Rules

1. **Coordinate Clipping**: Ensures all coordinates are within [0, 1] range
2. **Boundary Adjustment**: Adjusts bounding box center if it would extend beyond image boundaries
3. **Size Recalculation**: Recalculates width/height to ensure they fit within image
4. **Invalid Box Removal**: Removes bounding boxes with zero or negative dimensions

## Advanced Usage

### Custom Augmentation Pipeline

Create a completely custom pipeline by modifying the internal transform:

```python
import albumentations as A

# Create base pipeline
pipeline = ShrimpAugmentationPipeline(image_size=(640, 640))

# Access the underlying albumentations transform
transform = pipeline.transform

# You can inspect the current pipeline
print(transform)
```

### Visualization

Visualize augmentation effects:

```python
# Visualize augmentation effects
viz_result = pipeline.visualize_augmentation(image)

original_image = viz_result['original_image']
augmented_image = viz_result['augmented_image']
bboxes_before = viz_result['bounding_boxes_before']
bboxes_after = viz_result['bounding_boxes_after']
```

### Integration with Training Loops

```python
def augment_batch(images, bounding_boxes_batch, class_labels_batch, pipeline):
    """Apply augmentation to a batch of images."""
    augmented_batch = []
    
    for image, bboxes, labels in zip(images, bounding_boxes_batch, class_labels_batch):
        result = pipeline.augment(image, bboxes, labels)
        augmented_batch.append({
            'image': result['image'],
            'bounding_boxes': result['bounding_boxes'],
            'class_labels': result['class_labels']
        })
    
    return augmented_batch

# Usage in training loop
for batch in dataloader:
    images = batch['images']
    bounding_boxes = batch['bounding_boxes']
    class_labels = batch['class_labels']
    
    # Apply augmentation only during training
    if training_mode:
        augmented_batch = augment_batch(images, bounding_boxes, class_labels, pipeline)
        # Use augmented_batch for training
```

## Best Practices

### Training Configuration

1. **Enable All Augmentations**: For maximum robustness, enable all augmentations during training
2. **Adjust Probabilities**: Higher probabilities for more diverse training data
3. **Use Appropriate Image Size**: Match your model's input size requirements

### Validation Configuration

1. **Disable Augmentations**: During validation, typically disable augmentations
2. **Use Minimal Pipeline**: If some augmentation is needed, use the minimal pipeline
3. **Consistent Preprocessing**: Ensure validation preprocessing matches training

### Performance Optimization

1. **Batch Processing**: Apply augmentation to batches when possible
2. **Pre-compute Transforms**: Create pipeline once and reuse
3. **Memory Management**: Be mindful of memory usage with large images

## Error Handling

### Common Issues

1. **Import Errors**: Ensure albumentations is installed
2. **Image Format**: Images must be in RGB format (not BGR)
3. **Bounding Box Format**: Must be in YOLO format with normalized coordinates
4. **File Paths**: When loading from files, ensure paths are valid

### Error Messages

The pipeline provides detailed error messages for debugging:

```python
try:
    result = pipeline.augment(image, bounding_boxes, class_labels)
except ValueError as e:
    print(f"Augmentation failed: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

## Integration with Existing Systems

### PyTorch Integration

```python
import torch
from torch.utils.data import Dataset

class ShrimpDataset(Dataset):
    def __init__(self, images, bounding_boxes, class_labels, augmentation_pipeline=None):
        self.images = images
        self.bounding_boxes = bounding_boxes
        self.class_labels = class_labels
        self.augmentation_pipeline = augmentation_pipeline
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        bboxes = self.bounding_boxes[idx]
        labels = self.class_labels[idx]
        
        # Apply augmentation if pipeline is provided
        if self.augmentation_pipeline:
            result = self.augmentation_pipeline.augment(image, bboxes, labels)
            image = result['image']
            bboxes = result['bounding_boxes']
            labels = result['class_labels']
        
        # Convert to tensor if needed
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        
        return {
            'image': image,
            'bounding_boxes': bboxes,
            'class_labels': labels
        }
```

### TensorFlow/Keras Integration

```python
import tensorflow as tf

def create_augmentation_layer(pipeline):
    """Create a TensorFlow layer for shrimp augmentation."""
    def augment_function(images, bounding_boxes, class_labels):
        # Convert tensors to numpy for augmentation
        images_np = images.numpy()
        bboxes_np = bounding_boxes.numpy()
        labels_np = class_labels.numpy()
        
        augmented_images = []
        augmented_bboxes = []
        augmented_labels = []
        
        for img, bboxes, labels in zip(images_np, bboxes_np, labels_np):
            result = pipeline.augment(img, bboxes, labels)
            augmented_images.append(result['image'])
            augmented_bboxes.append(result['bounding_boxes'])
            augmented_labels.append(result['class_labels'])
        
        return tf.convert_to_tensor(augmented_images), tf.convert_to_tensor(augmented_bboxes), tf.convert_to_tensor(augmented_labels)
    
    return augment_function
```

## Monitoring and Logging

### Logging Configuration

The pipeline provides comprehensive logging for monitoring:

```python
import logging

# Configure logging level
logging.basicConfig(level=logging.INFO)

# Pipeline initialization logs configuration
pipeline = ShrimpAugmentationPipeline(...)
# Output: "ShrimpAugmentationPipeline initialized with configuration: ..."

# Augmentation application logs results
result = pipeline.augment(image, bounding_boxes, class_labels)
# Output: "Augmentation applied: 5 -> 5 bounding boxes"
```

### Performance Monitoring

Monitor augmentation performance:

```python
import time

start_time = time.time()
result = pipeline.augment(image, bounding_boxes, class_labels)
end_time = time.time()

print(f"Augmentation took {end_time - start_time:.3f} seconds")
```

## Troubleshooting

### Common Problems and Solutions

1. **Bounding boxes disappear after augmentation**
   - Check that bounding boxes are in correct YOLO format
   - Verify coordinates are normalized to [0, 1] range
   - Ensure bounding boxes are valid (positive width/height)

2. **Augmentation seems too aggressive**
   - Reduce augmentation probabilities
   - Use minimal pipeline for conservative augmentation
   - Adjust individual augmentation parameters

3. **Performance is slow**
   - Use smaller image sizes for faster processing
   - Disable unnecessary augmentations
   - Process images in batches

4. **Import errors**
   - Ensure albumentations is installed: `pip install albumentations`
   - Check numpy and opencv-python versions
   - Verify Python version compatibility

### Getting Help

If you encounter issues:

1. Check the logging output for detailed error messages
2. Verify your input data format matches requirements
3. Test with the provided example script
4. Review the factory function configurations for reference

## Conclusion

The ShrimpAugmentationPipeline provides a comprehensive solution for augmenting shrimp larvae images while maintaining bounding box accuracy. By following this guide, you can effectively integrate augmentation into your training pipeline and improve model robustness for shrimp detection tasks.

For additional examples and advanced usage, refer to the `examples/shrimp_augmentation_example.py` file in the repository.