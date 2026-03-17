# Synthetic Dataset Generator Guide

This guide explains how to use the Synthetic Dataset Generator to create additional training images for shrimp detection models by placing shrimp cutouts on background images with realistic variations.

## Overview

The Synthetic Dataset Generator creates realistic training images by combining shrimp cutouts with background images. This is particularly useful for generating additional training data when real shrimp images are limited or when you need to simulate specific conditions like dense shrimp populations.

## Features

- **Realistic Image Generation**: Combines shrimp cutouts with background images
- **Random Transformations**: Applies random scaling, rotation, and positioning
- **Collision Detection**: Prevents excessive overlap between shrimp
- **YOLO Format Labels**: Generates properly formatted bounding box annotations
- **Batch Processing**: Generate hundreds of images automatically
- **Configurable Parameters**: Customize generation settings for different scenarios
- **Dataset YAML Creation**: Generate training configuration files for YOLO models

## Installation Requirements

The generator requires several libraries for image processing and manipulation:

```bash
pip install opencv-python numpy pillow
```

## Quick Start

### Basic Usage

```python
from tools.synthetic_dataset_generator import SyntheticDatasetGenerator

# Create generator
generator = SyntheticDatasetGenerator(
    output_dir="./synthetic_dataset",
    shrimp_cutouts_dir="./assets/shrimp_cutouts",
    backgrounds_dir="./assets/backgrounds"
)

# Load assets
generator.load_shrimp_cutouts()
generator.load_backgrounds()

# Generate dataset
generator.save_synthetic_dataset(num_images=100)
```

### Command Line Usage

```bash
python tools/synthetic_dataset_generator.py \
    --output-dir ./synthetic_dataset \
    --shrimp-cutouts ./assets/shrimp_cutouts \
    --backgrounds ./assets/backgrounds \
    --num-images 100 \
    --min-shrimp 5 \
    --max-shrimp 50 \
    --image-size "1280,720" \
    --create-yaml
```

## Input Assets

### Shrimp Cutouts

Shrimp cutouts should be PNG images with transparency (alpha channel). The transparent areas will be properly handled during blending.

**Requirements:**
- Format: PNG with alpha channel (transparency)
- Background: Transparent (not white or other solid colors)
- Content: Single shrimp per image
- Size: Any reasonable size (will be scaled during generation)

**Example structure:**
```
shrimp_cutouts/
├── shrimp_001.png  # Transparent PNG with single shrimp
├── shrimp_002.png  # Different shrimp pose/size
└── shrimp_003.png  # Another variation
```

### Background Images

Background images should represent the actual environment where shrimp are found (e.g., tray surfaces).

**Requirements:**
- Format: JPG, PNG, BMP, or TIFF
- Content: Tray surface or similar background
- Size: Will be resized to target dimensions

**Example structure:**
```
backgrounds/
├── tray_001.jpg  # Clean tray surface
├── tray_002.jpg  # Tray with some texture
├── tray_003.jpg  # Different lighting condition
└── tray_004.jpg  # Another variation
```

## Configuration Parameters

### Basic Configuration

```python
config = {
    'image_size': (1280, 720),           # Output image dimensions (width, height)
    'min_shrimp_per_image': 5,           # Minimum shrimp per generated image
    'max_shrimp_per_image': 50,          # Maximum shrimp per generated image
    'placement': {
        'min_scale': 0.5,                # Minimum scaling factor (0.5 = 50% size)
        'max_scale': 2.0,                # Maximum scaling factor (2.0 = 200% size)
        'min_rotation': -30.0,           # Minimum rotation in degrees
        'max_rotation': 30.0,            # Maximum rotation in degrees
        'min_overlap': 0.1,              # Minimum allowed overlap (0.0 to 1.0)
        'max_attempts': 100              # Maximum placement attempts per shrimp
    }
}
```

### Advanced Configuration

```python
advanced_config = {
    'image_size': (1920, 1080),          # HD resolution
    'min_shrimp_per_image': 10,          # Dense populations
    'max_shrimp_per_image': 100,         # Very dense populations
    'placement': {
        'min_scale': 0.3,                # Very small shrimp
        'max_scale': 3.0,                # Very large shrimp
        'min_rotation': -45.0,           # Wide rotation range
        'max_rotation': 45.0,
        'min_overlap': 0.05,             # Allow more overlap
        'max_attempts': 200              # More placement attempts
    }
}
```

## Generation Process

### Step-by-Step Process

1. **Asset Loading**: Load shrimp cutouts and background images
2. **Background Selection**: Randomly select a background image
3. **Shrimp Placement**: For each shrimp to be placed:
   - Select random shrimp cutout
   - Apply random transformations (scale, rotation)
   - Find valid position (avoiding excessive overlap)
   - Blend shrimp with background
   - Record bounding box coordinates
4. **File Saving**: Save generated image and corresponding YOLO label file
5. **Statistics**: Track generation metrics and success rates

### Bounding Box Generation

The generator automatically creates YOLO format bounding boxes:

```
class_id x_center y_center width height
```

Where:
- `class_id`: Always 0 for shrimp (can be modified for multi-class)
- `x_center`, `y_center`: Normalized coordinates (0.0 to 1.0)
- `width`, `height`: Normalized dimensions (0.0 to 1.0)

## Output Structure

### Generated Dataset Structure

```
synthetic_dataset/
├── images/                           # Generated synthetic images
│   ├── synthetic_000001.jpg
│   ├── synthetic_000002.jpg
│   └── ...
├── labels/                           # YOLO format label files
│   ├── synthetic_000001.txt
│   ├── synthetic_000002.txt
│   └── ...
├── generation_stats.json             # Generation statistics and config
├── dataset.yaml                      # YOLO dataset configuration (optional)
├── train.txt                         # Training image list (optional)
├── val.txt                           # Validation image list (optional)
└── test.txt                          # Test image list (optional)
```

### Example Label File

```
# synthetic_000001.txt
0 0.452381 0.621528 0.123810 0.041667
0 0.782143 0.347222 0.098810 0.034722
0 0.234524 0.812500 0.083333 0.027778
```

### Example Dataset YAML

```yaml
# dataset.yaml
train: images
val: images
test: images
nc: 1
names: ['shrimp']
```

## Usage Examples

### Basic Generation

```python
from tools.synthetic_dataset_generator import SyntheticDatasetGenerator

# Initialize generator
generator = SyntheticDatasetGenerator(
    output_dir="./my_dataset",
    shrimp_cutouts_dir="./cutouts",
    backgrounds_dir="./backgrounds",
    config={
        'image_size': (1280, 720),
        'min_shrimp_per_image': 5,
        'max_shrimp_per_image': 20
    }
)

# Load assets and generate
generator.load_shrimp_cutouts()
generator.load_backgrounds()
generator.save_synthetic_dataset(num_images=100)
```

### Advanced Generation with YAML

```python
# Generate dataset with training configuration
generator.save_synthetic_dataset(num_images=500)

# Create dataset YAML for training
generator.create_dataset_yaml(train_split=0.7, val_split=0.2)
```

### Configuration-Based Generation

```python
from tools.synthetic_dataset_generator import create_synthetic_generator_from_config

config = {
    'synthetic_generator': {
        'output_dir': './config_dataset',
        'shrimp_cutouts_dir': './cutouts',
        'backgrounds_dir': './backgrounds',
        'generation_config': {
            'image_size': (1920, 1080),
            'min_shrimp_per_image': 15,
            'max_shrimp_per_image': 60
        }
    }
}

generator = create_synthetic_generator_from_config(config)
generator.save_synthetic_dataset(num_images=200)
```

### Convenience Function

```python
from tools.synthetic_dataset_generator import generate_synthetic_dataset

success = generate_synthetic_dataset(
    output_dir="./quick_dataset",
    shrimp_cutouts_dir="./cutouts",
    backgrounds_dir="./backgrounds",
    num_images=50,
    config={'image_size': (1280, 720), 'min_shrimp_per_image': 8, 'max_shrimp_per_image': 25}
)
```

## Best Practices

### Asset Preparation

1. **High-Quality Cutouts**: Use clear, well-defined shrimp images with clean transparency
2. **Variety**: Include different shrimp sizes, orientations, and appearances
3. **Background Diversity**: Use various background textures and lighting conditions
4. **Resolution**: Ensure assets are high enough resolution for your target output size

### Generation Settings

1. **Realistic Density**: Match shrimp density to your actual use case
2. **Appropriate Scaling**: Use scale ranges that reflect real shrimp sizes in your images
3. **Rotation Range**: Set rotation limits based on how shrimp typically appear
4. **Overlap Control**: Adjust overlap settings based on how much shrimp overlap is acceptable

### Quality Control

1. **Visual Inspection**: Review generated images for realism
2. **Label Verification**: Check bounding boxes are correctly placed
3. **Dataset Balance**: Ensure good distribution of shrimp counts
4. **File Integrity**: Verify all generated files are complete and valid

## Troubleshooting

### Common Issues

**No Images Generated:**
- Check that shrimp cutouts and backgrounds directories exist and contain files
- Verify file formats are supported (PNG for cutouts, common formats for backgrounds)
- Check write permissions for output directory

**Poor Image Quality:**
- Ensure shrimp cutouts have clean transparency (no white edges)
- Use high-resolution background images
- Adjust scaling to avoid pixelation

**Placement Failures:**
- Reduce `max_shrimp_per_image` if too many placement attempts fail
- Increase `max_attempts` for more placement tries
- Adjust `min_overlap` to allow more overlap if needed

**Memory Issues:**
- Reduce `image_size` for lower memory usage
- Process images in smaller batches
- Close other applications to free memory

### Performance Optimization

1. **Batch Processing**: Generate images in batches rather than one at a time
2. **Memory Management**: Use appropriate image sizes for your system's RAM
3. **Asset Optimization**: Pre-resize large assets to reasonable dimensions
4. **Parallel Processing**: Consider processing multiple images simultaneously (not implemented yet)

## Integration with Training

### Using Generated Data

1. **Combine with Real Data**: Mix synthetic and real images in your training set
2. **Data Augmentation**: Use generated images as additional training samples
3. **Edge Cases**: Generate specific scenarios that are hard to capture in real life
4. **Validation**: Test model performance on synthetic data to check for overfitting

### Training Configuration

```python
# Add to your existing dataset.yaml or create new one
train: ./synthetic_dataset/images
val: ./synthetic_dataset/images
nc: 1
names: ['shrimp']

# Or combine with real data
train: [./real_data/images, ./synthetic_dataset/images]
val: [./real_data/images, ./synthetic_dataset/images]
```

## Advanced Features

### Custom Transformations

You can extend the generator to add custom transformations:

```python
# Example: Add color jittering
def apply_color_jitter(image, jitter_factor=0.1):
    # Implementation for color adjustments
    pass
```

### Multi-Class Support

Modify the generator for multiple classes:

```python
# In generate_image method, use different class IDs
class_id = random.randint(0, num_classes - 1)
```

### Custom Placement Algorithms

Implement custom placement strategies:

```python
def custom_placement_strategy(self, shrimp_mask, placed_boxes, background_shape):
    # Custom logic for shrimp placement
    pass
```

## Statistics and Monitoring

### Generation Statistics

The generator tracks various metrics:

- Total images generated
- Total shrimp placed
- Failed placement attempts
- Average shrimp per image
- Asset loading success rates

### Statistics File

```json
{
  "generation_config": {
    "target_images": 100,
    "image_size": [1280, 720],
    "min_shrimp_per_image": 5,
    "max_shrimp_per_image": 50,
    "placement_config": {
      "min_scale": 0.5,
      "max_scale": 2.0,
      "min_rotation": -30.0,
      "max_rotation": 30.0,
      "min_overlap": 0.1
    }
  },
  "generation_results": {
    "successful_images": 100,
    "failed_images": 0,
    "total_shrimp_placed": 3245,
    "failed_placements": 156,
    "average_shrimp_per_image": 32.45
  },
  "assets_loaded": {
    "shrimp_cutouts": 15,
    "background_images": 8
  }
}
```

## Conclusion

The Synthetic Dataset Generator provides a powerful tool for creating additional training data for shrimp detection models. By following best practices and carefully configuring the generation parameters, you can create realistic synthetic images that improve your model's performance and generalization capabilities.

For additional help or to report issues, refer to the main project documentation or contact the development team.