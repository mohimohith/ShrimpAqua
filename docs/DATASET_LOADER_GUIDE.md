# Dataset Loader - Documentation

This guide provides comprehensive documentation for the ShrimpDatasetLoader, which handles loading YOLO format datasets for training shrimp larvae detection models. It provides PyTorch Dataset compatibility, comprehensive error handling, and flexible configuration options.

## Overview

The ShrimpDatasetLoader is designed to load YOLO format datasets for training and validation of shrimp detection models. It handles image loading, label parsing, data validation, and provides comprehensive statistics for dataset analysis.

## Table of Contents

1. [Dataset Structure](#dataset-structure)
2. [Basic Usage](#basic-usage)
3. [Configuration Options](#configuration-options)
4. [Label Format](#label-format)
5. [Error Handling](#error-handling)
6. [PyTorch Integration](#pytorch-integration)
7. [Dataset Statistics](#dataset-statistics)
8. [Advanced Features](#advanced-features)
9. [API Reference](#api-reference)
10. [Best Practices](#best-practices)
11. [Troubleshooting](#troubleshooting)

## Dataset Structure

### Required Directory Structure

The dataset loader expects the following directory structure:

```
dataset_root/
├── images/
│   ├── train/
│   │   ├── image_0001.jpg
│   │   ├── image_0002.jpg
│   │   └── ...
│   └── val/
│       ├── image_0001.jpg
│       ├── image_0002.jpg
│       └── ...
├── labels/
│   ├── train/
│   │   ├── image_0001.txt
│   │   ├── image_0002.txt
│   │   └── ...
│   └── val/
│       ├── image_0001.txt
│       ├── image_0002.txt
│       └── ...
└── class_names.txt (optional)
```

### Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- TIFF (.tiff)

### Class Names File

Optional `class_names.txt` file for mapping class IDs to names:

```
0 shrimp_larvae
1 shrimp_adult
2 shrimp_egg
3 debris
4 bubble
```

## Basic Usage

### Simple Dataset Loading

```python
from dataset.dataset_loader import ShrimpDatasetLoader

# Load training dataset
train_dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    split="train",
    image_size=(640, 640)
)

# Load validation dataset
val_dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    split="val",
    image_size=(640, 640)
)

print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
```

### Using with PyTorch DataLoader

```python
from torch.utils.data import DataLoader
from dataset.dataset_loader import load_training_dataset, load_validation_dataset

# Load training dataset with DataLoader
train_loader = load_training_dataset(
    dataset_root="path/to/dataset",
    image_size=(640, 640),
    augment=True,
    batch_size=16,
    shuffle=True
)

# Load validation dataset with DataLoader
val_loader = load_validation_dataset(
    dataset_root="path/to/dataset",
    image_size=(640, 640),
    augment=False,
    batch_size=16,
    shuffle=False
)

# Iterate through batches
for batch in train_loader:
    images = batch['images']  # Shape: (batch_size, 3, H, W)
    boxes = batch['boxes']    # List of tensors with variable length
    labels = batch['labels']  # List of tensors with variable length
    # Process batch...
```

### Accessing Individual Samples

```python
# Get a single sample
sample = train_dataset[0]

# Access sample components
image = sample['image']           # Tensor: (3, H, W)
boxes = sample['boxes']           # Tensor: (N, 4) - YOLO format
labels = sample['labels']         # Tensor: (N,) - class IDs
image_path = sample['image_path'] # String: path to image file
original_size = sample['original_size']  # Tuple: (width, height)
```

## Configuration Options

### ShrimpDatasetLoader Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset_root` | str/Path | Required | Root directory of the dataset |
| `split` | str/DatasetSplit | 'train' | Dataset split ('train' or 'val') |
| `image_size` | tuple | (640, 640) | Target image size for resizing |
| `augment` | bool | False | Whether to apply data augmentation |
| `confidence_threshold` | float | 0.0 | Minimum confidence for label inclusion |
| `max_objects` | int | 1000 | Maximum number of objects per image |
| `skip_invalid` | bool | True | Whether to skip invalid annotations |
| `return_original_size` | bool | False | Whether to return original image size |

### Data Augmentation Options

When `augment=True`, the following transformations are applied:

- **Color Jitter**: Random brightness, contrast, saturation, and hue changes
- **Random Flips**: Horizontal and vertical flipping with 50% probability
- **Random Rotation**: Rotation up to 10 degrees
- **Image Normalization**: Standard ImageNet normalization

### DataLoader Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `batch_size` | int | 16 | Number of samples per batch |
| `shuffle` | bool | True | Whether to shuffle samples |
| `num_workers` | int | 4 | Number of worker processes |
| `pin_memory` | bool | True | Whether to use pinned memory |

## Label Format

### YOLO Format Specification

Labels are stored in text files with one object per line:

```
class_id x_center y_center width height
```

Where:
- `class_id`: Integer class identifier (0 to 1000)
- `x_center`: Normalized x-coordinate of bounding box center (0.0 to 1.0)
- `y_center`: Normalized y-coordinate of bounding box center (0.0 to 1.0)
- `width`: Normalized width of bounding box (0.0 to 1.0)
- `height`: Normalized height of bounding box (0.0 to 1.0)

### Example Label File

```
0 0.500000 0.500000 0.200000 0.200000
1 0.250000 0.750000 0.100000 0.100000
3 0.800000 0.300000 0.150000 0.150000
```

### Label Validation

The loader validates each label line:

- **Format**: Exactly 5 space-separated values
- **Class ID**: Integer between 0 and 1000
- **Coordinates**: Values between 0.0 and 1.0
- **Dimensions**: Width and height between 0.0 and 1.0

Invalid labels are logged and skipped based on the `skip_invalid` parameter.

## Error Handling

### Missing Files

```python
# Handle missing label files
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    skip_invalid=True  # Skip images without labels
)

# Or include images without labels
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    skip_invalid=False  # Include images, empty labels
)
```

### Corrupt Labels

```python
# Log warnings for corrupt labels but continue
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    skip_invalid=True  # Skip corrupt labels
)

# Or include corrupt labels (not recommended)
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    skip_invalid=False
)
```

### Missing Directories

```python
try:
    dataset = ShrimpDatasetLoader(
        dataset_root="path/to/dataset",
        split="train"
    )
except FileNotFoundError as e:
    print(f"Dataset directory not found: {e}")
    # Handle missing directories
```

### Invalid Images

```python
# Images that fail to load return empty tensors
sample = dataset[0]
if sample['image'].sum() == 0:  # Check if image is empty
    print("Image failed to load")
```

## PyTorch Integration

### Custom Collate Function

The loader provides a custom collate function to handle variable numbers of objects:

```python
from dataset.dataset_loader import collate_fn

# Use custom collate function
dataloader = DataLoader(
    dataset,
    batch_size=8,
    collate_fn=collate_fn
)

# Batch structure:
# {
#     'images': tensor of shape (batch_size, 3, H, W),
#     'boxes': list of tensors with variable length,
#     'labels': list of tensors with variable length,
#     'image_paths': list of image paths,
#     'original_sizes': list of original image sizes,
#     'splits': list of split names
# }
```

### Batch Processing Example

```python
for batch in dataloader:
    images = batch['images']  # (B, 3, H, W)
    boxes_list = batch['boxes']  # List of (N_i, 4) tensors
    labels_list = batch['labels']  # List of (N_i,) tensors
    
    # Process each sample in the batch
    for i in range(len(images)):
        image = images[i]  # (3, H, W)
        boxes = boxes_list[i]  # (N_i, 4)
        labels = labels_list[i]  # (N_i,)
        
        # Your processing logic here
        pass
```

### Training Loop Integration

```python
import torch
import torch.nn as nn

model = YourDetectionModel()
optimizer = torch.optim.Adam(model.parameters())
criterion = YourDetectionLoss()

for epoch in range(num_epochs):
    for batch in train_loader:
        images = batch['images']
        boxes = batch['boxes']
        labels = batch['labels']
        
        # Forward pass
        outputs = model(images)
        
        # Compute loss (you'll need to adapt this to your model)
        loss = criterion(outputs, boxes, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## Dataset Statistics

### Getting Statistics

```python
# Get comprehensive statistics
stats = train_dataset.get_statistics()

print(f"Total images: {stats['total_images']}")
print(f"Valid images: {stats['valid_images']}")
print(f"Invalid images: {stats['invalid_images']}")
print(f"Total labels: {stats['total_labels']}")
print(f"Valid labels: {stats['valid_labels']}")
print(f"Invalid labels: {stats['invalid_labels']}")
print(f"Skipped files: {stats['skipped_files']}")

# Class distribution
print("Class distribution:")
for class_id, count in stats['class_distribution'].items():
    print(f"  Class {class_id}: {count}")
```

### Saving Statistics

```python
# Save statistics to JSON file
train_dataset.save_statistics("train_statistics.json")

# Load statistics
import json
with open("train_statistics.json", 'r') as f:
    saved_stats = json.load(f)
```

### Class Names

```python
# Get class names mapping
class_names = train_dataset.get_class_names()

print("Available classes:")
for class_id, class_name in class_names.items():
    print(f"  {class_id}: {class_name}")
```

## Advanced Features

### Dataset Filtering

```python
# Filter dataset by class IDs
filtered_dataset = train_dataset.filter_by_class([0, 1])  # shrimp_larvae and shrimp_adult

print(f"Original dataset: {len(train_dataset)} images")
print(f"Filtered dataset: {len(filtered_dataset)} images")

# Get filtered statistics
filtered_stats = filtered_dataset.get_statistics()
print("Filtered class distribution:")
for class_id, count in filtered_stats['class_distribution'].items():
    print(f"  Class {class_id}: {count}")
```

### Dataset Validation

```python
from dataset.dataset_loader import validate_dataset_structure

# Validate dataset structure
validation_results = validate_dataset_structure("path/to/dataset")

print(f"Structure valid: {validation_results['structure_valid']}")
print(f"Total images: {validation_results['image_count']}")
print(f"Total labels: {validation_results['label_count']}")
print(f"Missing labels: {len(validation_results['missing_labels'])}")
print(f"Corrupt labels: {len(validation_results['corrupt_labels'])}")

if validation_results['errors']:
    print("Errors found:")
    for error in validation_results['errors']:
        print(f"  {error}")
```

### Configuration Integration

```python
from dataset.dataset_loader import create_dataset_from_config

# Create configuration
config = {
    'dataset': {
        'root': 'path/to/dataset',
        'image_size': [640, 640],
        'augment': True,
        'batch_size': 16,
        'shuffle': True,
        'num_workers': 4
    }
}

# Create datasets from configuration
train_loader, val_loader = create_dataset_from_config(config)

print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")
```

### Custom Transformations

```python
from torchvision import transforms

# Create custom transformations
custom_transform = transforms.Compose([
    transforms.Resize((416, 416)),  # Different size
    transforms.RandomHorizontalFlip(p=0.3),  # Different flip probability
    transforms.ColorJitter(brightness=0.3, contrast=0.3),  # Different augmentation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Custom normalization
])

# Apply custom transform (you'd need to modify the loader or create a subclass)
```

## API Reference

### ShrimpDatasetLoader Class

#### Constructor

```python
ShrimpDatasetLoader(
    dataset_root: Union[str, Path],
    split: Union[str, DatasetSplit] = DatasetSplit.TRAIN,
    image_size: Tuple[int, int] = (640, 640),
    augment: bool = False,
    confidence_threshold: float = 0.0,
    max_objects: int = 1000,
    skip_invalid: bool = True,
    return_original_size: bool = False
)
```

#### Methods

##### `__len__() -> int`
Return the number of valid images in the dataset.

##### `__getitem__(idx: int) -> Dict[str, Any]`
Get a single sample from the dataset.

Returns:
- `'image'`: Image tensor of shape (3, H, W)
- `'boxes'`: Bounding boxes tensor of shape (N, 4) in YOLO format
- `'labels'`: Class labels tensor of shape (N,)
- `'confidences'`: Confidence scores tensor of shape (N,)
- `'image_path'`: Path to the image file
- `'original_size'`: Original image size as (width, height)
- `'split'`: Dataset split name

##### `get_statistics() -> Dict[str, Any]`
Get comprehensive dataset statistics.

##### `filter_by_class(class_ids: List[int]) -> ShrimpDatasetLoader`
Create a filtered dataset containing only specified classes.

##### `get_class_names() -> Dict[int, str]`
Get class names mapping.

##### `save_statistics(output_path: Union[str, Path]) -> None`
Save dataset statistics to JSON file.

##### `parse_label_file(label_path: Union[str, Path]) -> Optional[List[Dict[str, Any]]]`
Parse a single YOLO format label file.

### Convenience Functions

#### `load_training_dataset(...) -> DataLoader`
Load training dataset with PyTorch DataLoader.

#### `load_validation_dataset(...) -> DataLoader`
Load validation dataset with PyTorch DataLoader.

#### `create_dataset_from_config(config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader]`
Create training and validation datasets from configuration.

#### `validate_dataset_structure(dataset_root: Union[str, Path]) -> Dict[str, Any]`
Validate dataset directory structure and content.

#### `collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]`
Custom collate function for handling variable number of objects per image.

## Best Practices

### 1. Dataset Organization

```python
# Recommended directory structure
dataset_root/
├── images/
│   ├── train/     # 70-80% of images
│   └── val/       # 20-30% of images
├── labels/
│   ├── train/     # Corresponding labels
│   └── val/       # Corresponding labels
└── class_names.txt  # Optional class mapping
```

### 2. Label Quality

```python
# Ensure label quality
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    skip_invalid=True,  # Skip invalid labels
    confidence_threshold=0.0  # Include all valid labels
)

# Validate dataset structure first
validation = validate_dataset_structure("path/to/dataset")
if not validation['structure_valid']:
    print("Fix dataset structure issues before training")
```

### 3. Data Augmentation

```python
# Use augmentation for training, not validation
train_dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    split="train",
    augment=True,  # Enable augmentation
    image_size=(640, 640)
)

val_dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    split="val",
    augment=False,  # Disable augmentation
    image_size=(640, 640)
)
```

### 4. Batch Size and Workers

```python
# Optimize for your system
train_loader = load_training_dataset(
    dataset_root="path/to/dataset",
    batch_size=16,        # Adjust based on GPU memory
    num_workers=4,        # Adjust based on CPU cores
    pin_memory=True       # Use pinned memory for faster transfers
)
```

### 5. Error Handling

```python
# Robust dataset loading
try:
    dataset = ShrimpDatasetLoader(
        dataset_root="path/to/dataset",
        split="train"
    )
    
    # Check dataset quality
    stats = dataset.get_statistics()
    if stats['valid_images'] < 100:
        print("Warning: Low number of valid images")
    
    if stats['valid_labels'] == 0:
        print("Error: No valid labels found")
        
except FileNotFoundError as e:
    print(f"Dataset not found: {e}")
except Exception as e:
    print(f"Dataset loading failed: {e}")
```

### 6. Memory Management

```python
# Use appropriate image sizes
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    image_size=(640, 640),  # Balance quality and memory
    max_objects=1000       # Limit memory usage
)

# Monitor memory usage during training
import torch
print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
```

## Troubleshooting

### Common Issues

#### 1. "No such file or directory" Error

```python
# Problem: Dataset directory not found
try:
    dataset = ShrimpDatasetLoader(dataset_root="wrong/path")
except FileNotFoundError:
    print("Check dataset path and directory structure")

# Solution: Verify path and structure
import os
print(f"Dataset exists: {os.path.exists('path/to/dataset')}")
print(f"Images dir exists: {os.path.exists('path/to/dataset/images')}")
print(f"Labels dir exists: {os.path.exists('path/to/dataset/labels')}")
```

#### 2. "IndexError: list index out of range"

```python
# Problem: Empty dataset
dataset = ShrimpDatasetLoader(dataset_root="path/to/dataset")
print(f"Dataset length: {len(dataset)}")

if len(dataset) == 0:
    print("No valid images found. Check:")
    print("- Image file formats")
    print("- Label file existence")
    print("- Label file format")
```

#### 3. "RuntimeError: invalid argument"

```python
# Problem: Invalid label format
# Check label files for formatting issues
import os
label_files = os.listdir("path/to/dataset/labels/train")
for label_file in label_files[:5]:  # Check first 5 files
    with open(f"path/to/dataset/labels/train/{label_file}", 'r') as f:
        lines = f.readlines()
    print(f"{label_file}: {len(lines)} lines")
    for line in lines[:2]:  # Show first 2 lines
        print(f"  {line.strip()}")
```

#### 4. High Memory Usage

```python
# Problem: Out of memory
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    image_size=(1280, 720),  # Too large
    batch_size=32           # Too large
)

# Solution: Reduce image size and batch size
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    image_size=(640, 640),  # Smaller size
    batch_size=8           # Smaller batch
)
```

#### 5. Slow Loading

```python
# Problem: Slow dataset loading
loader = load_training_dataset(
    dataset_root="path/to/dataset",
    num_workers=0  # Single-threaded
)

# Solution: Use multiple workers
loader = load_training_dataset(
    dataset_root="path/to/dataset",
    num_workers=4  # Multi-threaded
)
```

### Debug Mode

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Enable debug logging to see detailed processing information
dataset = ShrimpDatasetLoader(
    dataset_root="path/to/dataset",
    split="train"
)
```

### Validation Script

```python
def validate_dataset_completely(dataset_root):
    """Complete dataset validation script."""
    
    # 1. Check structure
    validation = validate_dataset_structure(dataset_root)
    print(f"Structure valid: {validation['structure_valid']}")
    
    # 2. Load dataset
    try:
        dataset = ShrimpDatasetLoader(dataset_root=dataset_root, split='train')
        print(f"Dataset loaded: {len(dataset)} images")
        
        # 3. Check statistics
        stats = dataset.get_statistics()
        print(f"Valid images: {stats['valid_images']}")
        print(f"Valid labels: {stats['valid_labels']}")
        
        # 4. Test sample loading
        sample = dataset[0]
        print(f"Sample loaded successfully")
        print(f"Image shape: {sample['image'].shape}")
        print(f"Boxes shape: {sample['boxes'].shape}")
        
        return True
        
    except Exception as e:
        print(f"Dataset validation failed: {e}")
        return False

# Run validation
validate_dataset_completely("path/to/dataset")
```

## Conclusion

The ShrimpDatasetLoader provides a comprehensive solution for loading YOLO format datasets for shrimp detection model training. It offers:

**Key Features:**
- **PyTorch Integration**: Full compatibility with PyTorch Dataset and DataLoader
- **YOLO Format Support**: Native support for YOLO label format
- **Error Handling**: Comprehensive handling of missing/corrupt files
- **Flexible Configuration**: Extensive configuration options for different use cases
- **Statistics**: Detailed dataset analysis and validation
- **Batch Loading**: Efficient batch processing with custom collate function

**Performance Characteristics:**
- **Memory Efficient**: Handles large datasets with configurable limits
- **Multi-threaded**: Supports parallel loading with multiple workers
- **Flexible**: Adaptable to different image sizes and batch configurations
- **Robust**: Handles various error scenarios gracefully

**Integration Options:**
- **Direct Usage**: Simple dataset loading and sample access
- **DataLoader Integration**: Full PyTorch DataLoader compatibility
- **Configuration System**: Integration with system configuration
- **Validation Tools**: Comprehensive dataset validation and statistics

For more examples and detailed usage, see the `examples/dataset_loader_example.py` file in the project repository.