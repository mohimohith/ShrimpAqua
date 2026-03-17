# Dataset Validation Guide

This guide explains how to use the Dataset Validator to ensure dataset quality before training shrimp detection models. The validator checks for common issues that can affect training quality and model performance.

## Overview

The Dataset Validator provides comprehensive validation for shrimp detection datasets, checking for:

- **Missing label files**: Images without corresponding label files
- **Empty labels**: Label files with no annotations
- **Invalid bounding boxes**: Malformed or out-of-range bounding box coordinates
- **Corrupted images**: Images that cannot be read or are damaged
- **Duplicate images**: Identical images with different filenames
- **Bounding box bounds**: Boxes that extend outside image boundaries
- **Malformed labels**: Label files with incorrect format or syntax

## Installation Requirements

The validator requires several libraries for image processing and validation:

```bash
pip install opencv-python pillow numpy
```

## Quick Start

### Basic Validation

```python
from tools.dataset_validator import DatasetValidator

# Create validator
validator = DatasetValidator(
    images_dir="./data/images",
    labels_dir="./data/labels",
    image_size=(1280, 720)  # Optional: specify expected image size
)

# Validate dataset
results = validator.validate_dataset()

# Print summary
validator.print_validation_summary()
```

### Command Line Usage

```bash
python tools/dataset_validator.py \
    --images-dir ./data/images \
    --labels-dir ./data/labels \
    --image-size "1280,720" \
    --save-report validation_report.json
```

### Convenience Function

```python
from tools.dataset_validator import validate_dataset

results = validate_dataset(
    images_dir="./data/images",
    labels_dir="./data/labels",
    image_size=(1280, 720),
    auto_fix=True,
    save_report="./validation_report.json"
)
```

## Validation Checks

### 1. Missing Label Files

**Issue**: Images without corresponding label files in YOLO format.

**Detection**: Checks for each image file if a corresponding `.txt` file exists.

**Example**:
```
images/
├── shrimp_001.jpg  # Has corresponding label
├── shrimp_002.jpg  # Missing label file ❌
└── shrimp_003.jpg  # Has corresponding label

labels/
├── shrimp_001.txt  # Corresponds to shrimp_001.jpg
└── shrimp_003.txt  # Corresponds to shrimp_003.jpg
```

**Impact**: Training will fail or skip images without labels.

### 2. Empty Label Files

**Issue**: Label files that exist but contain no annotations.

**Detection**: Checks if label file content is empty or contains only whitespace.

**Example**:
```
# empty_label.txt (empty file)
# or
# whitespace_only.txt
   
   
```

**Impact**: Images with empty labels provide no training signal.

### 3. Invalid Bounding Boxes

**Issue**: Bounding box coordinates outside valid range (0.0 to 1.0 for YOLO format).

**Detection**: Validates each bounding box parameter:
- `class_id`: Must be non-negative integer
- `x_center`, `y_center`: Must be 0.0 ≤ value ≤ 1.0
- `width`, `height`: Must be 0.0 ≤ value ≤ 1.0

**Examples of invalid boxes**:
```
# Invalid: x_center > 1.0
0 1.5 0.5 0.2 0.2

# Invalid: width < 0.0
0 0.5 0.5 -0.1 0.2

# Invalid: class_id negative
-1 0.5 0.5 0.2 0.2
```

**Impact**: Training will fail with errors or produce incorrect results.

### 4. Corrupted Images

**Issue**: Image files that cannot be read or are damaged.

**Detection**: Attempts to open and verify each image file using PIL and OpenCV.

**Examples**:
- Truncated image files
- Corrupted file formats
- Permission issues
- Invalid image data

**Impact**: Training will fail when trying to load corrupted images.

### 5. Duplicate Images

**Issue**: Multiple image files with identical content but different names.

**Detection**: Calculates hash of resized grayscale images to identify duplicates.

**Example**:
```
images/
├── shrimp_duplicate_1.jpg  # Identical content
├── shrimp_duplicate_2.jpg  # Identical content (duplicate)
└── shrimp_unique.jpg       # Different content
```

**Impact**: Can cause data leakage and biased training if duplicates span train/validation splits.

### 6. Out-of-Bounds Bounding Boxes

**Issue**: Bounding boxes that extend outside image boundaries.

**Detection**: When image size is specified, converts normalized coordinates to pixel coordinates and checks bounds.

**Example** (for 640x480 image):
```
# Valid box (within bounds)
0 0.5 0.5 0.2 0.2  # Centered, 20% of image width/height

# Invalid box (outside bounds)
0 0.1 0.1 0.9 0.9  # Large box extending outside image
```

**Impact**: Can cause training issues or incorrect loss calculations.

### 7. Malformed Label Files

**Issue**: Label files with incorrect format or syntax errors.

**Detection**: Checks each line has exactly 5 space-separated values.

**Examples of malformed labels**:
```
# Missing value
0 0.5 0.5 0.2

# Extra value
0 0.5 0.5 0.2 0.2 0.1

# Non-numeric values
0 0.5 abc 0.2 0.2
```

**Impact**: Training will fail with parsing errors.

## Configuration Options

### Basic Configuration

```python
validator = DatasetValidator(
    images_dir="./data/images",           # Directory with images
    labels_dir="./data/labels",           # Directory with labels
    image_size=(1280, 720),               # Expected image size (width, height)
    auto_fix=False                        # Enable automatic fixing
)
```

### Advanced Configuration

```python
config = {
    'dataset_validator': {
        'images_dir': './data/images',
        'labels_dir': './data/labels',
        'image_size': [1280, 720],         # Width, Height as list
        'auto_fix': True                   # Enable auto-fixing
    }
}

from tools.dataset_validator import create_validator_from_config
validator = create_validator_from_config(config)
```

### Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `images_dir` | str | Required | Path to images directory |
| `labels_dir` | str | Required | Path to labels directory |
| `image_size` | tuple | None | Expected (width, height) for bounds checking |
| `auto_fix` | bool | False | Enable automatic issue fixing |

## Automatic Issue Fixing

The validator can automatically fix minor issues when `auto_fix=True`:

### Out-of-Bounds Bounding Box Fixing

**Problem**: Bounding box extends outside image boundaries.

**Fix**: Clips bounding box coordinates to image bounds.

**Example**:
```python
# Before (out of bounds for 640x480 image)
0 0.1 0.1 0.9 0.9  # x1=-185, y1=-185, x2=605, y2=605

# After (clipped to bounds)
0 0.25 0.25 0.5 0.5  # x1=0, y1=0, x2=320, y2=240
```

**Warning**: Auto-fixing modifies original label files. Use with caution and backup data.

## Validation Report

### Console Output

The validator provides detailed console output:

```
============================================================
DATASET VALIDATION SUMMARY
============================================================
Total images: 1000
Total labels: 950
Missing labels: 50
Empty labels: 5
Invalid boxes: 12
Corrupted images: 3
Malformed labels: 8
Duplicate image groups: 2
Out of bounds boxes: 15
Total warnings: 97

Missing labels (50):
  - ./data/images/image_001.jpg
  - ./data/images/image_002.jpg
  ... and 48 more

Invalid boxes (12):
  - ./data/labels/image_101.txt line 3: Invalid x_center: 1.5 (must be 0.0-1.0)
  - ./data/labels/image_102.txt line 1: Invalid width: -0.1 (must be 0.0-1.0)
  ... and 10 more

Corrupted images (3):
  - ./data/images/corrupt_001.jpg
  - ./data/images/corrupt_002.jpg
  - ./data/images/corrupt_003.jpg

============================================================
```

### JSON Report

Save detailed validation results to JSON file:

```python
validator.save_validation_report("./validation_report.json")
```

**Report Structure**:
```json
{
  "summary": {
    "total_images": 1000,
    "total_labels": 950,
    "valid_images": 947,
    "valid_labels": 934,
    "total_issues": 97
  },
  "issues": {
    "missing_labels": ["./data/images/image_001.jpg", ...],
    "empty_labels": ["./data/labels/image_051.txt", ...],
    "invalid_boxes": [
      {
        "file": "./data/labels/image_101.txt",
        "line": 3,
        "issue": "Invalid x_center: 1.5 (must be 0.0-1.0)",
        "value": 1.5
      }
    ],
    "corrupted_images": ["./data/images/corrupt_001.jpg", ...],
    "malformed_labels": ["./data/labels/malformed_001.txt", ...],
    "duplicate_images": [["duplicate_1.jpg", "duplicate_2.jpg"], ...],
    "out_of_bounds_boxes": [
      {
        "file": "./data/labels/image_201.txt",
        "line": 1,
        "issue": "Bounding box outside image bounds: (-50.0, -30.0, 700.0, 520.0)",
        "bbox": [0.1, 0.1, 0.9, 0.9],
        "pixel_bbox": [-50.0, -30.0, 700.0, 520.0]
      }
    ]
  },
  "warnings": [
    "Validation Summary:",
    "  Total images: 1000",
    "  Total labels: 950",
    "  ..."
  ]
}
```

## Usage Examples

### Example 1: Basic Validation

```python
from tools.dataset_validator import DatasetValidator

# Initialize validator
validator = DatasetValidator(
    images_dir="./shrimp_dataset/images",
    labels_dir="./shrimp_dataset/labels",
    image_size=(1280, 720)
)

# Run validation
results = validator.validate_dataset()

# Print results
print(f"Total images: {results.total_images}")
print(f"Missing labels: {len(results.missing_labels)}")
print(f"Invalid boxes: {len(results.invalid_boxes)}")

# Save detailed report
validator.save_validation_report("./validation_report.json")
```

### Example 2: Validation with Auto-Fix

```python
from tools.dataset_validator import DatasetValidator

# Enable auto-fixing for minor issues
validator = DatasetValidator(
    images_dir="./shrimp_dataset/images",
    labels_dir="./shrimp_dataset/labels",
    image_size=(1280, 720),
    auto_fix=True  # Enable automatic fixing
)

# Validate and auto-fix issues
results = validator.validate_dataset()

print("Auto-fixing completed")
print(f"Issues fixed: {len([w for w in results.warnings if 'Auto-fixed' in w])}")
```

### Example 3: Command Line Usage

```bash
# Basic validation
python tools/dataset_validator.py \
    --images-dir ./data/images \
    --labels-dir ./data/labels

# With image size validation and report saving
python tools/dataset_validator.py \
    --images-dir ./data/images \
    --labels-dir ./data/labels \
    --image-size "1280,720" \
    --save-report ./validation_report.json

# With auto-fixing enabled
python tools/dataset_validator.py \
    --images-dir ./data/images \
    --labels-dir ./data/labels \
    --image-size "1280,720" \
    --auto-fix \
    --save-report ./validation_report.json
```

### Example 4: Integration with Training Pipeline

```python
from tools.dataset_validator import validate_dataset
from model.trainer import Trainer

def validate_and_train(dataset_path, model_config):
    """Validate dataset before training."""
    
    # Validate dataset
    results = validate_dataset(
        images_dir=f"{dataset_path}/images",
        labels_dir=f"{dataset_path}/labels",
        image_size=model_config['image_size'],
        auto_fix=True,  # Fix minor issues automatically
        save_report=f"{dataset_path}/validation_report.json"
    )
    
    # Check for critical issues
    critical_issues = (
        len(results.missing_labels) +
        len(results.corrupted_images) +
        len(results.malformed_labels)
    )
    
    if critical_issues > 0:
        print(f"⚠️  Found {critical_issues} critical issues. Please fix them before training.")
        return False
    
    # Check for warnings
    if len(results.warnings) > 50:  # Arbitrary threshold
        print(f"⚠️  Found {len(results.warnings)} warnings. Consider reviewing them.")
    
    # Proceed with training
    print("✅ Dataset validation passed. Starting training...")
    trainer = Trainer(model_config)
    trainer.train(dataset_path)
    
    return True

# Usage
validate_and_train("./shrimp_dataset", {"image_size": (1280, 720)})
```

## Best Practices

### 1. Run Validation Before Training

Always validate your dataset before starting training to catch issues early:

```python
# Before training
results = validate_dataset("./data/images", "./data/labels")
if len(results.missing_labels) > 0 or len(results.corrupted_images) > 0:
    print("❌ Critical issues found. Fix them before training.")
    exit(1)
```

### 2. Use Auto-Fix Cautiously

Enable auto-fixing only for minor issues and always backup your data first:

```python
# Safe approach: validate first, then fix
results = validate_dataset("./data/images", "./data/labels", auto_fix=False)
if len(results.out_of_bounds_boxes) > 0:
    print(f"Found {len(results.out_of_bounds_boxes)} out-of-bounds boxes")
    # Ask user before auto-fixing
    response = input("Fix out-of-bounds boxes automatically? (y/n): ")
    if response.lower() == 'y':
        validate_dataset("./data/images", "./data/labels", auto_fix=True)
```

### 3. Save Validation Reports

Always save validation reports for documentation and debugging:

```python
validate_dataset(
    "./data/images", 
    "./data/labels",
    save_report="./validation_report.json"
)
```

### 4. Check Image Size Consistency

Specify expected image size to catch size inconsistencies:

```python
# Specify expected size for your model
validator = DatasetValidator(
    images_dir="./data/images",
    labels_dir="./data/labels",
    image_size=(1280, 720)  # Your model's expected input size
)
```

### 5. Handle Duplicates Carefully

Review duplicate images and decide how to handle them:

```python
results = validate_dataset("./data/images", "./data/labels")
if len(results.duplicate_images) > 0:
    print(f"Found {len(results.duplicate_images)} groups of duplicate images")
    # Decide whether to remove duplicates or keep them
```

## Troubleshooting

### Common Issues

**"No image files found"**:
- Check that images directory exists and contains image files
- Verify file extensions are supported (jpg, png, bmp, etc.)

**"Labels directory not found"**:
- Ensure labels directory exists
- Check that label files are in YOLO format (.txt files)

**"Permission denied"**:
- Check read/write permissions for directories
- Ensure you have access to all files

**"Memory error with large datasets"**:
- Process dataset in smaller batches
- Close other applications to free memory
- Consider using smaller image sizes for validation

### Performance Tips

1. **Large Datasets**: For very large datasets, consider validating in batches
2. **Memory Usage**: The validator loads images into memory; ensure sufficient RAM
3. **Duplicate Detection**: Can be slow for very large datasets; consider disabling if not needed

### Integration Tips

1. **CI/CD Pipelines**: Include validation in your continuous integration pipeline
2. **Pre-training Checks**: Always validate before starting long training runs
3. **Data Quality Monitoring**: Run validation periodically on your training data

## Return Values and Status Codes

### ValidationResult Object

The validation returns a `ValidationResult` object with the following attributes:

```python
results = validator.validate_dataset()

# Basic statistics
print(f"Total images: {results.total_images}")
print(f"Total labels: {results.total_labels}")

# Issue counts
print(f"Missing labels: {len(results.missing_labels)}")
print(f"Empty labels: {len(results.empty_labels)}")
print(f"Invalid boxes: {len(results.invalid_boxes)}")
print(f"Corrupted images: {len(results.corrupted_images)}")
print(f"Malformed labels: {len(results.malformed_labels)}")
print(f"Duplicate image groups: {len(results.duplicate_images)}")
print(f"Out of bounds boxes: {len(results.out_of_bounds_boxes)}")

# Detailed issue lists
for issue in results.missing_labels[:5]:  # Show first 5
    print(f"Missing label: {issue}")
```

### Command Line Exit Codes

- `0`: Validation successful, no critical issues
- `1`: Validation failed or critical issues found
- `2`: Invalid arguments or configuration error

## Conclusion

The Dataset Validator is an essential tool for ensuring dataset quality before training shrimp detection models. By catching issues early and providing detailed reports, it helps prevent training failures and improves model performance.

For additional help or to report issues, refer to the main project documentation or contact the development team.