# Auto-Label Generator Guide

This guide provides comprehensive documentation for the automatic shrimp larvae labeling tool, which uses trained detection models to generate YOLO format bounding box labels for unlabeled images.

## Overview

The `AutoLabelGenerator` is a powerful tool that automates the labeling process for shrimp larvae datasets. It uses a trained YOLO model to detect shrimp in images and automatically generates bounding box labels in YOLO format, significantly reducing manual annotation effort.

## Features

### Core Features
- **Automatic Detection**: Uses trained YOLO models for shrimp detection
- **YOLO Format Output**: Generates labels in standard YOLO format
- **Progress Tracking**: Real-time progress monitoring with tqdm
- **Skip Existing Labels**: Avoids reprocessing already labeled images
- **Detection Visualizations**: Optional saving of detection visualizations
- **Comprehensive Logging**: Detailed logging and statistics tracking
- **Flexible Configuration**: Extensive configuration options

### Advanced Features
- **GPU Acceleration**: Automatic GPU detection and optimization
- **Half-Precision Inference**: FP16 support for faster inference
- **Model Warmup**: Optimizes model performance with warmup
- **Bounding Box Validation**: Validates and clips bounding boxes
- **Multiple Image Formats**: Supports JPG, JPEG, PNG formats
- **Batch Processing**: Efficient processing of large datasets
- **Error Handling**: Robust error handling and recovery

## Quick Start

### Basic Usage

```python
from tools.auto_label_generator import AutoLabelGenerator, LabelingConfig

# Create configuration
config = LabelingConfig(
    model_path="best.pt",
    confidence_threshold=0.5,
    image_size=1280,
    output_dir="auto_labels"
)

# Create and run label generator
generator = AutoLabelGenerator(config)
generator.load_model()
results = generator.generate_labels("path/to/images")
generator.cleanup()

# Print results
print(f"Images processed: {results['summary']['processed_images']}")
print(f"Total detections: {results['summary']['total_detections']}")
print(f"Average detections per image: {results['summary']['average_detections_per_image']:.2f}")
```

### Convenience Function

```python
from tools.auto_label_generator import auto_label_images

# Quick auto-labeling with convenience function
results = auto_label_images(
    image_directory="path/to/images",
    model_path="best.pt",
    confidence_threshold=0.5,
    image_size=1280,
    output_dir="auto_labels",
    skip_existing_labels=True,
    save_visualizations=True
)
```

### Command Line Interface

```bash
# Basic auto-labeling
python tools/auto_label_generator.py --image-directory images --model-path best.pt

# Advanced auto-labeling with visualizations
python tools/auto_label_generator.py \
    --image-directory images \
    --model-path best.pt \
    --confidence-threshold 0.7 \
    --image-size 640 \
    --output-dir labeled_images \
    --save-visualizations \
    --visualization-dir detections

# High-confidence labeling (fewer false positives)
python tools/auto_label_generator.py \
    --image-directory images \
    --model-path best.pt \
    --confidence-threshold 0.8 \
    --image-size 1280 \
    --output-dir high_confidence_labels
```

## Configuration Options

### LabelingConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_path` | str | `"best.pt"` | Path to trained model weights |
| `confidence_threshold` | float | `0.5` | Confidence threshold for detections |
| `image_size` | int | `1280` | Input image size for inference |
| `device` | str | `"auto"` | Device for inference (auto, cuda, cpu) |
| `half_precision` | bool | `True` | Enable FP16 inference for speed |
| `image_extensions` | list | `['.jpg', '.jpeg', '.png']` | Supported image formats |
| `skip_existing_labels` | bool | `True` | Skip images with existing labels |
| `label_class_id` | int | `0` | Class ID for shrimp (default: 0) |
| `output_dir` | str | `"auto_labels"` | Output directory for label files |
| `create_subdirs` | bool | `False` | Create subdirectories matching input structure |
| `batch_size` | int | `1` | Batch size for processing (currently fixed at 1) |
| `num_workers` | int | `1` | Number of workers for data loading |
| `progress_bar` | bool | `True` | Show progress bar during processing |
| `log_statistics` | bool | `True` | Enable detailed statistics logging |
| `save_detection_visualizations` | bool | `False` | Save detection visualizations |
| `visualization_dir` | str | `"label_visualizations"` | Directory for visualization files |

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--image-directory` | str | Required | Directory containing images to label |
| `--model-path` | str | `"best.pt"` | Path to trained model weights |
| `--confidence-threshold` | float | `0.5` | Confidence threshold for detections |
| `--image-size` | int | `1280` | Input image size for inference |
| `--output-dir` | str | `"auto_labels"` | Output directory for label files |
| `--skip-existing` | bool | True | Skip images that already have labels |
| `--save-visualizations` | bool | False | Save detection visualizations |
| `--no-progress-bar` | bool | False | Disable progress bar |

## YOLO Format Output

### Label File Format

The auto-label generator creates YOLO format label files with the following structure:

```
class_id x_center y_center width height
```

Where:
- `class_id`: Integer class ID (0 for shrimp by default)
- `x_center`: Normalized x-coordinate of bounding box center (0.0 to 1.0)
- `y_center`: Normalized y-coordinate of bounding box center (0.0 to 1.0)
- `width`: Normalized width of bounding box (0.0 to 1.0)
- `height`: Normalized height of bounding box (0.0 to 1.0)

### Example Label File

```
0 0.45 0.52 0.03 0.04
0 0.12 0.28 0.02 0.03
0 0.67 0.44 0.03 0.04
0 0.82 0.68 0.02 0.03
```

### Output Structure

```
auto_labels/
├── image_001.txt          # YOLO format label file
├── image_002.txt          # YOLO format label file
├── image_003.txt          # YOLO format label file
└── ...

label_visualizations/ (if enabled)
├── image_001_detections.jpg  # Detection visualization
├── image_002_detections.jpg  # Detection visualization
└── ...
```

## Advanced Usage

### Custom Configuration

```python
# Advanced configuration with custom settings
config = LabelingConfig(
    model_path="models/shrimp_detector_v2.pt",
    confidence_threshold=0.7,  # Higher confidence for fewer false positives
    image_size=640,            # Smaller size for faster processing
    device="cuda",             # Force CUDA usage
    half_precision=True,       # Enable FP16 for speed
    output_dir="labeled_dataset",
    skip_existing_labels=True,
    save_detection_visualizations=True,
    visualization_dir="detection_visuals",
    progress_bar=True,
    log_statistics=True,
    label_class_id=0           # Shrimp class ID
)

generator = AutoLabelGenerator(config)
```

### Processing Large Datasets

```python
# For large datasets, consider these optimizations
config = LabelingConfig(
    model_path="best.pt",
    confidence_threshold=0.6,  # Balance between precision and recall
    image_size=960,            # Good balance of speed and accuracy
    device="cuda",             # Use GPU for faster processing
    half_precision=True,       # Enable FP16 for speed
    output_dir="large_dataset_labels",
    skip_existing_labels=True, # Avoid reprocessing
    progress_bar=True,         # Monitor progress
    log_statistics=True        # Track performance
)

generator = AutoLabelGenerator(config)
results = generator.generate_labels("large_image_dataset")
```

### High-Confidence Labeling

```python
# For high-confidence labeling (fewer false positives)
config = LabelingConfig(
    model_path="best.pt",
    confidence_threshold=0.8,  # High confidence threshold
    image_size=1280,           # Full resolution for accuracy
    device="cuda",
    half_precision=True,
    output_dir="high_confidence_labels",
    save_detection_visualizations=True,
    visualization_dir="high_confidence_visuals"
)

generator = AutoLabelGenerator(config)
results = generator.generate_labels("validation_images")
```

## Performance Optimization

### GPU Usage

The auto-label generator automatically detects and uses GPU if available. For optimal performance:

```python
# Ensure CUDA is available and properly configured
config = LabelingConfig(
    device="cuda",             # Explicitly use CUDA
    half_precision=True,       # Enable FP16 for speed
    image_size=640,            # Smaller images for faster processing
    model_path="best.pt"
)
```

### Memory Management

For large datasets, consider memory usage:

```python
# Monitor memory usage and adjust parameters
config = LabelingConfig(
    image_size=640,            # Smaller images use less memory
    device="cuda",             # GPU memory is typically larger
    half_precision=True,       # FP16 uses less memory
    output_dir="memory_optimized_labels"
)
```

### Processing Speed

Optimize for speed vs. accuracy trade-offs:

```python
# Fast processing (lower accuracy)
config_fast = LabelingConfig(
    image_size=640,            # Smaller images
    confidence_threshold=0.8,  # Higher threshold
    device="cuda",
    half_precision=True
)

# Accurate processing (slower)
config_accurate = LabelingConfig(
    image_size=1280,           # Larger images
    confidence_threshold=0.3,  # Lower threshold
    device="cuda",
    half_precision=False       # Full precision
)
```

## Error Handling and Recovery

### Common Issues

#### "Model loading failed"
```python
# Check model file path and format
config = LabelingConfig(
    model_path="path/to/correct/model.pt",  # Verify path
    confidence_threshold=0.5
)

generator = AutoLabelGenerator(config)
if not generator.load_model():
    print("Model loading failed - check model path and format")
```

#### "No images found"
```python
# Check image directory and file extensions
config = LabelingConfig(
    image_extensions=['.jpg', '.jpeg', '.png', '.bmp'],  # Add more formats
    output_dir="labels"
)

# Verify directory exists and contains images
import os
if not os.path.exists("image_directory"):
    print("Image directory not found")
```

#### "CUDA out of memory"
```python
# Reduce memory usage for large images
config = LabelingConfig(
    image_size=640,            # Smaller images
    device="cpu",              # Use CPU instead of GPU
    half_precision=False       # Disable FP16
)
```

### Robust Processing

```python
# Implement robust error handling
try:
    generator = AutoLabelGenerator(config)
    if not generator.load_model():
        raise RuntimeError("Failed to load model")
    
    results = generator.generate_labels(image_directory)
    print(f"Successfully labeled {results['summary']['processed_images']} images")
    
except Exception as e:
    print(f"Auto-labeling failed: {e}")
    # Log error details for debugging
    import traceback
    traceback.print_exc()
finally:
    if 'generator' in locals():
        generator.cleanup()
```

## Integration with Other Tools

### With Training Pipeline

```python
# Generate labels for training dataset
from tools.auto_label_generator import auto_label_images

# Auto-label training images
train_results = auto_label_images(
    image_directory="train_images",
    model_path="pretrained_model.pt",
    confidence_threshold=0.6,
    output_dir="train_labels"
)

# Auto-label validation images
val_results = auto_label_images(
    image_directory="val_images",
    model_path="pretrained_model.pt",
    confidence_threshold=0.6,
    output_dir="val_labels"
)

print(f"Training labels: {train_results['summary']['processed_images']} images")
print(f"Validation labels: {val_results['summary']['processed_images']} images")
```

### With Data Augmentation

```python
# Generate labels for augmented images
from tools.auto_label_generator import AutoLabelGenerator
from dataset.shrimp_augmentation import ShrimpAugmentationPipeline

# First, augment images
augmentation_config = {
    'enable_rotation': True,
    'enable_flip': True,
    'rotation_limit': 10.0
}

# Then auto-label augmented images
config = LabelingConfig(
    model_path="best.pt",
    confidence_threshold=0.5,
    image_size=1280,
    output_dir="augmented_labels"
)

generator = AutoLabelGenerator(config)
results = generator.generate_labels("augmented_images")
```

### With Evaluation

```python
# Generate labels for evaluation dataset
from tools.auto_label_generator import auto_label_images
from model.evaluator import ShrimpModelEvaluator

# Auto-label evaluation images
eval_results = auto_label_images(
    image_directory="eval_images",
    model_path="best.pt",
    confidence_threshold=0.5,
    output_dir="eval_labels"
)

# Evaluate model on auto-labeled dataset
evaluator = ShrimpModelEvaluator(
    model_path="best.pt",
    dataset_config="eval_dataset.yaml",
    confidence_threshold=0.5
)

eval_results = evaluator.evaluate_model()
```

## Best Practices

### 1. Model Selection

- **Use well-trained models**: Ensure your model has good precision and recall
- **Validate model performance**: Test on a small subset before full processing
- **Consider confidence thresholds**: Balance between false positives and false negatives

### 2. Image Quality

- **Use high-quality images**: Better images lead to better detections
- **Consistent lighting**: Ensure consistent lighting conditions
- **Appropriate resolution**: Balance between detail and processing speed

### 3. Confidence Thresholds

- **Start with default (0.5)**: Adjust based on your needs
- **Higher thresholds**: Fewer false positives, more false negatives
- **Lower thresholds**: More detections, including potential false positives

### 4. Quality Control

- **Review sample labels**: Manually check a subset of auto-generated labels
- **Use visualizations**: Enable detection visualizations for quality control
- **Iterative improvement**: Adjust parameters based on review results

### 5. Dataset Management

- **Organize images**: Keep images well-organized in directories
- **Backup originals**: Always keep original unlabeled images
- **Version labels**: Keep track of different labeling runs

## Troubleshooting

### Performance Issues

#### Slow Processing
```python
# Optimize for speed
config = LabelingConfig(
    image_size=640,            # Smaller images
    confidence_threshold=0.7,  # Higher threshold
    device="cuda",             # Use GPU
    half_precision=True        # Enable FP16
)
```

#### High Memory Usage
```python
# Reduce memory usage
config = LabelingConfig(
    image_size=640,            # Smaller images
    device="cpu",              # Use CPU if GPU memory is limited
    half_precision=False       # Disable FP16 if needed
)
```

### Quality Issues

#### Too Many False Positives
```python
# Increase confidence threshold
config = LabelingConfig(
    confidence_threshold=0.8,  # Higher threshold
    image_size=1280,           # Higher resolution for accuracy
    device="cuda"
)
```

#### Too Many False Negatives
```python
# Decrease confidence threshold
config = LabelingConfig(
    confidence_threshold=0.3,  # Lower threshold
    image_size=1280,           # Higher resolution
    device="cuda"
)
```

### File System Issues

#### Permission Errors
```python
# Check directory permissions
import os
output_dir = "auto_labels"
if not os.access(output_dir, os.W_OK):
    print(f"No write permission for {output_dir}")
    # Create directory with proper permissions
    os.makedirs(output_dir, exist_ok=True)
```

#### File Format Issues
```python
# Check image formats
config = LabelingConfig(
    image_extensions=['.jpg', '.jpeg', '.png', '.bmp', '.tiff'],
    output_dir="labels"
)
```

## Conclusion

The `AutoLabelGenerator` provides a powerful and flexible solution for automatically generating shrimp detection labels. Key benefits include:

- **Time Savings**: Dramatically reduces manual annotation time
- **Consistency**: Provides consistent labeling across large datasets
- **Flexibility**: Extensive configuration options for different use cases
- **Quality Control**: Built-in validation and visualization features
- **Integration**: Easy integration with existing workflows

For additional examples and advanced usage, refer to the `examples/auto_label_example.py` file in the repository.

## Example Results

### Sample Output Statistics

```json
{
  "summary": {
    "total_images": 1000,
    "processed_images": 1000,
    "skipped_images": 0,
    "total_detections": 12500,
    "average_detections_per_image": 12.5,
    "images_with_detections": 950,
    "images_without_detections": 50
  },
  "processing_time": 125.67,
  "output_directory": "auto_labels",
  "config": {
    "model_path": "best.pt",
    "confidence_threshold": 0.5,
    "image_size": 1280
  }
}
```

### Sample Label File

```
# shrimp_001.txt
0 0.452345 0.521234 0.034567 0.041234
0 0.123456 0.287654 0.023456 0.032345
0 0.678901 0.443210 0.035678 0.042345
0 0.823456 0.687654 0.024567 0.033456
0 0.345678 0.123456 0.026789 0.034567
```

The auto-label generator is ready for production use and can significantly accelerate your shrimp detection dataset preparation workflow.