# Shrimp Larvae Detection Training Guide

This guide provides comprehensive documentation for training YOLOv8 models for shrimp larvae detection using the `train_shrimp_detector.py` script.

## Overview

The `train_shrimp_detector.py` script is a production-ready training pipeline for shrimp larvae detection models. It includes advanced features like automatic GPU detection, resume training, early stopping, and comprehensive logging.

## Features

### Core Features
- **YOLOv8 Integration**: Full integration with Ultralytics YOLOv8
- **Automatic GPU Detection**: Automatically detects and configures available GPUs
- **Resume Training**: Resume training from any checkpoint
- **Early Stopping**: Stop training when validation loss stops improving
- **Comprehensive Logging**: Detailed logging of training metrics and progress

### Advanced Features
- **Multiple Optimizers**: Support for AdamW, SGD, and other optimizers
- **Configurable Parameters**: Extensive configuration options
- **Multi-GPU Support**: Automatic multi-GPU setup when available
- **Warmup Scheduling**: Learning rate warmup for stable training
- **Label Smoothing**: Reduce overfitting with label smoothing

## Quick Start

### Basic Training

```bash
# Basic training with default parameters
python train_shrimp_detector.py --dataset-config dataset.yaml
```

### Advanced Training

```bash
# Advanced training with custom parameters
python train_shrimp_detector.py \
    --dataset-config dataset.yaml \
    --epochs 200 \
    --batch-size 32 \
    --image-size 1280 \
    --optimizer AdamW \
    --learning-rate 0.001 \
    --early-stopping \
    --patience 15 \
    --warmup-epochs 5 \
    --label-smoothing 0.1
```

### Resume Training

```bash
# Resume training from checkpoint
python train_shrimp_detector.py \
    --dataset-config dataset.yaml \
    --resume-path runs/train/shrimp_detection_YYYYMMDD_HHMMSS/weights/last.pt \
    --epochs 300
```

## Dataset Configuration

### Required Format

Create a `dataset.yaml` file with the following structure:

```yaml
# Dataset configuration for shrimp larvae detection
path: ./dataset

# Train dataset path (relative to 'path' or absolute)
train: images/train

# Validation dataset path (relative to 'path' or absolute)
val: images/val

# Test dataset path (optional, relative to 'path' or absolute)
test: images/test

# Class names
names:
  0: shrimp
```

### Dataset Structure

```
dataset/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── val/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── test/
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── image1.txt
    │   ├── image2.txt
    │   └── ...
    ├── val/
    │   ├── image1.txt
    │   ├── image2.txt
    │   └── ...
    └── test/
        ├── image1.txt
        ├── image2.txt
        └── ...
```

### Label Format

Labels should be in YOLO format (one file per image):

```
# Each line: class_id x_center y_center width height (normalized 0-1)
0 0.5 0.5 0.1 0.05
0 0.3 0.7 0.08 0.04
```

## Command Line Arguments

### Required Arguments

| Argument | Type | Description |
|----------|------|-------------|
| `--dataset-config` | str | Path to dataset configuration YAML file |

### Training Parameters

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model-path` | str | `yolov8n.pt` | Path to YOLOv8 model weights |
| `--image-size` | int | `1280` | Input image size |
| `--epochs` | int | `100` | Number of training epochs |
| `--batch-size` | int | `16` | Training batch size |
| `--optimizer` | str | `AdamW` | Optimizer type |
| `--learning-rate` | float | `0.001` | Initial learning rate |
| `--output-dir` | str | `runs/train` | Output directory for results |

### Advanced Options

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--num-workers` | int | `4` | Number of data loading workers |
| `--early-stopping` | bool | `True` | Enable early stopping |
| `--patience` | int | `10` | Early stopping patience |
| `--save-period` | int | `1` | Save model every N epochs |
| `--warmup-epochs` | int | `3` | Number of warmup epochs |
| `--label-smoothing` | float | `0.0` | Label smoothing factor |
| `--resume-path` | str | `None` | Path to checkpoint for resume training |

### Resume Training

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--resume` | bool | `False` | Resume from latest checkpoint |

## Training Process

### 1. Device Detection

The script automatically detects the best available device:
- **Multi-GPU**: Uses all available GPUs with DataParallel
- **Single GPU**: Uses the single GPU
- **CPU**: Falls back to CPU if no GPU available

### 2. Model Loading

- Loads pre-trained YOLOv8 model or creates new one
- Resumes from checkpoint if `--resume-path` is provided
- Moves model to appropriate device

### 3. Training Execution

- Starts YOLOv8 training with configured parameters
- Logs training progress and metrics
- Saves best and last model weights
- Implements early stopping if enabled

### 4. Results Processing

- Extracts and formats training metrics
- Saves metrics to JSON file
- Creates comprehensive training summary
- Organizes outputs in timestamped directory

## Output Structure

```
runs/train/
└── shrimp_detection_YYYYMMDD_HHMMSS/
    ├── weights/
    │   ├── best.pt      # Best model weights
    │   └── last.pt      # Last model weights
    ├── logs/
    │   ├── training.log # Training log file
    │   └── training_metrics.json # Training metrics
    ├── training_summary.json # Complete training summary
    └── [YOLOv8 training outputs]
        ├── results.png  # Training curves
        ├── confusion_matrix.png
        ├── labels.jpg
        └── ...
```

## Training Metrics

The script logs and saves the following metrics:

### Loss Metrics
- **train/box_loss**: Bounding box regression loss
- **train/cls_loss**: Classification loss
- **train/dfl_loss**: Distribution focal loss
- **val/box_loss**: Validation bounding box loss
- **val/cls_loss**: Validation classification loss
- **val/dfl_loss**: Validation distribution focal loss

### Performance Metrics
- **metrics/precision**: Precision score
- **metrics/recall**: Recall score
- **metrics/mAP50**: Mean Average Precision at IoU=0.5
- **metrics/mAP50-95**: Mean Average Precision at IoU=0.5:0.95

### Training Information
- **epoch**: Current epoch number
- **lr/pg0**: Learning rate for parameter group 0
- **lr/pg1**: Learning rate for parameter group 1
- **fitness**: Overall model fitness score

## Advanced Configuration

### Custom Optimizer Settings

```bash
# Custom optimizer with momentum and weight decay
python train_shrimp_detector.py \
    --dataset-config dataset.yaml \
    --optimizer SGD \
    --learning-rate 0.01 \
    --momentum 0.9 \
    --weight-decay 0.0005
```

### Loss Weight Configuration

```bash
# Custom loss weights for different components
python train_shrimp_detector.py \
    --dataset-config dataset.yaml \
    --box-loss-weight 5.0 \
    --cls-loss-weight 1.0 \
    --dfl-loss-weight 1.5
```

### Advanced Augmentation

```bash
# Enable advanced augmentation features
python train_shrimp_detector.py \
    --dataset-config dataset.yaml \
    --close-mosaic 10 \
    --label-smoothing 0.1 \
    --warmup-bias-lr 0.1
```

## Best Practices

### 1. Dataset Preparation

- **Image Quality**: Ensure high-quality, well-lit images
- **Label Accuracy**: Accurate bounding boxes are crucial
- **Class Balance**: Balanced dataset across different conditions
- **Train/Val Split**: Use appropriate split (80/20 or 70/30)

### 2. Training Configuration

- **Image Size**: Start with smaller sizes (640) for quick iteration
- **Batch Size**: Use largest batch size your GPU can handle
- **Learning Rate**: Start with default, adjust based on convergence
- **Epochs**: Monitor validation metrics to determine optimal epochs

### 3. Model Selection

- **Early Stopping**: Use to prevent overfitting
- **Best Model**: Use `best.pt` for inference
- **Validation Metrics**: Monitor mAP50 and mAP50-95
- **Loss Curves**: Check for convergence and overfitting

### 4. Performance Optimization

- **GPU Memory**: Monitor GPU memory usage
- **Data Loading**: Use appropriate number of workers
- **Mixed Precision**: Consider FP16 for faster training
- **Multi-GPU**: Use multiple GPUs for large datasets

## Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM)
```bash
# Reduce batch size
--batch-size 8

# Reduce image size
--image-size 640

# Use smaller model
--model-path yolov8s.pt
```

#### 2. Slow Training
```bash
# Increase workers
--num-workers 8

# Use mixed precision (if supported)
# Add to YOLOv8 args: --half
```

#### 3. Poor Convergence
```bash
# Adjust learning rate
--learning-rate 0.0001

# Increase warmup epochs
--warmup-epochs 10

# Use label smoothing
--label-smoothing 0.1
```

#### 4. Overfitting
```bash
# Enable early stopping
--early-stopping --patience 5

# Use data augmentation
# Configure in dataset.yaml or YOLOv8 args

# Reduce model complexity
--model-path yolov8n.pt
```

### Error Messages

#### "CUDA out of memory"
- Reduce batch size
- Use smaller image size
- Close other GPU applications

#### "Dataset not found"
- Check dataset.yaml path
- Verify dataset structure
- Ensure absolute or correct relative paths

#### "Invalid bounding box"
- Check label format
- Ensure coordinates are normalized (0-1)
- Verify bounding box validity

## Integration with Augmentation Pipeline

The training script can be integrated with the ShrimpAugmentationPipeline for enhanced training:

```python
# In your training script
from dataset.shrimp_augmentation import ShrimpAugmentationPipeline

# Create augmentation pipeline
augmentation_pipeline = ShrimpAugmentationPipeline(
    enable_brightness_contrast=True,
    enable_gaussian_blur=True,
    enable_noise=True,
    enable_rotation=True,
    enable_horizontal_flip=True,
    enable_perspective=True,
    image_size=(1280, 1280)
)

# Use in dataset loading
# (Integration depends on your dataset loader implementation)
```

## Production Deployment

### Model Export

```bash
# Export to ONNX for deployment
python -c "from ultralytics import YOLO; model = YOLO('best.pt'); model.export(format='onnx')"

# Export to TensorRT for NVIDIA deployment
python -c "from ultralytics import YOLO; model = YOLO('best.pt'); model.export(format='engine')"
```

### Performance Monitoring

- Monitor inference speed and accuracy
- Test on diverse real-world images
- Validate model robustness to environmental variations
- Implement model versioning and rollback

## Conclusion

The `train_shrimp_detector.py` script provides a comprehensive solution for training shrimp larvae detection models. With automatic GPU detection, resume training, early stopping, and extensive configuration options, it's suitable for both research and production environments.

For additional examples and advanced usage, refer to the `examples/train_shrimp_detector_example.py` file in the repository.