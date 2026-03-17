# Shrimp Training Pipeline Guide

This guide provides comprehensive documentation for the automated shrimp detection model training pipeline, which orchestrates the complete training process from dataset validation to model export.

## Overview

The `ShrimpTrainingPipeline` is a complete automated solution that handles the entire shrimp detection model training workflow. It ensures reproducible, configurable, and monitored training with comprehensive logging and reporting.

## Pipeline Architecture

### Pipeline Stages

The training pipeline consists of 6 main stages executed in sequence:

1. **Dataset Validation** - Validates dataset structure and configuration
2. **Augmentation Setup** - Configures and tests data augmentation pipeline
3. **Model Training** - Trains the YOLOv8 model with specified parameters
4. **Model Evaluation** - Evaluates trained model on validation set
5. **Model Export** - Exports model to multiple formats for deployment
6. **Report Generation** - Creates comprehensive training reports and metadata

### Pipeline Flow

```
Dataset Validation
        ↓
Augmentation Setup
        ↓
   Model Training
        ↓
  Model Evaluation
        ↓
   Model Export
        ↓
 Report Generation
        ↓
   Pipeline Complete
```

## Features

### Core Features
- **Automated Pipeline Execution**: Complete hands-off training workflow
- **Dataset Validation**: Comprehensive dataset structure and content validation
- **Data Augmentation**: Integrated augmentation pipeline with sample generation
- **Model Training**: YOLOv8 integration with extensive configuration options
- **Model Evaluation**: Detection and counting metrics computation
- **Model Export**: Multiple format export (PyTorch, ONNX, TensorRT)
- **Comprehensive Reporting**: Structured reports and metadata tracking

### Advanced Features
- **Reproducible Training**: Complete metadata tracking and versioning
- **Configurable Pipeline**: Enable/disable stages as needed
- **Error Handling**: Robust error handling and recovery mechanisms
- **Performance Monitoring**: Detailed timing and performance metrics
- **GPU Optimization**: Automatic GPU detection and optimization
- **Multi-format Export**: Export to deployment-ready formats

## Quick Start

### Basic Pipeline Execution

```python
from pipeline.training_pipeline import ShrimpTrainingPipeline, PipelineConfig

# Create pipeline configuration
config = PipelineConfig(
    dataset_config="dataset.yaml",
    model_path="yolov8n.pt",
    epochs=100,
    batch_size=16,
    image_size=1280
)

# Run pipeline
pipeline = ShrimpTrainingPipeline(config)
results = pipeline.run_training_pipeline()

# Print results
print(f"Model Version: {results['performance_summary']['model_version']}")
print(f"Precision: {results['performance_summary']['precision']:.4f}")
print(f"Count Error: {results['performance_summary']['count_error_percent']:.2f}%")
```

### Convenience Function

```python
from pipeline.training_pipeline import run_training_pipeline

# Quick pipeline execution
results = run_training_pipeline(config)
```

### Command Line Interface

```bash
# Basic pipeline
python pipeline/training_pipeline.py --dataset-config dataset.yaml --epochs 100

# Advanced pipeline with custom parameters
python pipeline/training_pipeline.py \
    --dataset-config dataset.yaml \
    --model-path yolov8n.pt \
    --epochs 200 \
    --batch-size 32 \
    --image-size 1280 \
    --optimizer AdamW \
    --learning-rate 0.001 \
    --export-formats pt onnx \
    --output-dir advanced_pipeline
```

## Configuration Options

### PipelineConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset_config` | str | `"dataset.yaml"` | Path to dataset configuration file |
| `validate_dataset` | bool | `True` | Enable dataset validation |
| `enable_augmentation` | bool | `True` | Enable data augmentation |
| `augmentation_config` | dict | `{}` | Augmentation configuration |
| `model_path` | str | `"yolov8n.pt"` | Base model path |
| `image_size` | int | `1280` | Input image size |
| `epochs` | int | `100` | Number of training epochs |
| `batch_size` | int | `16` | Training batch size |
| `optimizer` | str | `"AdamW"` | Optimizer type |
| `learning_rate` | float | `0.001` | Initial learning rate |
| `confidence_threshold` | float | `0.5` | Confidence threshold |
| `iou_threshold` | float | `0.5` | IoU threshold for training |
| `device` | str | `"auto"` | Device for training |
| `early_stopping` | bool | `True` | Enable early stopping |
| `patience` | int | `10` | Early stopping patience |
| `evaluate_model` | bool | `True` | Enable model evaluation |
| `export_model` | bool | `True` | Enable model export |
| `export_formats` | list | `['pt', 'onnx']` | Export formats |
| `output_dir` | str | `"training_pipeline"` | Output directory |

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--config` | str | None | Path to pipeline configuration file |
| `--dataset-config` | str | `"dataset.yaml"` | Dataset configuration file |
| `--model-path` | str | `"yolov8n.pt"` | Base model path |
| `--epochs` | int | `100` | Number of training epochs |
| `--batch-size` | int | `16` | Training batch size |
| `--image-size` | int | `1280` | Input image size |
| `--output-dir` | str | `"training_pipeline"` | Output directory |
| `--disable-augmentation` | bool | False | Disable data augmentation |
| `--disable-evaluation` | bool | False | Disable model evaluation |
| `--disable-export` | bool | False | Disable model export |
| `--export-formats` | list | `['pt', 'onnx']` | Export formats |

## Pipeline Stages in Detail

### 1. Dataset Validation

Validates the dataset structure and configuration:

- **Configuration Validation**: Checks required fields in dataset.yaml
- **Directory Structure**: Verifies train/validation directories exist
- **File Counting**: Counts images and labels in each split
- **Label-Image Correspondence**: Validates label-image matching
- **Class Information**: Extracts class names and counts

**Validation Checks:**
- Required fields: `path`, `train`, `val`, `names`
- Directory existence: train and validation directories
- File format support: .jpg, .png, .jpeg for images; .txt for labels
- Label-image correspondence: matching counts between images and labels

### 2. Augmentation Setup

Configures the data augmentation pipeline:

- **Pipeline Initialization**: Creates ShrimpAugmentationPipeline instance
- **Configuration Validation**: Validates augmentation parameters
- **Sample Generation**: Creates sample augmented images for inspection
- **Integration Testing**: Tests augmentation with sample images

**Augmentation Features:**
- Brightness and contrast adjustment
- Gaussian blur
- Image noise
- Rotation (-10° to +10°)
- Horizontal flip
- Perspective distortion

### 3. Model Training

Executes the YOLOv8 training process:

- **Model Loading**: Loads base model and configures parameters
- **Device Configuration**: Automatic GPU/CPU detection and setup
- **Training Execution**: Runs YOLOv8 training with specified parameters
- **Progress Monitoring**: Tracks training progress and metrics
- **Checkpoint Management**: Saves best and last model weights

**Training Features:**
- Automatic GPU detection and optimization
- Early stopping based on validation metrics
- Learning rate scheduling and warmup
- Comprehensive training metrics logging
- Model checkpoint management

### 4. Model Evaluation

Evaluates the trained model on validation set:

- **Model Loading**: Loads best trained model
- **Detection Metrics**: Computes precision, recall, mAP
- **Counting Metrics**: Computes counting error and accuracy
- **Per-Image Analysis**: Detailed error analysis for each image
- **Visualization**: Creates comparison visualizations

**Evaluation Metrics:**
- **Detection**: Precision, recall, F1 score, mAP@0.5, mAP@0.5:0.95
- **Counting**: Count error percent, MAE, RMSE, counting accuracy
- **Per-Image**: Detailed error analysis and visualization

### 5. Model Export

Exports the trained model to multiple formats:

- **PyTorch Format**: Standard .pt format for PyTorch
- **ONNX Format**: ONNX export for cross-platform deployment
- **TensorRT Format**: TensorRT engine for NVIDIA deployment
- **Optimization**: FP16 and INT8 quantization support

**Export Options:**
- `pt`: PyTorch format (default)
- `onnx`: ONNX format for cross-platform deployment
- `engine`: TensorRT engine for NVIDIA GPU deployment

### 6. Report Generation

Creates comprehensive training reports and metadata:

- **JSON Report**: Structured data with all training information
- **Text Report**: Human-readable summary report
- **Metadata Tracking**: Complete pipeline metadata and versioning
- **Performance Summary**: Key metrics and performance indicators

**Report Contents:**
- Pipeline metadata and timing
- Dataset information and statistics
- Training configuration and parameters
- Augmentation configuration
- Training results and metrics
- Evaluation results and metrics
- Export results and file paths
- Performance summary with key indicators

## Output Structure

```
training_pipeline/pipeline_YYYYMMDD_HHMMSS/
├── logs/                          # Training logs and logs
│   ├── training.log              # Main training log
│   └── pipeline.log              # Pipeline execution log
├── reports/                       # Training reports
│   ├── training_report.json      # Complete JSON report
│   └── training_report.txt       # Text summary report
├── models/                        # Trained model files
│   ├── best.pt                   # Best model weights
│   ├── last.pt                   # Last model weights
│   ├── model.onnx                # ONNX export
│   └── model.engine              # TensorRT export
├── augmentation_samples/          # Sample augmented images
│   ├── sample_1_augmented.jpg
│   ├── sample_2_augmented.jpg
│   └── ...
└── pipeline_metadata.json         # Complete pipeline metadata
```

## Example Reports

### JSON Report Structure

```json
{
  "model_version": "shrimp_yolo_v1.0.0_20260316_170000",
  "pipeline_metadata": {
    "pipeline_version": "1.0.0",
    "start_time": "2026-03-16T17:00:00",
    "end_time": "2026-03-16T18:30:00",
    "duration_seconds": 5400.0,
    "status": "completed"
  },
  "dataset_info": {
    "dataset_path": "/path/to/dataset",
    "training_images": 10000,
    "validation_images": 2000,
    "total_images": 12000,
    "classes": ["shrimp"]
  },
  "training_config": {
    "base_model": "yolov8n.pt",
    "image_size": 1280,
    "epochs": 100,
    "batch_size": 16,
    "optimizer": "AdamW",
    "learning_rate": 0.001
  },
  "performance_summary": {
    "precision": 0.95,
    "recall": 0.93,
    "f1_score": 0.94,
    "mAP50": 0.96,
    "mAP50_95": 0.88,
    "count_error_percent": 2.8,
    "mean_absolute_error": 1.5,
    "counting_accuracy": 97.2
  }
}
```

### Text Report Example

```
Shrimp Detection Model Training Report
==================================================

Model Version: shrimp_yolo_v1.0.0_20260316_170000
Pipeline Duration: 5400.00 seconds
Training Images: 10000
Validation Images: 2000
Total Images: 12000

Training Configuration:
--------------------
Base Model: yolov8n.pt
Image Size: 1280
Epochs: 100
Batch Size: 16
Optimizer: AdamW
Learning Rate: 0.001

Performance Results:
--------------------
Precision: 0.9500
Recall: 0.9300
F1 Score: 0.9400
mAP@0.5: 0.9600
mAP@0.5:0.95: 0.8800
Count Error: 2.80%
Counting Accuracy: 97.20%

Model Weights: /path/to/models/best.pt
Exported Models: model.pt, model.onnx
```

## Advanced Usage

### Custom Pipeline Configuration

```python
# Advanced pipeline configuration
config = PipelineConfig(
    dataset_config="dataset.yaml",
    model_path="yolov8m.pt",  # Larger model
    epochs=200,
    batch_size=32,
    image_size=1280,
    optimizer="AdamW",
    learning_rate=0.001,
    early_stopping=True,
    patience=15,
    warmup_epochs=5,
    label_smoothing=0.1,
    enable_augmentation=True,
    augmentation_config={
        'enable_brightness_contrast': True,
        'enable_gaussian_blur': True,
        'enable_noise': True,
        'enable_rotation': True,
        'enable_horizontal_flip': True,
        'enable_perspective': True,
        'brightness_limit': 0.2,
        'contrast_limit': 0.2,
        'blur_limit': (1, 3),
        'noise_limit': (0, 10),
        'rotation_limit': 10.0,
        'perspective_scale': 0.05
    },
    evaluate_model=True,
    evaluation_confidence_threshold=0.5,
    evaluation_iou_threshold=0.5,
    export_model=True,
    export_formats=['pt', 'onnx', 'engine'],
    export_fp16=True,
    export_int8=False,
    output_dir="advanced_pipeline",
    save_augmentation_samples=True,
    generate_report=True
)
```

### Minimal Pipeline (Training + Evaluation Only)

```python
# Minimal pipeline configuration
config = PipelineConfig(
    dataset_config="dataset.yaml",
    model_path="yolov8n.pt",
    epochs=50,
    batch_size=8,
    image_size=640,
    enable_augmentation=False,  # Skip augmentation
    evaluate_model=True,
    export_model=False,         # Skip export for faster execution
    output_dir="minimal_pipeline"
)
```

### Multi-Stage Pipeline Control

```python
# Control individual pipeline stages
config = PipelineConfig(
    dataset_config="dataset.yaml",
    model_path="yolov8n.pt",
    epochs=100,
    # Disable specific stages
    validate_dataset=True,      # Keep dataset validation
    enable_augmentation=True,   # Keep augmentation
    evaluate_model=False,       # Skip evaluation
    export_model=True,          # Keep export
    generate_report=True        # Keep reporting
)
```

## Best Practices

### 1. Dataset Preparation

- **Validation Split**: Use appropriate train/validation split (80/20 or 70/30)
- **Label Quality**: Ensure accurate ground truth labels in YOLO format
- **Image Quality**: Use high-quality, representative images
- **Class Balance**: Ensure balanced dataset across different conditions

### 2. Pipeline Configuration

- **Model Selection**: Start with smaller models (yolov8n) for quick iteration
- **Image Size**: Use smaller sizes (640) for faster training during development
- **Epochs**: Monitor validation metrics to determine optimal epochs
- **Batch Size**: Use largest batch size your GPU can handle

### 3. Augmentation Strategy

- **Conservative Augmentation**: Start with mild augmentation parameters
- **Domain-Specific**: Focus on augmentations relevant to shrimp detection
- **Sample Inspection**: Always inspect augmentation samples for quality
- **Gradual Increase**: Gradually increase augmentation intensity

### 4. Training Optimization

- **Early Stopping**: Enable early stopping to prevent overfitting
- **Learning Rate**: Start with default learning rate, adjust based on convergence
- **Warmup**: Use warmup for stable training
- **Label Smoothing**: Consider label smoothing for regularization

### 5. Evaluation and Export

- **Evaluation Thresholds**: Use appropriate confidence and IoU thresholds
- **Export Formats**: Export to multiple formats for different deployment scenarios
- **Model Optimization**: Consider FP16/INT8 quantization for deployment
- **Performance Monitoring**: Track both detection and counting metrics

## Troubleshooting

### Common Issues

#### "Dataset validation failed"
- Check dataset.yaml path and content
- Verify train/validation directories exist
- Ensure images and labels are in correct format
- Check label-image correspondence

#### "Model loading failed"
- Verify model file path is correct
- Check if model file is corrupted
- Ensure required dependencies are installed
- Check available disk space

#### "Training failed"
- Check GPU memory availability
- Verify dataset structure and labels
- Check training configuration parameters
- Monitor training logs for specific errors

#### "Evaluation failed"
- Verify trained model weights exist
- Check evaluation dataset structure
- Ensure evaluation configuration is correct
- Check available memory for evaluation

#### "Export failed"
- Verify model weights are valid
- Check export format support
- Ensure required export dependencies are installed
- Check available disk space

### Performance Optimization

#### Slow Training
```python
# Optimize training performance
config = PipelineConfig(
    model_path="yolov8n.pt",     # Use smaller model
    image_size=640,              # Reduce image size
    batch_size=32,               # Increase batch size
    device="cuda",               # Use GPU
    half_precision=True,         # Enable FP16
    num_workers=8                # Increase workers
)
```

#### High Memory Usage
```python
# Reduce memory usage
config = PipelineConfig(
    model_path="yolov8n.pt",     # Use smaller model
    image_size=640,              # Reduce image size
    batch_size=8,                # Reduce batch size
    save_augmentation_samples=False,  # Disable sample saving
    export_model=False           # Skip export during development
)
```

## Integration with Other Components

### With Data Augmentation Pipeline

```python
# Integration with ShrimpAugmentationPipeline
from dataset.shrimp_augmentation import ShrimpAugmentationPipeline, ShrimpAugmentationConfig

# Custom augmentation configuration
augmentation_config = ShrimpAugmentationConfig(
    enable_brightness_contrast=True,
    enable_gaussian_blur=True,
    enable_noise=True,
    enable_rotation=True,
    enable_horizontal_flip=True,
    enable_perspective=True,
    image_size=(1280, 1280)
)

# Use in pipeline
config = PipelineConfig(
    dataset_config="dataset.yaml",
    enable_augmentation=True,
    augmentation_config=augmentation_config.__dict__
)
```

### With Model Evaluation

```python
# Integration with ShrimpModelEvaluator
from model.evaluator import ShrimpModelEvaluator, EvaluationConfig

# Custom evaluation configuration
evaluation_config = EvaluationConfig(
    model_path="best.pt",
    dataset_config="dataset.yaml",
    confidence_threshold=0.5,
    iou_threshold=0.5,
    device="cuda"
)

# Use in pipeline
config = PipelineConfig(
    dataset_config="dataset.yaml",
    evaluate_model=True,
    evaluation_confidence_threshold=0.5,
    evaluation_iou_threshold=0.5
)
```

### With Training Scripts

```python
# Integration with train_shrimp_detector.py
from train_shrimp_detector import ShrimpDetectionTrainer

# Use custom trainer in pipeline
config = PipelineConfig(
    dataset_config="dataset.yaml",
    model_path="yolov8n.pt",
    epochs=100,
    batch_size=16,
    optimizer="AdamW",
    learning_rate=0.001
)
```

## Conclusion

The `ShrimpTrainingPipeline` provides a complete, automated solution for shrimp detection model training. It ensures reproducible, configurable, and monitored training with comprehensive logging and reporting.

Key benefits:
- **Complete Automation**: Hands-off training from dataset validation to model export
- **Reproducible Results**: Complete metadata tracking and versioning
- **Flexible Configuration**: Extensive configuration options for different scenarios
- **Comprehensive Monitoring**: Detailed logging and performance tracking
- **Production Ready**: Multiple export formats and deployment optimization
- **Easy Integration**: Seamless integration with existing components

For additional examples and advanced usage, refer to the `examples/training_pipeline_example.py` file in the repository.