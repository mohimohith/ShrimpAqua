# Shrimp Detection Model Evaluation Guide

This guide provides comprehensive documentation for evaluating shrimp detection models using the `ShrimpModelEvaluator` class.

## Overview

The `ShrimpModelEvaluator` provides comprehensive evaluation capabilities for shrimp detection models, including both detection metrics (precision, recall, mAP) and counting error analysis. This is crucial for assessing model performance in real-world shrimp counting applications.

## Features

### Detection Metrics
- **Precision**: Ratio of true positive detections to all positive detections
- **Recall**: Ratio of true positive detections to all actual shrimp
- **F1 Score**: Harmonic mean of precision and recall
- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
- **mAP@0.5:0.95**: Mean Average Precision across IoU thresholds 0.5 to 0.95

### Counting Error Analysis
- **Count Error (percent)**: Overall percentage difference between predicted and actual counts
- **Mean Absolute Error**: Average absolute difference in counts per image
- **Root Mean Squared Error**: Square root of average squared differences
- **Counting Accuracy**: Percentage of images with correct counts

### Advanced Features
- **Per-image analysis**: Detailed error analysis for each validation image
- **Visualization**: Visual comparison of ground truth vs predicted counts
- **Comprehensive reporting**: Structured output in multiple formats
- **GPU acceleration**: Automatic GPU detection and optimization

## Quick Start

### Basic Evaluation

```python
from model.evaluator import ShrimpModelEvaluator, EvaluationConfig

# Create evaluation configuration
config = EvaluationConfig(
    model_path="best.pt",
    dataset_config="dataset.yaml",
    confidence_threshold=0.5,
    iou_threshold=0.5
)

# Create evaluator and run evaluation
evaluator = ShrimpModelEvaluator(config)
results = evaluator.evaluate_model()

# Print results
print(f"Precision: {results['detection_metrics']['precision']:.4f}")
print(f"Recall: {results['detection_metrics']['recall']:.4f}")
print(f"mAP@0.5: {results['detection_metrics']['mAP50']:.4f}")
print(f"Count Error: {results['counting_metrics']['count_error_percent']:.2f}%")
```

### Convenience Function

```python
from model.evaluator import evaluate_shrimp_model

# Quick evaluation using convenience function
results = evaluate_shrimp_model(
    model_path="best.pt",
    dataset_config="dataset.yaml",
    confidence_threshold=0.5,
    iou_threshold=0.5
)
```

### Command Line Interface

```bash
# Basic evaluation
python model/evaluator.py --model-path best.pt --dataset-config dataset.yaml

# Advanced evaluation with custom parameters
python model/evaluator.py \
    --model-path best.pt \
    --dataset-config dataset.yaml \
    --confidence-threshold 0.3 \
    --iou-threshold 0.6 \
    --save-predictions \
    --save-visualizations
```

## Configuration Options

### EvaluationConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_path` | str | `"yolov8n.pt"` | Path to trained model weights |
| `confidence_threshold` | float | `0.5` | Confidence threshold for predictions |
| `iou_threshold` | float | `0.5` | IoU threshold for matching predictions to ground truth |
| `device` | str | `"auto"` | Device for evaluation (auto, cuda, cpu) |
| `half_precision` | bool | `True` | Enable half-precision (FP16) inference |
| `dataset_config` | str | `"dataset.yaml"` | Path to dataset configuration file |
| `batch_size` | int | `16` | Batch size for evaluation |
| `image_size` | int | `1280` | Input image size for evaluation |
| `num_workers` | int | `4` | Number of data loading workers |
| `compute_counting_error` | bool | `True` | Enable counting error analysis |
| `save_predictions` | bool | `True` | Save per-image prediction results |
| `save_visualizations` | bool | `True` | Save visualization images |
| `visualization_dir` | str | `"evaluations/visualizations"` | Directory for visualization outputs |
| `output_dir` | str | `"evaluations"` | Main output directory |
| `output_format` | str | `"json"` | Output format (json, csv, both) |

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model-path` | str | Required | Path to trained model weights |
| `--dataset-config` | str | Required | Path to dataset configuration file |
| `--confidence-threshold` | float | `0.5` | Confidence threshold for evaluation |
| `--iou-threshold` | float | `0.5` | IoU threshold for evaluation |
| `--device` | str | `"auto"` | Device for evaluation |
| `--output-dir` | str | `"evaluations"` | Output directory for results |

## Evaluation Process

### 1. Model Loading

The evaluator automatically:
- Loads the specified model weights
- Configures confidence and IoU thresholds
- Detects and configures the best available device (GPU/CPU)
- Enables half-precision inference if supported
- Warms up the model for optimal performance

### 2. Detection Evaluation

Uses YOLOv8's built-in validation system to compute:
- Precision, recall, and F1 score
- mAP@0.5 and mAP@0.5:0.95
- Per-class metrics (if multi-class)
- Validation plots and visualizations

### 3. Counting Error Analysis

For each validation image:
- Loads ground truth labels from YOLO format files
- Runs inference to get predicted counts
- Computes absolute and percentage errors
- Generates visualizations showing ground truth vs predictions
- Saves detailed per-image results

### 4. Results Processing

Combines all metrics and creates:
- Structured JSON output with all results
- Detailed per-image error analysis
- Summary reports in text format
- Visualization images for manual inspection

## Output Structure

```
evaluations/evaluation_YYYYMMDD_HHMMSS/
├── evaluation_results.json          # Complete evaluation results
├── counting_errors.json             # Detailed per-image errors
├── counting_metrics.json            # Summary counting metrics
├── counting_report.txt              # Text report
├── predictions/                     # Per-image prediction files
│   ├── image1_predictions.json
│   ├── image2_predictions.json
│   └── ...
└── visualizations/                  # Counting visualization images
    ├── image1_counting_viz.jpg
    ├── image2_counting_viz.jpg
    └── ...
```

### Evaluation Results Format

```json
{
  "detection_metrics": {
    "precision": 0.94,
    "recall": 0.92,
    "f1_score": 0.93,
    "mAP50": 0.96,
    "mAP50_95": 0.88,
    "total_images": 100,
    "total_predictions": 4500,
    "total_ground_truth": 4600
  },
  "counting_metrics": {
    "count_error_percent": 3.1,
    "mean_absolute_error": 2.5,
    "root_mean_squared_error": 3.2,
    "counting_accuracy": 94.5,
    "total_images_processed": 100,
    "total_ground_truth_count": 4600,
    "total_predicted_count": 4458
  },
  "evaluation_summary": {
    "total_evaluation_time": 120.5,
    "model_path": "best.pt",
    "confidence_threshold": 0.5,
    "iou_threshold": 0.5,
    "device": "cuda"
  }
}
```

### Per-Image Error Format

```json
[
  {
    "image_name": "image001.jpg",
    "predicted_count": 45,
    "ground_truth_count": 47,
    "absolute_error": 2,
    "squared_error": 4,
    "percent_error": 4.26
  },
  {
    "image_name": "image002.jpg",
    "predicted_count": 32,
    "ground_truth_count": 32,
    "absolute_error": 0,
    "squared_error": 0,
    "percent_error": 0.0
  }
]
```

## Counting Error Analysis

### Error Metrics

**Count Error (percent):**
```python
count_error_percent = abs(total_predicted - total_ground_truth) / total_ground_truth * 100
```

**Mean Absolute Error (MAE):**
```python
mae = sum(abs(predicted_i - ground_truth_i) for i in images) / num_images
```

**Root Mean Squared Error (RMSE):**
```python
rmse = sqrt(sum((predicted_i - ground_truth_i)^2 for i in images) / num_images)
```

**Counting Accuracy:**
```python
counting_accuracy = (correct_count_images / total_images) * 100
```

### Interpretation Guidelines

- **Count Error < 5%**: Excellent performance for commercial applications
- **Count Error 5-10%**: Good performance, suitable for most applications
- **Count Error 10-20%**: Acceptable for rough estimates
- **Count Error > 20%**: Needs model improvement

- **MAE < 2**: Excellent counting accuracy
- **MAE 2-5**: Good counting accuracy
- **MAE > 5**: May need model tuning

## Advanced Usage

### Custom Thresholds

```python
# Evaluate with different confidence thresholds
thresholds = [0.3, 0.5, 0.7, 0.9]
results = {}

for threshold in thresholds:
    config = EvaluationConfig(
        model_path="best.pt",
        dataset_config="dataset.yaml",
        confidence_threshold=threshold,
        iou_threshold=0.5
    )
    evaluator = ShrimpModelEvaluator(config)
    results[threshold] = evaluator.evaluate_model()
    evaluator.cleanup()

# Find optimal threshold
best_threshold = max(results.keys(), key=lambda t: results[t]['counting_metrics']['counting_accuracy'])
print(f"Best threshold: {best_threshold}")
```

### Multi-Model Comparison

```python
models = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
model_results = {}

for model_path in models:
    config = EvaluationConfig(
        model_path=model_path,
        dataset_config="dataset.yaml",
        confidence_threshold=0.5
    )
    evaluator = ShrimpModelEvaluator(config)
    model_results[model_path] = evaluator.evaluate_model()
    evaluator.cleanup()

# Compare models
for model_path, result in model_results.items():
    metrics = result['counting_metrics']
    print(f"{model_path}: {metrics['count_error_percent']:.2f}% error, {metrics['counting_accuracy']:.2f}% accuracy")
```

### Custom Evaluation Pipeline

```python
# Custom evaluation with specific parameters
config = EvaluationConfig(
    model_path="best.pt",
    dataset_config="dataset.yaml",
    confidence_threshold=0.3,  # Lower threshold for more detections
    iou_threshold=0.6,         # Higher IoU for stricter matching
    device="cuda",
    half_precision=True,
    compute_counting_error=True,
    save_predictions=True,
    save_visualizations=True,
    output_dir="custom_evaluation"
)

evaluator = ShrimpModelEvaluator(config)

# Load model
if not evaluator.load_model():
    raise RuntimeError("Failed to load model")

# Evaluate detection metrics only
detection_metrics = evaluator.evaluate_detection()

# Compute counting error only
counting_metrics = evaluator.compute_count_error()

# Custom processing of results
print(f"Detection F1 Score: {detection_metrics.f1_score:.4f}")
print(f"Counting MAE: {counting_metrics['mean_absolute_error']:.2f}")

# Cleanup
evaluator.cleanup()
```

## Best Practices

### 1. Dataset Preparation

- **Validation Split**: Use appropriate train/validation split (80/20 or 70/30)
- **Label Quality**: Ensure accurate ground truth labels
- **Image Quality**: Use high-quality, representative validation images
- **Class Balance**: Ensure validation set represents real-world distribution

### 2. Threshold Selection

- **Confidence Threshold**: Start with 0.5, adjust based on precision/recall needs
- **IoU Threshold**: Use 0.5 for general evaluation, 0.7 for strict matching
- **Multi-Threshold**: Evaluate multiple thresholds to find optimal balance

### 3. Evaluation Metrics

- **Detection Metrics**: Focus on mAP@0.5 for general detection performance
- **Counting Metrics**: Prioritize count error percent for commercial applications
- **Per-Image Analysis**: Review detailed errors to identify systematic issues
- **Visualization**: Use visualizations to understand failure modes

### 4. Performance Optimization

- **GPU Usage**: Always use GPU for faster evaluation
- **Batch Size**: Use largest batch size your GPU can handle
- **Half Precision**: Enable FP16 for faster inference if supported
- **Warmup**: Allow model warmup for consistent timing

### 5. Error Analysis

- **Systematic Errors**: Look for patterns in counting errors
- **Image Quality**: Correlate errors with image quality issues
- **Shrimp Density**: Analyze performance at different shrimp densities
- **Environmental Factors**: Consider lighting, water clarity, etc.

## Troubleshooting

### Common Issues

#### "CUDA out of memory"
```python
# Reduce batch size or image size
config = EvaluationConfig(
    model_path="best.pt",
    dataset_config="dataset.yaml",
    batch_size=8,        # Reduce batch size
    image_size=640       # Reduce image size
)
```

#### "No validation images found"
- Check dataset configuration paths
- Verify validation directory exists and contains images
- Ensure image files have supported extensions (.jpg, .png, .jpeg)

#### "Model loading failed"
- Verify model file path is correct
- Check if model file is corrupted
- Ensure required dependencies are installed

#### "Poor counting accuracy"
- Try different confidence thresholds
- Check label quality in validation set
- Consider model retraining with more diverse data
- Analyze failure cases using visualizations

### Performance Issues

#### Slow Evaluation
```python
# Enable optimizations
config = EvaluationConfig(
    model_path="best.pt",
    dataset_config="dataset.yaml",
    device="cuda",           # Use GPU
    half_precision=True,     # Enable FP16
    batch_size=32,           # Increase batch size
    num_workers=8            # Increase workers
)
```

#### High Memory Usage
```python
# Reduce memory usage
config = EvaluationConfig(
    model_path="best.pt",
    dataset_config="dataset.yaml",
    batch_size=4,            # Reduce batch size
    image_size=640,          # Reduce image size
    num_workers=2,           # Reduce workers
    save_visualizations=False # Disable visualizations
)
```

## Integration with Training Pipeline

### Automated Evaluation

```python
# Evaluate model after training
def evaluate_after_training(model_path, dataset_config):
    results = evaluate_shrimp_model(
        model_path=model_path,
        dataset_config=dataset_config,
        confidence_threshold=0.5
    )
    
    # Log results
    print(f"Training completed. Evaluation results:")
    print(f"  Precision: {results['detection_metrics']['precision']:.4f}")
    print(f"  Recall: {results['detection_metrics']['recall']:.4f}")
    print(f"  Count Error: {results['counting_metrics']['count_error_percent']:.2f}%")
    
    # Save results
    with open("training_evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
    
    return results
```

### Model Selection

```python
# Select best model based on counting accuracy
def select_best_model(model_paths, dataset_config):
    best_model = None
    best_accuracy = 0
    
    for model_path in model_paths:
        results = evaluate_shrimp_model(
            model_path=model_path,
            dataset_config=dataset_config
        )
        accuracy = results['counting_metrics']['counting_accuracy']
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model_path
    
    print(f"Best model: {best_model} with {best_accuracy:.2f}% counting accuracy")
    return best_model
```

## Conclusion

The `ShrimpModelEvaluator` provides comprehensive evaluation capabilities essential for developing robust shrimp detection models. By combining detection metrics with counting error analysis, it enables thorough assessment of model performance for real-world applications.

Key benefits:
- **Comprehensive Metrics**: Both detection and counting evaluation
- **Detailed Analysis**: Per-image error analysis and visualization
- **Flexible Configuration**: Customizable thresholds and parameters
- **Production Ready**: GPU acceleration and optimized performance
- **Easy Integration**: Simple API and command-line interface

For additional examples and advanced usage, refer to the `examples/evaluate_shrimp_model_example.py` file in the repository.