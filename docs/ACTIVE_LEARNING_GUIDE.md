# Active Learning Pipeline Guide

This guide explains how to use the Active Learning Pipeline to automatically improve shrimp detection dataset quality with minimal manual labeling effort. The pipeline implements an iterative process that identifies uncertain predictions, sends them for review, and continuously improves the model.

## Overview

The Active Learning Pipeline implements the following workflow:

1. **Train Initial Model**: Start with an initial shrimp detection model
2. **Auto-Label New Data**: Use the model to label new unlabeled images
3. **Identify Uncertain Images**: Select images with low-confidence or ambiguous detections
4. **Send for Manual Review**: Use annotation correction tools to fix uncertain images
5. **Update Dataset**: Add corrected images to the training dataset
6. **Retrain Model**: Train improved model with expanded dataset
7. **Repeat**: Continue until convergence or maximum iterations

## Key Benefits

- **Reduced Labeling Effort**: Focus human annotation on the most uncertain cases
- **Improved Model Performance**: Targeted data collection improves accuracy
- **Quality Insights**: Understand model uncertainty and data quality issues
- **Continuous Improvement**: Enable ongoing model enhancement in production
- **Cost Efficiency**: Maximize labeling budget impact

## Installation Requirements

The active learning pipeline requires several dependencies:

```bash
pip install opencv-python numpy scikit-learn matplotlib
```

Additionally, ensure you have the core shrimp detection system dependencies installed.

## Quick Start

### Basic Usage

```python
from tools.active_learning_pipeline import ActiveLearningPipeline, ActiveLearningConfig

# Create configuration
config = ActiveLearningConfig(
    max_iterations=10,
    confidence_threshold=0.5,
    max_uncertain_images=100
)

# Initialize pipeline
pipeline = ActiveLearningPipeline(config)

# Run pipeline
results = pipeline.run_pipeline(
    initial_training_data="./data/initial_training",
    unlabeled_data="./data/unlabeled"
)

print(f"Best mAP achieved: {results['best_mAP']:.4f}")
print(f"Dataset grew to: {results['total_training_images']} images")
```

### Convenience Function

```python
from tools.active_learning_pipeline import run_active_learning_pipeline

results = run_active_learning_pipeline(
    initial_training_data="./data/initial_training",
    unlabeled_data="./data/unlabeled",
    config=config
)
```

### Command Line Usage

```bash
python tools/active_learning_pipeline.py \
    --initial-data ./data/initial_training \
    --unlabeled-data ./data/unlabeled \
    --max-iterations 10 \
    --confidence-threshold 0.5 \
    --output-dir ./active_learning_results
```

## Configuration Options

### ActiveLearningConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `initial_model_path` | str | "./models/initial_shrimp_detector.pt" | Path to initial model |
| `working_model_path` | str | "./models/active_learning_model.pt" | Path to working model |
| `best_model_path` | str | "./models/best_active_learning_model.pt" | Path to best model |
| `unlabeled_data_dir` | str | "./data/unlabeled" | Directory with unlabeled images |
| `training_data_dir` | str | "./data/training" | Directory for training data |
| `validation_data_dir` | str | "./data/validation" | Directory for validation data |
| `uncertain_data_dir` | str | "./data/uncertain" | Directory for uncertain images |
| `corrected_data_dir` | str | "./data/corrected" | Directory for corrected images |
| `backup_data_dir` | str | "./data/backup" | Directory for backups |
| `confidence_threshold` | float | 0.5 | Low confidence threshold for uncertainty |
| `overlap_threshold` | float | 0.7 | High overlap threshold for uncertainty |
| `density_threshold` | int | 50 | High density threshold (shrimp count) |
| `max_uncertain_images` | int | 100 | Max images to send for review per iteration |
| `epochs_per_iteration` | int | 50 | Training epochs per iteration |
| `batch_size` | int | 16 | Training batch size |
| `learning_rate` | float | 0.001 | Training learning rate |
| `validation_split` | float | 0.2 | Validation split ratio |
| `max_iterations` | int | 10 | Maximum number of iterations |
| `min_improvement_threshold` | float | 0.01 | Minimum mAP improvement to continue |
| `auto_review` | bool | False | Enable automatic review mode |
| `log_progress` | bool | True | Enable detailed logging |
| `save_intermediate_models` | bool | True | Save models after each iteration |
| `backup_datasets` | bool | True | Backup datasets after each iteration |

### Selection Criteria Configuration

The pipeline uses three main criteria to identify uncertain images:

#### 1. Low Confidence Threshold

Images with detections having confidence scores below the threshold are considered uncertain.

```python
config.confidence_threshold = 0.5  # Detections below 50% confidence are uncertain
```

**Impact**: Lower thresholds select more images but may include false positives.

#### 2. High Overlap Threshold

Images where bounding boxes have high IoU overlap are considered uncertain due to potential double-counting or occlusion issues.

```python
config.overlap_threshold = 0.7  # Bounding boxes with >70% overlap are uncertain
```

**Impact**: Lower thresholds select more overlapping cases but may flag legitimate dense scenes.

#### 3. High Density Threshold

Images with very high shrimp density may be challenging to annotate correctly.

```python
config.density_threshold = 50  # Images with >50 shrimp are considered uncertain
```

**Impact**: Adjust based on typical shrimp density in your use case.

## Pipeline Workflow

### Phase 1: Initial Setup and Training

1. **Dataset Setup**: Copy initial training data to working directory
2. **Validation**: Validate initial dataset quality using DatasetValidator
3. **Initial Training**: Train the initial model on the provided dataset
4. **Evaluation**: Evaluate model performance on validation set

```python
# Pipeline automatically handles this phase
initial_stats = pipeline._train_initial_model()
```

### Phase 2: Iterative Active Learning

For each iteration:

#### Step 1: Auto-Label New Data

```python
# Automatically performed by pipeline
auto_labeled_dir = pipeline._auto_label_new_data(unlabeled_data)
```

- Uses current model to detect shrimp in unlabeled images
- Generates YOLO format labels with confidence scores
- Saves both images and labels to uncertain data directory

#### Step 2: Select Uncertain Images

```python
# Automatically performed by pipeline
uncertain_images = pipeline._select_uncertain_images(auto_labeled_dir)
```

**Uncertainty Calculation**:

```python
def calculate_uncertainty_metrics(image_path, label_path):
    # Read detections from auto-labeled data
    detections = read_detections(label_path)
    
    # Calculate low confidence score (average of low-confidence detections)
    low_conf_detections = [d for d in detections if d['confidence'] < confidence_threshold]
    low_conf_score = np.mean([d['confidence'] for d in low_conf_detections]) if low_conf_detections else 1.0
    
    # Calculate high overlap score (average IoU of overlapping detections)
    high_overlap_detections = calculate_overlap_scores(detections)
    high_overlap_score = np.mean([d['overlap_ratio'] for d in high_overlap_detections]) if high_overlap_detections else 0.0
    
    # Calculate shrimp density score
    shrimp_density = len(detections)
    density_score = min(shrimp_density / density_threshold, 1.0)
    
    # Combine scores into overall uncertainty
    overall_uncertainty = (
        (1.0 - low_conf_score) * 0.4 +  # Low confidence contributes to uncertainty
        high_overlap_score * 0.3 +       # High overlap contributes to uncertainty
        density_score * 0.3              # High density might indicate uncertainty
    )
    
    return overall_uncertainty
```

#### Step 3: Send for Manual Review

```python
# Automatically performed by pipeline
corrected_images = pipeline._send_for_manual_review(uncertain_images)
```

**Review Modes**:

1. **Auto-Review Mode** (`auto_review=True`):
   - Automatically corrects obvious label issues
   - Fixes out-of-bounds coordinates
   - Removes duplicate or malformed annotations
   - Faster but less thorough

2. **Manual Review Mode** (`auto_review=False`):
   - Uses AnnotationCorrectionTool for interactive review
   - Human annotator reviews and corrects each uncertain image
   - More accurate but requires human intervention

#### Step 4: Update Dataset

```python
# Automatically performed by pipeline
pipeline._update_dataset(corrected_images)
```

- Copies corrected images and labels to training dataset
- Backs up current dataset before updates (if enabled)
- Maintains dataset integrity and versioning

#### Step 5: Retrain Model

```python
# Automatically performed by pipeline
pipeline._retrain_model()
```

- Trains model with expanded dataset
- Uses same training parameters as initial training
- Updates working model with new weights

#### Step 6: Evaluate Improved Model

```python
# Automatically performed by pipeline
evaluation_results = pipeline.evaluator.evaluate(validation_data_dir)
```

- Evaluates model on validation set
- Calculates mAP, mAP50, mAP75 metrics
- Compares performance to previous iteration

### Phase 3: Convergence Detection and Finalization

The pipeline stops when:

1. **Maximum iterations reached**: `current_iteration >= max_iterations`
2. **No significant improvement**: `improvement < min_improvement_threshold`
3. **Convergence counter**: No improvement for 3 consecutive iterations

```python
def _check_convergence(self):
    if self.convergence_counter >= 3:
        logger.info("No improvement for 3 iterations, considering converged")
        return True
    
    current_stats = self.stats_history[-1]
    if abs(current_stats.improvement_since_last) < self.config.min_improvement_threshold:
        logger.info(f"Improvement {current_stats.improvement_since_last:.6f} below threshold")
        return True
    
    return False
```

## Usage Examples

### Example 1: Basic Active Learning

```python
from tools.active_learning_pipeline import ActiveLearningPipeline, ActiveLearningConfig

# Basic configuration
config = ActiveLearningConfig(
    max_iterations=5,
    confidence_threshold=0.6,
    max_uncertain_images=50,
    epochs_per_iteration=25
)

# Initialize and run pipeline
pipeline = ActiveLearningPipeline(config)
results = pipeline.run_pipeline(
    initial_training_data="./data/initial_training",
    unlabeled_data="./data/unlabeled"
)

# Print results
print(f"Iterations completed: {results['total_iterations']}")
print(f"Best mAP: {results['best_mAP']:.4f}")
print(f"Dataset growth: {results['total_training_images']} images")
```

### Example 2: Advanced Configuration

```python
# Advanced configuration for production use
config = ActiveLearningConfig(
    # Model paths
    initial_model_path="./models/production_initial.pt",
    working_model_path="./models/production_working.pt",
    best_model_path="./models/production_best.pt",
    
    # Data paths
    unlabeled_data_dir="./data/production/unlabeled",
    training_data_dir="./data/production/training",
    validation_data_dir="./data/production/validation",
    uncertain_data_dir="./data/production/uncertain",
    corrected_data_dir="./data/production/corrected",
    backup_data_dir="./data/production/backup",
    
    # Selection criteria (tuned for production)
    confidence_threshold=0.4,    # More aggressive selection
    overlap_threshold=0.6,       # Lower overlap threshold
    density_threshold=100,       # Higher density threshold
    max_uncertain_images=200,    # More images per iteration
    
    # Training parameters
    epochs_per_iteration=50,
    batch_size=32,
    learning_rate=0.001,
    validation_split=0.15,
    
    # Pipeline control
    max_iterations=20,
    min_improvement_threshold=0.005,  # Very small improvements accepted
    auto_review=False,                # Manual review for production quality
    
    # Logging and monitoring
    log_progress=True,
    save_intermediate_models=True,
    backup_datasets=True
)

# Run with advanced configuration
pipeline = ActiveLearningPipeline(config)
results = pipeline.run_pipeline("./data/production/initial", "./data/production/unlabeled")
```

### Example 3: Integration with Training Pipeline

```python
from tools.active_learning_pipeline import run_active_learning_pipeline
from model.trainer import Trainer
from model.evaluator import Evaluator

def active_learning_with_custom_training(initial_data, unlabeled_data, model_config):
    """Custom active learning with specialized training configuration."""
    
    # Create active learning configuration
    config = ActiveLearningConfig(
        max_iterations=8,
        confidence_threshold=0.55,
        max_uncertain_images=75
    )
    
    # Run active learning pipeline
    results = run_active_learning_pipeline(
        initial_training_data=initial_data,
        unlabeled_data=unlabeled_data,
        config=config
    )
    
    # Load final best model for additional training if needed
    if results['best_mAP'] < 0.95:  # Continue training if not good enough
        print("Model performance acceptable, consider additional fine-tuning")
        
        # Load best model and continue training with specialized config
        trainer = Trainer(model_config)
        trainer.train(config.backup_data_dir, epochs=100)  # Additional fine-tuning
        
        # Evaluate final model
        evaluator = Evaluator(trainer.model)
        final_results = evaluator.evaluate("./data/validation")
        print(f"Final model mAP: {final_results['mAP']:.4f}")
    
    return results

# Usage
model_config = {
    'model_path': './models/final_shrimp_detector.pt',
    'image_size': [640, 640],
    'batch_size': 16,
    'epochs': 100,
    'learning_rate': 0.0001
}

results = active_learning_with_custom_training("./data/initial", "./data/unlabeled", model_config)
```

### Example 4: Monitoring and Analysis

```python
from tools.active_learning_pipeline import ActiveLearningPipeline
import matplotlib.pyplot as plt
import json

def monitor_active_learning_progress(initial_data, unlabeled_data):
    """Monitor and visualize active learning progress."""
    
    config = ActiveLearningConfig(
        max_iterations=10,
        confidence_threshold=0.5,
        log_progress=True,
        save_intermediate_models=True,
        backup_datasets=True
    )
    
    pipeline = ActiveLearningPipeline(config)
    results = pipeline.run_pipeline(initial_data, unlabeled_data)
    
    # Load and analyze statistics
    stats_history = []
    for i in range(results['total_iterations'] + 1):
        stats_file = Path(config.backup_data_dir) / f"iteration_{i}_stats.json"
        if stats_file.exists():
            with open(stats_file, 'r') as f:
                stats_history.append(json.load(f))
    
    # Create visualization
    iterations = list(range(len(stats_history)))
    mAP_values = [stats['model_mAP'] for stats in stats_history]
    training_images = [stats['total_training_images'] for stats in stats_history]
    uncertain_selected = [stats['uncertain_images_selected'] for stats in stats_history]
    corrected_added = [stats['corrected_images_added'] for stats in stats_history]
    
    # Plot results
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Model performance
    ax1.plot(iterations, mAP_values, 'b-o', linewidth=2, markersize=6)
    ax1.set_title('Model Performance (mAP)')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('mAP')
    ax1.grid(True, alpha=0.3)
    
    # Dataset growth
    ax2.plot(iterations, training_images, 'g-o', linewidth=2, markersize=6)
    ax2.set_title('Dataset Growth')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Training Images')
    ax2.grid(True, alpha=0.3)
    
    # Selection efficiency
    ax3.bar(iterations, uncertain_selected, alpha=0.7, label='Selected for Review')
    ax3.bar(iterations, corrected_added, alpha=0.7, label='Added to Training')
    ax3.set_title('Selection and Correction Efficiency')
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('Images')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Improvement per iteration
    improvements = [0] + [stats['improvement_since_last'] for stats in stats_history[1:]]
    ax4.plot(iterations, improvements, 'r-o', linewidth=2, markersize=6)
    ax4.set_title('Improvement per Iteration')
    ax4.set_xlabel('Iteration')
    ax4.set_ylabel('mAP Improvement')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./active_learning_progress.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results

# Usage
results = monitor_active_learning_progress("./data/initial", "./data/unlabeled")
```

## Best Practices

### 1. Initial Dataset Quality

- **Start with high-quality data**: Initial training data should be well-annotated
- **Validate thoroughly**: Use DatasetValidator before starting active learning
- **Ensure diversity**: Include various shrimp sizes, orientations, and backgrounds

### 2. Selection Criteria Tuning

- **Confidence threshold**: Start with 0.5, adjust based on model performance
- **Overlap threshold**: Start with 0.7, lower for dense scenes
- **Density threshold**: Set based on typical shrimp density in your use case
- **Max uncertain images**: Balance between review effort and improvement potential

### 3. Review Strategy

- **Auto-review for large datasets**: Use for initial filtering of obvious issues
- **Manual review for critical applications**: Essential for high-precision requirements
- **Quality control**: Randomly sample reviewed images for quality assurance

### 4. Training Configuration

- **Consistent parameters**: Use same training parameters across iterations
- **Validation monitoring**: Track validation performance to detect overfitting
- **Model saving**: Always save intermediate models for rollback capability

### 5. Monitoring and Analysis

- **Track metrics**: Monitor mAP, dataset growth, and selection efficiency
- **Visualize progress**: Create plots to understand improvement patterns
- **Analyze failures**: Review images that consistently cause issues

### 6. Production Deployment

- **Backup strategy**: Always backup datasets and models before updates
- **Gradual rollout**: Deploy improved models gradually to monitor performance
- **Continuous monitoring**: Set up monitoring for model performance in production

## Troubleshooting

### Common Issues

**"No images found for uncertainty selection"**:
- Check that auto-labeling completed successfully
- Verify unlabeled data directory contains images
- Ensure model is working correctly

**"Convergence reached too early"**:
- Lower `min_improvement_threshold` to accept smaller improvements
- Increase `max_iterations` to allow more iterations
- Check if selection criteria are too restrictive

**"Model performance degrades"**:
- Review corrected annotations for quality issues
- Check for overfitting with validation set performance
- Consider reducing learning rate or adding regularization

**"Pipeline runs too slowly"**:
- Reduce `max_uncertain_images` to process fewer images per iteration
- Use auto-review mode instead of manual review
- Optimize training parameters (smaller batch size, fewer epochs)

### Performance Optimization

1. **Memory Management**:
   - Process large datasets in batches
   - Clear intermediate results after each iteration
   - Use appropriate image sizes for your hardware

2. **Training Speed**:
   - Use GPU acceleration if available
   - Optimize batch size for your hardware
   - Consider mixed precision training

3. **Review Efficiency**:
   - Use auto-review for obvious issues
   - Prioritize high-impact uncertain images
   - Implement quality control sampling

## Integration with Existing Tools

### Dataset Validator Integration

```python
from tools.dataset_validator import validate_dataset
from tools.active_learning_pipeline import ActiveLearningPipeline

def validate_before_active_learning(training_data_dir):
    """Validate dataset before starting active learning."""
    results = validate_dataset(
        images_dir=f"{training_data_dir}/images",
        labels_dir=f"{training_data_dir}/labels",
        image_size=(640, 640)
    )
    
    if len(results.missing_labels) > 0 or len(results.corrupted_images) > 0:
        print("⚠️  Critical issues found in initial dataset")
        print("Please fix these issues before starting active learning")
        return False
    
    print("✅ Initial dataset validation passed")
    return True

# Usage
if validate_before_active_learning("./data/initial_training"):
    pipeline = ActiveLearningPipeline(config)
    results = pipeline.run_pipeline("./data/initial_training", "./data/unlabeled")
```

### Annotation Tool Integration

```python
from tools.annotation_correction_tool import AnnotationCorrectionTool
from tools.active_learning_pipeline import ActiveLearningPipeline

def custom_review_process(uncertain_images, pipeline):
    """Custom review process using annotation correction tool."""
    
    # Initialize annotation tool with pipeline directories
    annotation_tool = AnnotationCorrectionTool(
        images_dir=pipeline.config.uncertain_data_dir + "/images",
        labels_dir=pipeline.config.uncertain_data_dir + "/labels",
        output_dir=pipeline.config.corrected_data_dir,
        image_size=(640, 640)
    )
    
    corrected_images = []
    for image_path in uncertain_images:
        try:
            # Load and review image
            image_file = Path(image_path).name
            annotation_tool.load_image(image_file)
            annotation_tool.display_annotations()
            
            # Custom review logic here
            # For example, only correct images with specific criteria
            
            # Save corrected annotations
            label_file = Path(image_path).with_suffix('.txt').name
            annotation_tool.save_annotations(image_file, label_file)
            corrected_images.append(image_path)
            
        except Exception as e:
            print(f"Failed to review {image_file}: {e}")
    
    return corrected_images

# Override pipeline's review method
pipeline._send_for_manual_review = lambda images: custom_review_process(images, pipeline)
```

## Return Values and Statistics

### Final Results Structure

```python
final_results = {
    'total_iterations': 8,                    # Number of completed iterations
    'best_mAP': 0.8542,                       # Best mAP achieved
    'final_mAP': 0.8491,                      # Final mAP (may be lower than best)
    'total_training_images': 1250,            # Final dataset size
    'total_training_labels': 1250,            # Final label count
    'cumulative_training_time': 1250.5,       # Total training time in seconds
    'improvement_history': [0.0, 0.023, 0.015, ...],  # mAP improvement per iteration
    'mAP_history': [0.725, 0.748, 0.763, ...],        # mAP per iteration
    'dataset_growth': [500, 650, 800, ...]            # Training images per iteration
}
```

### Iteration Statistics

Each iteration generates detailed statistics:

```python
iteration_stats = {
    'iteration': 3,                           # Iteration number
    'total_training_images': 850,             # Current dataset size
    'total_training_labels': 850,             # Current label count
    'uncertain_images_selected': 45,          # Images sent for review
    'corrected_images_added': 38,             # Images successfully corrected
    'model_mAP': 0.792,                       # Current model mAP
    'model_mAP50': 0.915,                     # mAP at IoU=0.5
    'model_mAP75': 0.823,                     # mAP at IoU=0.75
    'improvement_since_last': 0.012,          # mAP improvement from last iteration
    'cumulative_training_time': 850.2,        # Total training time so far
    'selection_time': 15.3,                   # Time spent on uncertainty selection
    'correction_time': 120.5,                 # Time spent on corrections
    'training_time': 714.4                    # Time spent on model training
}
```

## Conclusion

The Active Learning Pipeline provides a powerful framework for automatically improving shrimp detection datasets with minimal manual labeling effort. By intelligently selecting uncertain images for review and iteratively improving the model, it enables continuous dataset enhancement and model performance improvement.

Key advantages include:
- **Efficiency**: Focuses human annotation effort on the most valuable cases
- **Quality**: Maintains high annotation quality through targeted review
- **Flexibility**: Configurable for different use cases and requirements
- **Monitoring**: Comprehensive logging and statistics for process understanding
- **Integration**: Works seamlessly with existing shrimp detection tools

For additional help or to report issues, refer to the main project documentation or contact the development team.