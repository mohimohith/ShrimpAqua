#!/usr/bin/env python3
"""
Example script demonstrating how to use the ShrimpModelEvaluator.

This script shows various ways to evaluate shrimp detection models,
including detection metrics and counting error analysis.
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Add current directory to path to import modules
sys.path.insert(0, '.')

from model.evaluator import ShrimpModelEvaluator, EvaluationConfig, evaluate_shrimp_model


def create_sample_evaluation_data():
    """Create sample evaluation data for demonstration."""
    print("Creating sample evaluation data...")
    
    # Create sample dataset structure for evaluation
    eval_dataset_dir = Path("sample_evaluation_dataset")
    eval_dataset_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    (eval_dataset_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (eval_dataset_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    
    # Create sample dataset.yaml for evaluation
    dataset_yaml = eval_dataset_dir / "dataset.yaml"
    with open(dataset_yaml, 'w') as f:
        f.write("""# Sample dataset configuration for evaluation
path: ./sample_evaluation_dataset

# Validation dataset path (relative to 'path')
val: images/val

# Class names
names:
  0: shrimp
""")
    
    print(f"Sample evaluation dataset created at: {eval_dataset_dir}")
    print(f"Dataset configuration: {dataset_yaml}")
    return eval_dataset_dir


def run_basic_evaluation(model_path, dataset_path):
    """Run basic evaluation with default parameters."""
    print("\n" + "="*60)
    print("BASIC EVALUATION EXAMPLE")
    print("="*60)
    print("Running basic evaluation with default parameters...")
    
    try:
        # Create evaluation configuration
        config = EvaluationConfig(
            model_path=model_path,
            dataset_config=str(dataset_path / "dataset.yaml"),
            confidence_threshold=0.5,
            iou_threshold=0.5
        )
        
        # Create evaluator
        evaluator = ShrimpModelEvaluator(config)
        
        # Load model
        if not evaluator.load_model():
            print("Failed to load model. Please provide a valid model path.")
            return None
        
        # Evaluate detection metrics
        print("Evaluating detection metrics...")
        detection_metrics = evaluator.evaluate_detection()
        print(f"Detection evaluation completed: {detection_metrics.total_images} images processed")
        
        # Compute counting error
        print("Computing counting error metrics...")
        counting_metrics = evaluator.compute_count_error()
        print(f"Counting error analysis completed: {counting_metrics.get('total_images_processed', 0)} images processed")
        
        # Combine results
        results = {
            'detection_metrics': {
                'precision': detection_metrics.precision,
                'recall': detection_metrics.recall,
                'f1_score': detection_metrics.f1_score,
                'mAP50': detection_metrics.mAP50,
                'mAP50_95': detection_metrics.mAP50_95
            },
            'counting_metrics': counting_metrics
        }
        
        # Print results
        print("\nEvaluation Results:")
        print("-" * 40)
        print("Detection Metrics:")
        print(f"  Precision: {results['detection_metrics']['precision']:.4f}")
        print(f"  Recall: {results['detection_metrics']['recall']:.4f}")
        print(f"  F1 Score: {results['detection_metrics']['f1_score']:.4f}")
        print(f"  mAP@0.5: {results['detection_metrics']['mAP50']:.4f}")
        print(f"  mAP@0.5:0.95: {results['detection_metrics']['mAP50_95']:.4f}")
        print("\nCounting Metrics:")
        print(f"  Count Error (percent): {results['counting_metrics'].get('count_error_percent', 0):.2f}%")
        print(f"  Mean Absolute Error: {results['counting_metrics'].get('mean_absolute_error', 0):.2f}")
        print(f"  Root Mean Squared Error: {results['counting_metrics'].get('root_mean_squared_error', 0):.2f}")
        print(f"  Counting Accuracy: {results['counting_metrics'].get('counting_accuracy', 0):.2f}%")
        
        # Cleanup
        evaluator.cleanup()
        
        return results
        
    except Exception as e:
        print(f"Basic evaluation failed: {e}")
        return None


def run_advanced_evaluation(model_path, dataset_path):
    """Run advanced evaluation with custom parameters."""
    print("\n" + "="*60)
    print("ADVANCED EVALUATION EXAMPLE")
    print("="*60)
    print("Running advanced evaluation with custom parameters...")
    
    try:
        # Create evaluation configuration with custom parameters
        config = EvaluationConfig(
            model_path=model_path,
            dataset_config=str(dataset_path / "dataset.yaml"),
            confidence_threshold=0.3,  # Lower threshold for more detections
            iou_threshold=0.6,         # Higher IoU threshold for stricter matching
            device="auto",
            half_precision=True,
            compute_counting_error=True,
            save_predictions=True,
            save_visualizations=True,
            output_dir="advanced_evaluations"
        )
        
        # Create evaluator
        evaluator = ShrimpModelEvaluator(config)
        
        # Load model
        if not evaluator.load_model():
            print("Failed to load model. Please provide a valid model path.")
            return None
        
        # Run comprehensive evaluation
        print("Running comprehensive model evaluation...")
        results = evaluator.evaluate_model()
        
        # Print summary
        print("\nAdvanced Evaluation Results:")
        print("-" * 40)
        detection_metrics = results['detection_metrics']
        counting_metrics = results['counting_metrics']
        
        print("Detection Metrics:")
        print(f"  Precision: {detection_metrics['precision']:.4f}")
        print(f"  Recall: {detection_metrics['recall']:.4f}")
        print(f"  F1 Score: {detection_metrics['f1_score']:.4f}")
        print(f"  mAP@0.5: {detection_metrics['mAP50']:.4f}")
        print(f"  mAP@0.5:0.95: {detection_metrics['mAP50_95']:.4f}")
        print("\nCounting Metrics:")
        print(f"  Count Error (percent): {counting_metrics.get('count_error_percent', 0):.2f}%")
        print(f"  Mean Absolute Error: {counting_metrics.get('mean_absolute_error', 0):.2f}")
        print(f"  Root Mean Squared Error: {counting_metrics.get('root_mean_squared_error', 0):.2f}")
        print(f"  Counting Accuracy: {counting_metrics.get('counting_accuracy', 0):.2f}%")
        print(f"  Total Images Processed: {counting_metrics.get('total_images_processed', 0)}")
        print(f"  Total Ground Truth Count: {counting_metrics.get('total_ground_truth_count', 0)}")
        print(f"  Total Predicted Count: {counting_metrics.get('total_predicted_count', 0)}")
        
        print(f"\nDetailed results saved to: {results['evaluation_summary']['output_dir']}")
        print("Files created:")
        print("  - evaluation_results.json (complete results)")
        print("  - counting_errors.json (detailed per-image errors)")
        print("  - counting_metrics.json (summary metrics)")
        print("  - counting_report.txt (text report)")
        print("  - predictions/ (per-image prediction files)")
        print("  - visualizations/ (counting visualization images)")
        
        # Cleanup
        evaluator.cleanup()
        
        return results
        
    except Exception as e:
        print(f"Advanced evaluation failed: {e}")
        return None


def run_convenience_evaluation(model_path, dataset_path):
    """Run evaluation using the convenience function."""
    print("\n" + "="*60)
    print("CONVENIENCE FUNCTION EXAMPLE")
    print("="*60)
    print("Running evaluation using convenience function...")
    
    try:
        # Use convenience function for quick evaluation
        results = evaluate_shrimp_model(
            model_path=model_path,
            dataset_config=str(dataset_path / "dataset.yaml"),
            confidence_threshold=0.5,
            iou_threshold=0.5,
            device="auto"
        )
        
        # Print results
        print("\nConvenience Function Results:")
        print("-" * 40)
        detection_metrics = results['detection_metrics']
        counting_metrics = results['counting_metrics']
        
        print("Detection Metrics:")
        print(f"  Precision: {detection_metrics['precision']:.4f}")
        print(f"  Recall: {detection_metrics['recall']:.4f}")
        print(f"  F1 Score: {detection_metrics['f1_score']:.4f}")
        print(f"  mAP@0.5: {detection_metrics['mAP50']:.4f}")
        print(f"  mAP@0.5:0.95: {detection_metrics['mAP50_95']:.4f}")
        print("\nCounting Metrics:")
        print(f"  Count Error (percent): {counting_metrics.get('count_error_percent', 0):.2f}%")
        print(f"  Mean Absolute Error: {counting_metrics.get('mean_absolute_error', 0):.2f}")
        print(f"  Root Mean Squared Error: {counting_metrics.get('root_mean_squared_error', 0):.2f}")
        print(f"  Counting Accuracy: {counting_metrics.get('counting_accuracy', 0):.2f}%")
        
        print(f"\nResults saved to: {results['evaluation_summary']['output_dir']}")
        
        return results
        
    except Exception as e:
        print(f"Convenience function evaluation failed: {e}")
        return None


def show_evaluation_options():
    """Show all available evaluation options."""
    print("\n" + "="*60)
    print("AVAILABLE EVALUATION OPTIONS")
    print("="*60)
    
    # Show command-line options
    cmd = [sys.executable, "model/evaluator.py", "--help"]
    try:
        import subprocess
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        else:
            print("Command-line interface available via: python model/evaluator.py")
    except Exception as e:
        print(f"Error showing help: {e}")


def create_evaluation_script_example():
    """Create a shell script example for evaluation."""
    script_content = '''#!/bin/bash
# Example evaluation script for shrimp detection model

# Basic evaluation
echo "Starting basic evaluation..."
python model/evaluator.py \\
    --model-path best.pt \\
    --dataset-config dataset.yaml \\
    --confidence-threshold 0.5 \\
    --iou-threshold 0.5 \\
    --output-dir evaluations/basic

# Advanced evaluation with custom parameters
echo "Starting advanced evaluation..."
python model/evaluator.py \\
    --model-path best.pt \\
    --dataset-config dataset.yaml \\
    --confidence-threshold 0.3 \\
    --iou-threshold 0.6 \\
    --device auto \\
    --output-dir evaluations/advanced \\
    --save-predictions \\
    --save-visualizations

# Evaluation with different confidence thresholds
echo "Starting multi-threshold evaluation..."
for conf in 0.3 0.5 0.7 0.9; do
    echo "Evaluating with confidence threshold: $conf"
    python model/evaluator.py \\
        --model-path best.pt \\
        --dataset-config dataset.yaml \\
        --confidence-threshold $conf \\
        --output-dir evaluations/conf_$conf
done

echo "Evaluation completed!"
'''
    
    script_path = Path("evaluate_shrimp_model_example.sh")
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"\nCreated example evaluation script: {script_path}")
    print("Make it executable with: chmod +x evaluate_shrimp_model_example.sh")


def main():
    """Main function to demonstrate evaluation examples."""
    print("Shrimp Detection Model Evaluation Examples")
    print("=" * 60)
    print("This script demonstrates various ways to use ShrimpModelEvaluator")
    print()
    
    # Create sample evaluation dataset
    dataset_path = create_sample_evaluation_data()
    
    # Show available options
    show_evaluation_options()
    
    # Note: These examples require an actual model file to run
    print("\nTo run actual evaluations, you need a trained model file (e.g., best.pt)")
    print("Example commands:")
    print(f"python model/evaluator.py --model-path best.pt --dataset-config {dataset_path}/dataset.yaml")
    print()
    
    # Demonstrate the structure and expected outputs
    print("Expected Output Structure:")
    print("-" * 40)
    print("evaluations/evaluation_YYYYMMDD_HHMMSS/")
    print("├── evaluation_results.json          # Complete evaluation results")
    print("├── counting_errors.json             # Detailed per-image errors")
    print("├── counting_metrics.json            # Summary counting metrics")
    print("├── counting_report.txt              # Text report")
    print("├── predictions/                     # Per-image prediction files")
    print("│   ├── image1_predictions.json")
    print("│   ├── image2_predictions.json")
    print("│   └── ...")
    print("└── visualizations/                  # Counting visualization images")
    print("    ├── image1_counting_viz.jpg")
    print("    ├── image2_counting_viz.jpg")
    print("    └── ...")
    print()
    
    # Create example script
    create_evaluation_script_example()
    
    print("\n" + "="*60)
    print("EVALUATION EXAMPLES COMPLETED")
    print("="*60)
    print("\nKey features demonstrated:")
    print("✓ Basic evaluation with default parameters")
    print("✓ Advanced evaluation with custom thresholds")
    print("✓ Counting error analysis")
    print("✓ Detection metrics (precision, recall, mAP)")
    print("✓ Comprehensive logging and reporting")
    print("✓ Visualization of results")
    print("✓ Command-line interface")
    print("✓ Convenience function for quick evaluation")
    print("\nTo actually evaluate a model, run the commands shown above with your trained model.")
    print("\nExample evaluation result format:")
    example_result = {
        "detection_metrics": {
            "precision": 0.94,
            "recall": 0.92,
            "f1_score": 0.93,
            "mAP50": 0.96,
            "mAP50_95": 0.88
        },
        "counting_metrics": {
            "count_error_percent": 3.1,
            "mean_absolute_error": 2.5,
            "root_mean_squared_error": 3.2,
            "counting_accuracy": 94.5
        }
    }
    print(json.dumps(example_result, indent=2))


if __name__ == "__main__":
    main()