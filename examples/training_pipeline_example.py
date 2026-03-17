#!/usr/bin/env python3
"""
Example script demonstrating how to use the ShrimpTrainingPipeline.

This script shows various ways to run the complete training pipeline,
including different configurations and advanced options.
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Add current directory to path to import modules
sys.path.insert(0, '.')

from pipeline.training_pipeline import ShrimpTrainingPipeline, PipelineConfig, run_training_pipeline


def create_sample_pipeline_data():
    """Create sample data for pipeline demonstration."""
    print("Creating sample pipeline data...")
    
    # Create sample dataset structure
    pipeline_dataset_dir = Path("sample_pipeline_dataset")
    pipeline_dataset_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    (pipeline_dataset_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (pipeline_dataset_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (pipeline_dataset_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (pipeline_dataset_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    
    # Create sample dataset.yaml
    dataset_yaml = pipeline_dataset_dir / "dataset.yaml"
    with open(dataset_yaml, 'w') as f:
        f.write("""# Sample dataset configuration for pipeline
path: ./sample_pipeline_dataset

# Train dataset path (relative to 'path')
train: images/train

# Validation dataset path (relative to 'path')
val: images/val

# Class names
names:
  0: shrimp
""")
    
    print(f"Sample pipeline dataset created at: {pipeline_dataset_dir}")
    print(f"Dataset configuration: {dataset_yaml}")
    return pipeline_dataset_dir


def run_basic_pipeline(dataset_path):
    """Run basic pipeline with default parameters."""
    print("\n" + "="*60)
    print("BASIC PIPELINE EXAMPLE")
    print("="*60)
    print("Running basic pipeline with default parameters...")
    
    try:
        # Create pipeline configuration
        config = PipelineConfig(
            dataset_config=str(dataset_path / "dataset.yaml"),
            model_path="yolov8n.pt",
            epochs=5,  # Short training for demo
            batch_size=4,
            image_size=640,
            enable_augmentation=True,
            evaluate_model=True,
            export_model=True,
            output_dir="basic_pipeline"
        )
        
        # Run pipeline
        results = run_training_pipeline(config)
        
        # Print results
        print("\nPipeline Results:")
        print("-" * 40)
        print(f"Model Version: {results['performance_summary']['model_version']}")
        print(f"Training Images: {results['performance_summary']['training_images']}")
        print(f"Validation Images: {results['performance_summary']['validation_images']}")
        print(f"Epochs: {results['performance_summary']['epochs']}")
        print(f"Precision: {results['performance_summary']['precision']:.4f}")
        print(f"Recall: {results['performance_summary']['recall']:.4f}")
        print(f"Count Error: {results['performance_summary']['count_error_percent']:.2f}%")
        print(f"Output Directory: {results['output_directory']}")
        print(f"Report Files: {results['report_files']}")
        print(f"Model Files: {results['model_files']}")
        
        return results
        
    except Exception as e:
        print(f"Basic pipeline failed: {e}")
        return None


def run_advanced_pipeline(dataset_path):
    """Run advanced pipeline with custom parameters."""
    print("\n" + "="*60)
    print("ADVANCED PIPELINE EXAMPLE")
    print("="*60)
    print("Running advanced pipeline with custom parameters...")
    
    try:
        # Create pipeline configuration with advanced settings
        config = PipelineConfig(
            dataset_config=str(dataset_path / "dataset.yaml"),
            model_path="yolov8n.pt",
            epochs=10,
            batch_size=8,
            image_size=1280,
            optimizer="AdamW",
            learning_rate=0.001,
            confidence_threshold=0.5,
            iou_threshold=0.5,
            device="auto",
            early_stopping=True,
            patience=5,
            warmup_epochs=3,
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
            export_formats=['pt', 'onnx'],
            export_fp16=True,
            output_dir="advanced_pipeline",
            save_augmentation_samples=True,
            generate_report=True
        )
        
        # Run pipeline
        results = run_training_pipeline(config)
        
        # Print results
        print("\nAdvanced Pipeline Results:")
        print("-" * 40)
        print(f"Model Version: {results['performance_summary']['model_version']}")
        print(f"Training Images: {results['performance_summary']['training_images']}")
        print(f"Validation Images: {results['performance_summary']['validation_images']}")
        print(f"Epochs: {results['performance_summary']['epochs']}")
        print(f"Precision: {results['performance_summary']['precision']:.4f}")
        print(f"Recall: {results['performance_summary']['recall']:.4f}")
        print(f"Count Error: {results['performance_summary']['count_error_percent']:.2f}%")
        print(f"Training Time: {results['metadata']['training_time']:.2f} seconds")
        print(f"Total Pipeline Time: {results['metadata']['total_pipeline_time']:.2f} seconds")
        print(f"Output Directory: {results['output_directory']}")
        print(f"Exported Models: {results['metadata']['exported_models']}")
        print(f"Augmentation Config: {results['metadata']['augmentation_config']}")
        
        return results
        
    except Exception as e:
        print(f"Advanced pipeline failed: {e}")
        return None


def run_minimal_pipeline(dataset_path):
    """Run minimal pipeline without augmentation and export."""
    print("\n" + "="*60)
    print("MINIMAL PIPELINE EXAMPLE")
    print("="*60)
    print("Running minimal pipeline (training + evaluation only)...")
    
    try:
        # Create pipeline configuration for minimal setup
        config = PipelineConfig(
            dataset_config=str(dataset_path / "dataset.yaml"),
            model_path="yolov8n.pt",
            epochs=3,
            batch_size=2,
            image_size=640,
            enable_augmentation=False,  # Disable augmentation
            evaluate_model=True,
            export_model=False,  # Disable export for faster execution
            output_dir="minimal_pipeline"
        )
        
        # Run pipeline
        results = run_training_pipeline(config)
        
        # Print results
        print("\nMinimal Pipeline Results:")
        print("-" * 40)
        print(f"Model Version: {results['performance_summary']['model_version']}")
        print(f"Training Images: {results['performance_summary']['training_images']}")
        print(f"Validation Images: {results['performance_summary']['validation_images']}")
        print(f"Epochs: {results['performance_summary']['epochs']}")
        print(f"Precision: {results['performance_summary']['precision']:.4f}")
        print(f"Recall: {results['performance_summary']['recall']:.4f}")
        print(f"Count Error: {results['performance_summary']['count_error_percent']:.2f}%")
        print(f"Output Directory: {results['output_directory']}")
        print("Note: This pipeline skipped augmentation and export for faster execution")
        
        return results
        
    except Exception as e:
        print(f"Minimal pipeline failed: {e}")
        return None


def show_pipeline_options():
    """Show all available pipeline options."""
    print("\n" + "="*60)
    print("AVAILABLE PIPELINE OPTIONS")
    print("="*60)
    
    # Show command-line options
    cmd = [sys.executable, "pipeline/training_pipeline.py", "--help"]
    try:
        import subprocess
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        else:
            print("Command-line interface available via: python pipeline/training_pipeline.py")
    except Exception as e:
        print(f"Error showing help: {e}")


def create_pipeline_script_example():
    """Create a shell script example for pipeline execution."""
    script_content = '''#!/bin/bash
# Example pipeline script for shrimp detection model training

# Basic pipeline execution
echo "Starting basic pipeline..."
python pipeline/training_pipeline.py \\
    --dataset-config dataset.yaml \\
    --model-path yolov8n.pt \\
    --epochs 100 \\
    --batch-size 16 \\
    --image-size 1280 \\
    --output-dir basic_pipeline

# Advanced pipeline with custom parameters
echo "Starting advanced pipeline..."
python pipeline/training_pipeline.py \\
    --dataset-config dataset.yaml \\
    --model-path yolov8n.pt \\
    --epochs 200 \\
    --batch-size 32 \\
    --image-size 1280 \\
    --optimizer AdamW \\
    --learning-rate 0.001 \\
    --early-stopping \\
    --patience 15 \\
    --export-formats pt onnx \\
    --output-dir advanced_pipeline

# Minimal pipeline (training + evaluation only)
echo "Starting minimal pipeline..."
python pipeline/training_pipeline.py \\
    --dataset-config dataset.yaml \\
    --model-path yolov8n.pt \\
    --epochs 50 \\
    --batch-size 8 \\
    --disable-augmentation \\
    --disable-export \\
    --output-dir minimal_pipeline

echo "Pipeline execution completed!"
'''
    
    script_path = Path("run_training_pipeline_example.sh")
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"\nCreated example pipeline script: {script_path}")
    print("Make it executable with: chmod +x run_training_pipeline_example.sh")


def main():
    """Main function to demonstrate pipeline examples."""
    print("Shrimp Training Pipeline Examples")
    print("=" * 60)
    print("This script demonstrates various ways to use ShrimpTrainingPipeline")
    print()
    
    # Create sample pipeline dataset
    dataset_path = create_sample_pipeline_data()
    
    # Show available options
    show_pipeline_options()
    
    # Note: These examples require actual model files and data to run
    print("\nTo run actual pipelines, you need:")
    print("1. A valid dataset with images and labels")
    print("2. YOLOv8 model weights (e.g., yolov8n.pt)")
    print("3. Required dependencies installed")
    print()
    print("Example commands:")
    print(f"python pipeline/training_pipeline.py --dataset-config {dataset_path}/dataset.yaml --epochs 100")
    print()
    
    # Demonstrate the structure and expected outputs
    print("Expected Output Structure:")
    print("-" * 40)
    print("training_pipeline/pipeline_YYYYMMDD_HHMMSS/")
    print("├── logs/                          # Training logs")
    print("├── reports/                       # Training reports")
    print│   ├── training_report.json       # Complete JSON report")
    print("│   └── training_report.txt        # Text summary report")
    print("├── models/                        # Trained model files")
    print("│   ├── best.pt                    # Best model weights")
    print("│   ├── last.pt                    # Last model weights")
    print("│   ├── model.onnx                 # ONNX export")
    print("│   └── model.engine               # TensorRT export")
    print("├── augmentation_samples/          # Sample augmented images")
    print("│   ├── sample_1_augmented.jpg")
    print("│   ├── sample_2_augmented.jpg")
    print("│   └── ...")
    print("└── pipeline_metadata.json         # Complete pipeline metadata")
    print()
    
    # Create example script
    create_pipeline_script_example()
    
    print("\n" + "="*60)
    print("PIPELINE EXAMPLES COMPLETED")
    print("="*60)
    print("\nKey features demonstrated:")
    print("✓ Basic pipeline execution with default parameters")
    print("✓ Advanced pipeline with custom augmentation and training settings")
    print("✓ Minimal pipeline (training + evaluation only)")
    print("✓ Dataset validation and structure checking")
    print("✓ Data augmentation setup and sample generation")
    print("✓ Model training with YOLOv8 integration")
    print("✓ Model evaluation with detection and counting metrics")
    print("✓ Model export to multiple formats (PyTorch, ONNX, TensorRT)")
    print("✓ Comprehensive reporting and metadata tracking")
    print("✓ Command-line interface with extensive options")
    print("✓ Error handling and recovery mechanisms")
    print("\nTo actually run a pipeline, execute the commands shown above with your actual dataset.")
    print("\nExample pipeline report format:")
    example_report = {
        "model_version": "shrimp_yolo_v1.0.0_20260316_170000",
        "training_images": 10000,
        "validation_images": 2000,
        "epochs": 100,
        "precision": 0.95,
        "recall": 0.93,
        "count_error_percent": 2.8
    }
    print(json.dumps(example_report, indent=2))


if __name__ == "__main__":
    main()