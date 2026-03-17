#!/usr/bin/env python3
"""
Example script demonstrating how to use the train_shrimp_detector.py script.

This script shows various ways to train a YOLOv8 model for shrimp larvae detection,
including different configurations, resume training, and advanced options.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def create_sample_dataset_structure():
    """Create a sample dataset directory structure for demonstration."""
    print("Creating sample dataset structure...")
    
    # Create main dataset directory
    dataset_dir = Path("sample_dataset")
    dataset_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    (dataset_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "images" / "test").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels" / "test").mkdir(parents=True, exist_ok=True)
    
    # Create sample dataset.yaml
    dataset_yaml = dataset_dir / "dataset.yaml"
    with open(dataset_yaml, 'w') as f:
        f.write("""# Sample dataset configuration for shrimp larvae detection
path: ./sample_dataset

# Train dataset path (relative to 'path')
train: images/train

# Validation dataset path (relative to 'path')
val: images/val

# Test dataset path (relative to 'path')
test: images/test

# Class names
names:
  0: shrimp
""")
    
    print(f"Sample dataset structure created at: {dataset_dir}")
    print(f"Dataset configuration: {dataset_yaml}")
    return dataset_dir


def run_basic_training(dataset_path):
    """Run basic training with default parameters."""
    print("\n" + "="*60)
    print("BASIC TRAINING EXAMPLE")
    print("="*60)
    print("Running basic training with default parameters...")
    print("Command: python train_shrimp_detector.py --dataset-config sample_dataset/dataset.yaml")
    
    cmd = [
        sys.executable, "train_shrimp_detector.py",
        "--dataset-config", str(dataset_path / "dataset.yaml"),
        "--epochs", "5",  # Short training for demo
        "--batch-size", "4",  # Small batch for demo
        "--image-size", "640"  # Smaller image size for demo
    ]
    
    print(f"Executing: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        print("STDOUT:", result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        print(f"Return code: {result.returncode}")
    except subprocess.TimeoutExpired:
        print("Training timed out (expected for demo)")
    except Exception as e:
        print(f"Error running training: {e}")


def run_advanced_training(dataset_path):
    """Run advanced training with custom parameters."""
    print("\n" + "="*60)
    print("ADVANCED TRAINING EXAMPLE")
    print("="*60)
    print("Running advanced training with custom parameters...")
    print("Command: python train_shrimp_detector.py --dataset-config sample_dataset/dataset.yaml --optimizer AdamW --learning-rate 0.001 --early-stopping --patience 5")
    
    cmd = [
        sys.executable, "train_shrimp_detector.py",
        "--dataset-config", str(dataset_path / "dataset.yaml"),
        "--epochs", "10",
        "--batch-size", "8",
        "--image-size", "1280",
        "--optimizer", "AdamW",
        "--learning-rate", "0.001",
        "--early-stopping",
        "--patience", "5",
        "--warmup-epochs", "3",
        "--label-smoothing", "0.1"
    ]
    
    print(f"Executing: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print("STDOUT:", result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        print(f"Return code: {result.returncode}")
    except subprocess.TimeoutExpired:
        print("Training timed out (expected for demo)")
    except Exception as e:
        print(f"Error running training: {e}")


def run_resume_training(dataset_path):
    """Demonstrate resume training (would need a checkpoint)."""
    print("\n" + "="*60)
    print("RESUME TRAINING EXAMPLE")
    print("="*60)
    print("This would resume training from a checkpoint...")
    print("Command: python train_shrimp_detector.py --dataset-config sample_dataset/dataset.yaml --resume-path runs/train/shrimp_detection_YYYYMMDD_HHMMSS/weights/last.pt")
    
    # Note: This would require an actual checkpoint to work
    print("Note: Resume training requires an existing checkpoint file.")
    print("Example command (would need actual checkpoint path):")
    print("python train_shrimp_detector.py --dataset-config sample_dataset/dataset.yaml --resume-path /path/to/checkpoint.pt")


def show_training_options():
    """Show all available training options."""
    print("\n" + "="*60)
    print("AVAILABLE TRAINING OPTIONS")
    print("="*60)
    
    cmd = [sys.executable, "train_shrimp_detector.py", "--help"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        print(result.stdout)
    except Exception as e:
        print(f"Error showing help: {e}")


def create_training_script_example():
    """Create a shell script example for training."""
    script_content = '''#!/bin/bash
# Example training script for shrimp larvae detection

# Basic training
echo "Starting basic training..."
python train_shrimp_detector.py \\
    --dataset-config dataset.yaml \\
    --epochs 100 \\
    --batch-size 16 \\
    --image-size 1280 \\
    --optimizer AdamW \\
    --learning-rate 0.001 \\
    --output-dir runs/train

# Advanced training with early stopping
echo "Starting advanced training with early stopping..."
python train_shrimp_detector.py \\
    --dataset-config dataset.yaml \\
    --epochs 200 \\
    --batch-size 32 \\
    --image-size 1280 \\
    --optimizer AdamW \\
    --learning-rate 0.001 \\
    --early-stopping \\
    --patience 15 \\
    --warmup-epochs 5 \\
    --label-smoothing 0.1 \\
    --output-dir runs/train_advanced

# Resume training from checkpoint
echo "Resuming training from checkpoint..."
python train_shrimp_detector.py \\
    --dataset-config dataset.yaml \\
    --resume-path runs/train/shrimp_detection_YYYYMMDD_HHMMSS/weights/last.pt \\
    --epochs 300 \\
    --output-dir runs/train_resumed

echo "Training completed!"
'''
    
    script_path = Path("train_shrimp_example.sh")
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"\nCreated example training script: {script_path}")
    print("Make it executable with: chmod +x train_shrimp_example.sh")


def main():
    """Main function to demonstrate training examples."""
    print("Shrimp Larvae Detection Training Examples")
    print("=" * 60)
    print("This script demonstrates various ways to use train_shrimp_detector.py")
    print()
    
    # Create sample dataset structure
    dataset_path = create_sample_dataset_structure()
    
    # Show available options
    show_training_options()
    
    # Run basic training example (commented out to avoid long execution)
    print("\nTo run basic training, execute:")
    print(f"python train_shrimp_detector.py --dataset-config {dataset_path}/dataset.yaml --epochs 100 --batch-size 16")
    
    # Run advanced training example (commented out to avoid long execution)
    print("\nTo run advanced training with early stopping, execute:")
    print(f"python train_shrimp_detector.py --dataset-config {dataset_path}/dataset.yaml --epochs 200 --batch-size 32 --early-stopping --patience 15")
    
    # Show resume training example
    run_resume_training(dataset_path)
    
    # Create example script
    create_training_script_example()
    
    print("\n" + "="*60)
    print("TRAINING EXAMPLES COMPLETED")
    print("="*60)
    print("\nKey features demonstrated:")
    print("✓ Basic training with default parameters")
    print("✓ Advanced training with custom optimizer and learning rate")
    print("✓ Early stopping configuration")
    print("✓ Resume training from checkpoints")
    print("✓ Comprehensive logging and metrics")
    print("✓ Automatic GPU detection")
    print("✓ Configurable training parameters")
    print("\nTo actually train a model, run the commands shown above with your actual dataset.")


if __name__ == "__main__":
    main()