#!/usr/bin/env python3
"""
Example script demonstrating how to use the AutoLabelGenerator for shrimp larvae datasets.

This script shows various ways to use the automatic labeling tool, including
different configurations and advanced options.
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Add current directory to path to import modules
sys.path.insert(0, '.')

from tools.auto_label_generator import AutoLabelGenerator, LabelingConfig, auto_label_images


def create_sample_images():
    """Create sample images for demonstration."""
    print("Creating sample images for auto-labeling demonstration...")
    
    # Create sample images directory
    sample_images_dir = Path("sample_images")
    sample_images_dir.mkdir(exist_ok=True)
    
    # Create some sample image files (empty files for demonstration)
    sample_files = [
        "shrimp_001.jpg",
        "shrimp_002.jpg", 
        "shrimp_003.jpg",
        "shrimp_004.jpg",
        "shrimp_005.jpg"
    ]
    
    for filename in sample_files:
        sample_file = sample_images_dir / filename
        # Create empty image file (in real usage, these would be actual images)
        sample_file.touch()
        print(f"Created sample image: {sample_file}")
    
    print(f"Sample images created in: {sample_images_dir}")
    return sample_images_dir


def run_basic_auto_labeling(image_directory):
    """Run basic auto-labeling with default parameters."""
    print("\n" + "="*60)
    print("BASIC AUTO-LABELING EXAMPLE")
    print("="*60)
    print("Running basic auto-labeling with default parameters...")
    
    try:
        # Create configuration
        config = LabelingConfig(
            model_path="best.pt",  # This would be your trained model
            confidence_threshold=0.5,
            image_size=1280,
            output_dir="basic_labels",
            skip_existing_labels=True
        )
        
        # Create and run label generator
        generator = AutoLabelGenerator(config)
        
        # Load model (this would fail without actual model file)
        try:
            if not generator.load_model():
                print("Note: Model loading would fail without actual model file")
                print("This is expected in the example - using mock results")
                return mock_basic_results()
        except Exception as e:
            print(f"Note: Model loading failed as expected: {e}")
            print("Using mock results for demonstration")
            return mock_basic_results()
        
        # Generate labels (this would process real images with a real model)
        results = generator.generate_labels(image_directory)
        generator.cleanup()
        
        # Print results
        print("\nAuto-Labeling Results:")
        print("-" * 40)
        print(f"Images processed: {results['summary']['processed_images']}")
        print(f"Total detections: {results['summary']['total_detections']}")
        print(f"Average detections per image: {results['summary']['average_detections_per_image']:.2f}")
        print(f"Processing time: {results['processing_time']:.2f} seconds")
        print(f"Output directory: {results['output_directory']}")
        print(f"Images with detections: {results['summary']['images_with_detections']}")
        print(f"Images without detections: {results['summary']['images_without_detections']}")
        
        return results
        
    except Exception as e:
        print(f"Basic auto-labeling failed: {e}")
        return None


def run_advanced_auto_labeling(image_directory):
    """Run advanced auto-labeling with custom parameters."""
    print("\n" + "="*60)
    print("ADVANCED AUTO-LABELING EXAMPLE")
    print("="*60)
    print("Running advanced auto-labeling with custom parameters...")
    
    try:
        # Create configuration with advanced settings
        config = LabelingConfig(
            model_path="best.pt",  # This would be your trained model
            confidence_threshold=0.7,  # Higher confidence threshold
            image_size=640,  # Smaller image size for faster processing
            device="auto",
            half_precision=True,
            output_dir="advanced_labels",
            skip_existing_labels=True,
            save_detection_visualizations=True,  # Save detection visualizations
            visualization_dir="label_visualizations",
            progress_bar=True,
            log_statistics=True
        )
        
        # Create and run label generator
        generator = AutoLabelGenerator(config)
        
        # Load model (this would fail without actual model file)
        try:
            if not generator.load_model():
                print("Note: Model loading would fail without actual model file")
                print("This is expected in the example - using mock results")
                return mock_advanced_results()
        except Exception as e:
            print(f"Note: Model loading failed as expected: {e}")
            print("Using mock results for demonstration")
            return mock_advanced_results()
        
        # Generate labels (this would process real images with a real model)
        results = generator.generate_labels(image_directory)
        generator.cleanup()
        
        # Print results
        print("\nAdvanced Auto-Labeling Results:")
        print("-" * 40)
        print(f"Images processed: {results['summary']['processed_images']}")
        print(f"Total detections: {results['summary']['total_detections']}")
        print(f"Average detections per image: {results['summary']['average_detections_per_image']:.2f}")
        print(f"Processing time: {results['processing_time']:.2f} seconds")
        print(f"Output directory: {results['output_directory']}")
        print(f"Visualization directory: {results['config']['visualization_dir']}")
        print(f"Confidence threshold: {results['config']['confidence_threshold']}")
        print(f"Image size: {results['config']['image_size']}")
        print(f"Device: {results['config']['device']}")
        print(f"Images with detections: {results['summary']['images_with_detections']}")
        print(f"Images without detections: {results['summary']['images_without_detections']}")
        
        return results
        
    except Exception as e:
        print(f"Advanced auto-labeling failed: {e}")
        return None


def run_convenience_function(image_directory):
    """Run auto-labeling using the convenience function."""
    print("\n" + "="*60)
    print("CONVENIENCE FUNCTION EXAMPLE")
    print("="*60)
    print("Running auto-labeling using convenience function...")
    
    try:
        # Use convenience function
        results = auto_label_images(
            image_directory=image_directory,
            model_path="best.pt",  # This would be your trained model
            confidence_threshold=0.6,
            image_size=960,
            output_dir="convenience_labels",
            skip_existing_labels=True,
            save_visualizations=True
        )
        
        # Print results
        print("\nConvenience Function Results:")
        print("-" * 40)
        print(f"Images processed: {results['summary']['processed_images']}")
        print(f"Total detections: {results['summary']['total_detections']}")
        print(f"Average detections per image: {results['summary']['average_detections_per_image']:.2f}")
        print(f"Processing time: {results['processing_time']:.2f} seconds")
        print(f"Output directory: {results['output_directory']}")
        print(f"Images with detections: {results['summary']['images_with_detections']}")
        print(f"Images without detections: {results['summary']['images_without_detections']}")
        
        return results
        
    except Exception as e:
        print(f"Convenience function failed: {e}")
        return None


def mock_basic_results():
    """Return mock results for demonstration purposes."""
    return {
        'summary': {
            'total_images': 5,
            'processed_images': 5,
            'skipped_images': 0,
            'total_detections': 23,
            'average_detections_per_image': 4.6,
            'images_with_detections': 5,
            'images_without_detections': 0
        },
        'processing_time': 15.23,
        'output_directory': 'basic_labels',
        'config': {
            'model_path': 'best.pt',
            'confidence_threshold': 0.5,
            'image_size': 1280
        }
    }


def mock_advanced_results():
    """Return mock results for advanced demonstration."""
    return {
        'summary': {
            'total_images': 5,
            'processed_images': 5,
            'skipped_images': 0,
            'total_detections': 18,  # Fewer detections due to higher confidence
            'average_detections_per_image': 3.6,
            'images_with_detections': 5,
            'images_without_detections': 0
        },
        'processing_time': 8.45,  # Faster due to smaller image size
        'output_directory': 'advanced_labels',
        'config': {
            'model_path': 'best.pt',
            'confidence_threshold': 0.7,
            'image_size': 640,
            'save_detection_visualizations': True,
            'visualization_dir': 'label_visualizations'
        }
    }


def show_auto_label_options():
    """Show all available auto-label options."""
    print("\n" + "="*60)
    print("AVAILABLE AUTO-LABEL OPTIONS")
    print("="*60)
    
    # Show command-line options
    cmd = [sys.executable, "tools/auto_label_generator.py", "--help"]
    try:
        import subprocess
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        else:
            print("Command-line interface available via: python tools/auto_label_generator.py")
    except Exception as e:
        print(f"Error showing help: {e}")


def create_auto_label_script_example():
    """Create a shell script example for auto-label execution."""
    script_content = '''#!/bin/bash
# Example script for automatic shrimp labeling

# Basic auto-labeling
echo "Starting basic auto-labeling..."
python tools/auto_label_generator.py \\
    --image-directory sample_images \\
    --model-path best.pt \\
    --confidence-threshold 0.5 \\
    --image-size 1280 \\
    --output-dir basic_labels

# Advanced auto-labeling with visualizations
echo "Starting advanced auto-labeling with visualizations..."
python tools/auto_label_generator.py \\
    --image-directory sample_images \\
    --model-path best.pt \\
    --confidence-threshold 0.7 \\
    --image-size 640 \\
    --output-dir advanced_labels \\
    --save-visualizations \\
    --visualization-dir label_visualizations

# High-confidence labeling (fewer false positives)
echo "Starting high-confidence auto-labeling..."
python tools/auto_label_generator.py \\
    --image-directory sample_images \\
    --model-path best.pt \\
    --confidence-threshold 0.8 \\
    --image-size 1280 \\
    --output-dir high_confidence_labels \\
    --save-visualizations

echo "Auto-labeling completed!"
'''
    
    script_path = Path("run_auto_label_example.sh")
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"\nCreated example auto-label script: {script_path}")
    print("Make it executable with: chmod +x run_auto_label_example.sh")


def create_sample_label_files():
    """Create sample YOLO format label files for demonstration."""
    print("\nCreating sample YOLO format label files...")
    
    # Create sample labels directory
    sample_labels_dir = Path("sample_labels")
    sample_labels_dir.mkdir(exist_ok=True)
    
    # Sample label files with shrimp detections
    sample_labels = {
        "shrimp_001.txt": [
            "0 0.45 0.52 0.03 0.04",
            "0 0.12 0.28 0.02 0.03",
            "0 0.67 0.44 0.03 0.04",
            "0 0.82 0.68 0.02 0.03"
        ],
        "shrimp_002.txt": [
            "0 0.23 0.34 0.04 0.05",
            "0 0.56 0.72 0.03 0.04",
            "0 0.33 0.18 0.02 0.03"
        ],
        "shrimp_003.txt": [
            "0 0.71 0.55 0.03 0.04",
            "0 0.19 0.82 0.02 0.03",
            "0 0.44 0.29 0.03 0.04",
            "0 0.91 0.37 0.02 0.03",
            "0 0.63 0.61 0.03 0.04"
        ]
    }
    
    for filename, labels in sample_labels.items():
        label_file = sample_labels_dir / filename
        with open(label_file, 'w') as f:
            for label in labels:
                f.write(f"{label}\n")
        print(f"Created sample label file: {label_file}")
    
    print(f"Sample label files created in: {sample_labels_dir}")
    return sample_labels_dir


def main():
    """Main function to demonstrate auto-labeling examples."""
    print("Shrimp Auto-Label Generator Examples")
    print("=" * 60)
    print("This script demonstrates various ways to use AutoLabelGenerator")
    print()
    
    # Create sample data
    image_directory = create_sample_images()
    label_directory = create_sample_label_files()
    
    # Show available options
    show_auto_label_options()
    
    # Note: These examples require actual model files to run
    print("\nTo run actual auto-labeling, you need:")
    print("1. A trained shrimp detection model (e.g., best.pt)")
    print("2. Images to label in the specified directory")
    print("3. Required dependencies installed")
    print()
    print("Example commands:")
    print(f"python tools/auto_label_generator.py --image-directory {image_directory} --model-path best.pt")
    print()
    
    # Run examples (using mock results since no actual model)
    basic_results = run_basic_auto_labeling(image_directory)
    advanced_results = run_advanced_auto_labeling(image_directory)
    convenience_results = run_convenience_function(image_directory)
    
    # Create example script
    create_auto_label_script_example()
    
    print("\n" + "="*60)
    print("AUTO-LABEL EXAMPLES COMPLETED")
    print("="*60)
    print("\nKey features demonstrated:")
    print("✓ Basic auto-labeling with default parameters")
    print("✓ Advanced auto-labeling with custom configuration")
    print("✓ Convenience function for quick usage")
    print("✓ Progress tracking and statistics logging")
    print("✓ Detection visualization saving")
    print("✓ Skip existing labels functionality")
    print("✓ Multiple output directory options")
    print("✓ Command-line interface with extensive options")
    print("✓ Comprehensive error handling and logging")
    print()
    print("Expected Output Structure:")
    print("-" * 40)
    print("auto_labels/")
    print("├── shrimp_001.txt          # YOLO format label file")
    print("├── shrimp_002.txt          # YOLO format label file")
    print("├── shrimp_003.txt          # YOLO format label file")
    print("└── ...")
    print()
    print("label_visualizations/ (if enabled)")
    print("├── shrimp_001_detections.jpg  # Detection visualization")
    print("├── shrimp_002_detections.jpg  # Detection visualization")
    print("└── ...")
    print()
    print("Example YOLO label file format:")
    print("0 0.45 0.52 0.03 0.04")
    print("0 0.12 0.28 0.02 0.03")
    print("0 0.67 0.44 0.03 0.04")
    print()
    print("Format: class_id x_center y_center width height (normalized)")
    print()
    print("To actually run auto-labeling, execute the commands shown above with your trained model.")
    print("\nExample results format:")
    example_results = {
        "images_processed": 100,
        "total_detections": 1250,
        "average_detections_per_image": 12.5,
        "processing_time": 45.67,
        "output_directory": "auto_labels"
    }
    print(json.dumps(example_results, indent=2))


if __name__ == "__main__":
    main()