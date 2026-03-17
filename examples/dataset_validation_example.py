"""
Example usage of the Dataset Validator for Shrimp Detection Datasets.

This script demonstrates how to use the DatasetValidator to check dataset quality
before training shrimp detection models.
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# Add the project root to the path so we can import modules
sys.path.append(str(Path(__file__).parent.parent))

from tools.dataset_validator import DatasetValidator, validate_dataset, create_validator_from_config
from core.config import config


def create_sample_dataset():
    """Create a sample dataset with various issues for demonstration."""
    sample_dir = Path("./sample_dataset")
    images_dir = sample_dir / "images"
    labels_dir = sample_dir / "labels"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample images (some valid, some problematic)
    image_size = (640, 480)
    
    # Valid image 1
    img1 = np.random.randint(100, 200, image_size + (3,), dtype=np.uint8)
    cv2.imwrite(str(images_dir / "valid_image_1.jpg"), img1)
    with open(labels_dir / "valid_image_1.txt", 'w') as f:
        f.write("0 0.5 0.5 0.2 0.2\n")  # Valid shrimp
    
    # Valid image 2 with multiple shrimp
    img2 = np.random.randint(100, 200, image_size + (3,), dtype=np.uint8)
    cv2.imwrite(str(images_dir / "valid_image_2.jpg"), img2)
    with open(labels_dir / "valid_image_2.txt", 'w') as f:
        f.write("0 0.3 0.4 0.1 0.1\n")  # Valid shrimp 1
        f.write("0 0.7 0.6 0.12 0.08\n")  # Valid shrimp 2
    
    # Image with missing label
    img3 = np.random.randint(100, 200, image_size + (3,), dtype=np.uint8)
    cv2.imwrite(str(images_dir / "missing_label.jpg"), img3)
    # No corresponding label file
    
    # Image with empty label
    img4 = np.random.randint(100, 200, image_size + (3,), dtype=np.uint8)
    cv2.imwrite(str(images_dir / "empty_label.jpg"), img4)
    with open(labels_dir / "empty_label.txt", 'w') as f:
        f.write("")  # Empty file
    
    # Image with invalid bounding box (values out of range)
    img5 = np.random.randint(100, 200, image_size + (3,), dtype=np.uint8)
    cv2.imwrite(str(images_dir / "invalid_bbox.jpg"), img5)
    with open(labels_dir / "invalid_bbox.txt", 'w') as f:
        f.write("0 1.5 0.5 0.2 0.2\n")  # x_center > 1.0
        f.write("0 0.5 0.5 -0.1 0.2\n")  # width < 0.0
    
    # Image with malformed label (wrong number of values)
    img6 = np.random.randint(100, 200, image_size + (3,), dtype=np.uint8)
    cv2.imwrite(str(images_dir / "malformed_label.jpg"), img6)
    with open(labels_dir / "malformed_label.txt", 'w') as f:
        f.write("0 0.5 0.5 0.2\n")  # Missing height value
        f.write("0 0.3 0.4 0.1 0.1 0.5\n")  # Extra value
    
    # Image with out-of-bounds bounding box (if image size is specified)
    img7 = np.random.randint(100, 200, image_size + (3,), dtype=np.uint8)
    cv2.imwrite(str(images_dir / "out_of_bounds.jpg"), img7)
    with open(labels_dir / "out_of_bounds.txt", 'w') as f:
        f.write("0 0.1 0.1 0.8 0.8\n")  # Large bbox that might be out of bounds
    
    # Duplicate images (same content, different names)
    img8 = img1.copy()  # Same as img1
    cv2.imwrite(str(images_dir / "duplicate_1.jpg"), img8)
    with open(labels_dir / "duplicate_1.txt", 'w') as f:
        f.write("0 0.5 0.5 0.2 0.2\n")
    
    img9 = img1.copy()  # Same as img1
    cv2.imwrite(str(images_dir / "duplicate_2.jpg"), img9)
    with open(labels_dir / "duplicate_2.txt", 'w') as f:
        f.write("0 0.5 0.5 0.2 0.2\n")
    
    print(f"Created sample dataset in {sample_dir}")
    print(f"Images directory: {images_dir}")
    print(f"Labels directory: {labels_dir}")
    print(f"Total images created: {len(list(images_dir.glob('*.jpg')))}")
    print(f"Total labels created: {len(list(labels_dir.glob('*.txt')))}")
    
    return str(images_dir), str(labels_dir)


def example_basic_validation():
    """Example of basic dataset validation."""
    print("\n=== Basic Dataset Validation ===")
    
    # Create sample dataset
    images_dir, labels_dir = create_sample_dataset()
    
    # Create validator
    validator = DatasetValidator(
        images_dir=images_dir,
        labels_dir=labels_dir,
        image_size=(640, 480)  # Specify expected image size
    )
    
    # Validate dataset
    results = validator.validate_dataset()
    
    # Print results
    print(f"Total images: {results.total_images}")
    print(f"Total labels: {results.total_labels}")
    print(f"Missing labels: {len(results.missing_labels)}")
    print(f"Empty labels: {len(results.empty_labels)}")
    print(f"Invalid boxes: {len(results.invalid_boxes)}")
    print(f"Corrupted images: {len(results.corrupted_images)}")
    print(f"Malformed labels: {len(results.malformed_labels)}")
    print(f"Duplicate image groups: {len(results.duplicate_images)}")
    print(f"Out of bounds boxes: {len(results.out_of_bounds_boxes)}")
    
    return results


def example_validation_with_auto_fix():
    """Example of validation with automatic fixing enabled."""
    print("\n=== Validation with Auto-Fix ===")
    
    # Create sample dataset
    images_dir, labels_dir = create_sample_dataset()
    
    # Create validator with auto-fix enabled
    validator = DatasetValidator(
        images_dir=images_dir,
        labels_dir=labels_dir,
        image_size=(640, 480),
        auto_fix=True  # Enable automatic fixing
    )
    
    # Validate dataset
    results = validator.validate_dataset()
    
    print("Auto-fix enabled - minor issues were automatically corrected")
    print(f"Total issues found: {len(results.warnings)}")
    
    return results


def example_validation_without_size_check():
    """Example of validation without specifying image size."""
    print("\n=== Validation without Image Size Check ===")
    
    # Create sample dataset
    images_dir, labels_dir = create_sample_dataset()
    
    # Create validator without image size (skips size and bounds checks)
    validator = DatasetValidator(
        images_dir=images_dir,
        labels_dir=labels_dir
        # No image_size specified
    )
    
    # Validate dataset
    results = validator.validate_dataset()
    
    print("Image size not specified - skipped size and bounds validation")
    print(f"Total images: {results.total_images}")
    print(f"Total labels: {results.total_labels}")
    print(f"Issues found: {len(results.warnings)}")
    
    return results


def example_command_line_validation():
    """Example of using the convenience function (simulates command line usage)."""
    print("\n=== Command Line Style Validation ===")
    
    # Create sample dataset
    images_dir, labels_dir = create_sample_dataset()
    
    # Use convenience function (similar to command line usage)
    results = validate_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        image_size=(640, 480),
        auto_fix=False,
        save_report="./validation_report.json"
    )
    
    print("Validation completed using convenience function")
    print("Report saved to validation_report.json")
    
    return results


def example_configuration_based_validation():
    """Example of creating validator from configuration."""
    print("\n=== Configuration-based Validation ===")
    
    # Create sample dataset
    images_dir, labels_dir = create_sample_dataset()
    
    # Example configuration (could be loaded from JSON/YAML)
    config_dict = {
        'dataset_validator': {
            'images_dir': images_dir,
            'labels_dir': labels_dir,
            'image_size': [640, 480],  # Width, Height
            'auto_fix': True
        }
    }
    
    # Create validator from config
    validator = create_validator_from_config(config_dict)
    
    # Validate dataset
    results = validator.validate_dataset()
    
    print("Validator created from configuration")
    print(f"Auto-fix enabled: {validator.auto_fix}")
    print(f"Expected image size: {validator.image_size}")
    
    return results


def analyze_validation_report(report_path: str):
    """Analyze a saved validation report."""
    report_path = Path(report_path)
    if not report_path.exists():
        print(f"Report file not found: {report_path}")
        return
    
    try:
        import json
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        print(f"\n=== Analysis of {report_path} ===")
        summary = report['summary']
        issues = report['issues']
        
        print(f"Total images: {summary['total_images']}")
        print(f"Total labels: {summary['total_labels']}")
        print(f"Valid images: {summary['valid_images']}")
        print(f"Valid labels: {summary['valid_labels']}")
        print(f"Total issues: {summary['total_issues']}")
        
        print(f"\nIssue breakdown:")
        for issue_type, issue_list in issues.items():
            if issue_list:  # Only show non-empty issue lists
                print(f"  {issue_type}: {len(issue_list)}")
                if isinstance(issue_list, list) and issue_list and isinstance(issue_list[0], dict):
                    # Show first few detailed issues
                    for i, issue in enumerate(issue_list[:3]):
                        if 'file' in issue and 'line' in issue:
                            print(f"    - {issue['file']} line {issue['line']}: {issue['issue']}")
                        elif isinstance(issue, str):
                            print(f"    - {issue}")
                    if len(issue_list) > 3:
                        print(f"    ... and {len(issue_list) - 3} more")
        
    except Exception as e:
        print(f"Error analyzing report: {e}")


def main():
    """Main function to run all examples."""
    print("Dataset Validator Examples for Shrimp Detection")
    print("=" * 50)
    
    try:
        import cv2
    except ImportError:
        print("Error: OpenCV is required for the dataset validator.")
        print("Install it with: pip install opencv-python")
        return
    
    # Run examples
    print("\nRunning validation examples...")
    
    basic_results = example_basic_validation()
    auto_fix_results = example_validation_with_auto_fix()
    no_size_results = example_validation_without_size_check()
    cli_results = example_command_line_validation()
    config_results = example_configuration_based_validation()
    
    # Analyze saved report
    print("\n" + "=" * 50)
    print("Report Analysis")
    print("=" * 50)
    analyze_validation_report("./validation_report.json")
    
    # Summary comparison
    print("\n" + "=" * 50)
    print("Validation Summary Comparison")
    print("=" * 50)
    
    examples = [
        ("Basic Validation", basic_results),
        ("With Auto-Fix", auto_fix_results),
        ("No Size Check", no_size_results),
        ("Command Line Style", cli_results),
        ("Configuration-based", config_results)
    ]
    
    for name, results in examples:
        total_issues = (
            len(results.missing_labels) + len(results.empty_labels) +
            len(results.invalid_boxes) + len(results.corrupted_images) +
            len(results.malformed_labels)
        )
        print(f"{name:20} | Images: {results.total_images:2} | Labels: {results.total_labels:2} | Issues: {total_issues:2}")
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nTo validate your own dataset:")
    print("1. Use the DatasetValidator class directly")
    print("2. Use the validate_dataset() convenience function")
    print("3. Use the command-line interface")
    print("4. Create validator from configuration")
    print("\nRecommended workflow:")
    print("1. Run basic validation to identify issues")
    print("2. Fix critical issues (missing labels, corrupted images)")
    print("3. Use auto-fix for minor issues (out-of-bounds boxes)")
    print("4. Re-validate to confirm fixes")
    print("5. Save validation report for documentation")


if __name__ == "__main__":
    main()