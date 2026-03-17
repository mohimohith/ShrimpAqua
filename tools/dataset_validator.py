"""
Dataset Validator for Shrimp Detection Datasets.

This module provides comprehensive validation for shrimp detection datasets,
checking for common issues that can affect training quality and model performance.
"""

import os
import cv2
import logging
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set, Any
from dataclasses import dataclass, asdict
from collections import defaultdict
import numpy as np
from PIL import Image


logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Data class representing validation results."""
    total_images: int = 0
    total_labels: int = 0
    missing_labels: List[str] = None
    empty_labels: List[str] = None
    invalid_boxes: List[Dict[str, Any]] = None
    corrupted_images: List[str] = None
    duplicate_images: List[List[str]] = None
    out_of_bounds_boxes: List[Dict[str, Any]] = None
    malformed_labels: List[str] = None
    warnings: List[str] = None
    
    def __post_init__(self):
        if self.missing_labels is None:
            self.missing_labels = []
        if self.empty_labels is None:
            self.empty_labels = []
        if self.invalid_boxes is None:
            self.invalid_boxes = []
        if self.corrupted_images is None:
            self.corrupted_images = []
        if self.duplicate_images is None:
            self.duplicate_images = []
        if self.out_of_bounds_boxes is None:
            self.out_of_bounds_boxes = []
        if self.malformed_labels is None:
            self.malformed_labels = []
        if self.warnings is None:
            self.warnings = []


class DatasetValidator:
    """
    Comprehensive dataset validator for shrimp detection datasets.
    
    Features:
    - Missing label file detection
    - Empty label detection
    - Invalid bounding box validation
    - Image corruption detection
    - Duplicate image detection
    - Bounding box bounds checking
    - Malformed label file detection
    - Automatic issue fixing (optional)
    - Detailed validation reporting
    """
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        image_size: Optional[Tuple[int, int]] = None,
        auto_fix: bool = False
    ):
        """
        Initialize the dataset validator.
        
        Args:
            images_dir: Directory containing image files
            labels_dir: Directory containing label files (YOLO format)
            image_size: Expected image size (width, height) for validation
            auto_fix: Whether to automatically fix minor issues
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_size = image_size
        self.auto_fix = auto_fix
        
        # Validation results
        self.results = ValidationResult()
        
        # Internal state
        self.image_files: List[Path] = []
        self.label_files: List[Path] = []
        self.image_hashes: Dict[str, str] = {}
        self.filename_to_path: Dict[str, Path] = {}
        
        logger.info(f"Dataset validator initialized:")
        logger.info(f"  Images: {self.images_dir}")
        logger.info(f"  Labels: {self.labels_dir}")
        logger.info(f"  Expected size: {self.image_size}")
        logger.info(f"  Auto-fix: {self.auto_fix}")
    
    def validate_dataset(self) -> ValidationResult:
        """
        Perform complete dataset validation.
        
        Returns:
            ValidationResult containing all validation results
        """
        logger.info("Starting comprehensive dataset validation...")
        
        # Reset results
        self.results = ValidationResult()
        self.image_hashes = {}
        self.filename_to_path = {}
        
        try:
            # Load file lists
            self._load_file_lists()
            
            # Validate images
            self.validate_images()
            
            # Validate labels
            self.validate_labels()
            
            # Check bounding box validity
            self.check_bbox_validity()
            
            # Check for duplicates
            self._check_duplicates()
            
            # Generate summary
            self._generate_summary()
            
            logger.info("Dataset validation completed successfully")
            return self.results
            
        except Exception as e:
            logger.error(f"Error during dataset validation: {e}")
            raise
    
    def validate_images(self) -> None:
        """Validate image files for corruption and basic properties."""
        logger.info("Validating image files...")
        
        for image_path in self.image_files:
            try:
                # Check if image can be opened and read
                with Image.open(image_path) as img:
                    img.verify()  # Verify image integrity
                
                # Check image properties using OpenCV for consistency with training
                image = cv2.imread(str(image_path))
                if image is None:
                    self.results.corrupted_images.append(str(image_path))
                    self.results.warnings.append(f"Corrupted image: {image_path}")
                    continue
                
                # Check image size if specified
                if self.image_size:
                    height, width = image.shape[:2]
                    expected_width, expected_height = self.image_size
                    if width != expected_width or height != expected_height:
                        self.results.warnings.append(
                            f"Image size mismatch: {image_path} "
                            f"({width}x{height} vs expected {expected_width}x{expected_height})"
                        )
                
                # Calculate image hash for duplicate detection
                image_hash = self._calculate_image_hash(image)
                filename = image_path.stem
                self.filename_to_path[filename] = image_path
                
                if image_hash in self.image_hashes:
                    # Found duplicate
                    existing_file = self.image_hashes[image_hash]
                    # Find existing duplicate group or create new one
                    found_group = False
                    for group in self.results.duplicate_images:
                        if filename in group or existing_file in group:
                            if filename not in group:
                                group.append(filename)
                            found_group = True
                            break
                    
                    if not found_group:
                        self.results.duplicate_images.append([existing_file, filename])
                else:
                    self.image_hashes[image_hash] = filename
                
            except Exception as e:
                logger.warning(f"Failed to validate image {image_path}: {e}")
                self.results.corrupted_images.append(str(image_path))
                self.results.warnings.append(f"Cannot read image: {image_path} - {e}")
        
        self.results.total_images = len(self.image_files)
        logger.info(f"Image validation completed: {len(self.image_files)} images checked")
    
    def validate_labels(self) -> None:
        """Validate label files for missing files, empty labels, and malformed content."""
        logger.info("Validating label files...")
        
        # Check for missing label files
        for image_path in self.image_files:
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                self.results.missing_labels.append(str(image_path))
                self.results.warnings.append(f"Missing label file: {label_path}")
                continue
            
            self.label_files.append(label_path)
            self.results.total_labels += 1
            
            # Check for empty label files
            try:
                with open(label_path, 'r') as f:
                    content = f.read().strip()
                    if not content:
                        self.results.empty_labels.append(str(label_path))
                        self.results.warnings.append(f"Empty label file: {label_path}")
                        continue
                    
                    # Check for malformed lines
                    lines = content.split('\n')
                    for line_num, line in enumerate(lines, 1):
                        if not line.strip():
                            continue
                        
                        parts = line.strip().split()
                        if len(parts) != 5:
                            self.results.malformed_labels.append(str(label_path))
                            self.results.warnings.append(
                                f"Malformed label line {line_num} in {label_path}: "
                                f"expected 5 values, got {len(parts)}"
                            )
                            break  # Only report once per file
                            
            except Exception as e:
                self.results.malformed_labels.append(str(label_path))
                self.results.warnings.append(f"Cannot read label file {label_path}: {e}")
        
        logger.info(f"Label validation completed: {len(self.label_files)} label files checked")
    
    def check_bbox_validity(self) -> None:
        """Check bounding box validity including format and bounds."""
        logger.info("Checking bounding box validity...")
        
        for label_path in self.label_files:
            try:
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                for line_num, line in enumerate(lines, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) != 5:
                        continue  # Already reported in validate_labels
                    
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Check class ID
                        if class_id < 0:
                            self.results.invalid_boxes.append({
                                'file': str(label_path),
                                'line': line_num,
                                'issue': f'Invalid class ID: {class_id}',
                                'value': class_id
                            })
                            continue
                        
                        # Check bounding box values are in valid range (0.0 to 1.0 for YOLO)
                        bbox_values = [x_center, y_center, width, height]
                        for i, val in enumerate(bbox_values):
                            if not (0.0 <= val <= 1.0):
                                param_names = ['x_center', 'y_center', 'width', 'height']
                                self.results.invalid_boxes.append({
                                    'file': str(label_path),
                                    'line': line_num,
                                    'issue': f'Invalid {param_names[i]}: {val} (must be 0.0-1.0)',
                                    'value': val
                                })
                        
                        # Check if bounding box is too small (potential annotation error)
                        if width < 0.01 or height < 0.01:
                            self.results.warnings.append(
                                f"Very small bounding box in {label_path} line {line_num}: "
                                f"{width:.4f}x{height:.4f}"
                            )
                        
                        # Check if bounding box is too large (potential annotation error)
                        if width > 0.9 or height > 0.9:
                            self.results.warnings.append(
                                f"Very large bounding box in {label_path} line {line_num}: "
                                f"{width:.4f}x{height:.4f}"
                            )
                        
                        # Check bounds if image size is specified
                        if self.image_size:
                            img_w, img_h = self.image_size
                            
                            # Convert normalized coordinates to pixel coordinates
                            x1_px = (x_center - width/2) * img_w
                            y1_px = (y_center - height/2) * img_h
                            x2_px = (x_center + width/2) * img_w
                            y2_px = (y_center + height/2) * img_h
                            
                            # Check if bounding box is outside image bounds
                            if (x1_px < 0 or y1_px < 0 or 
                                x2_px > img_w or y2_px > img_h):
                                
                                self.results.out_of_bounds_boxes.append({
                                    'file': str(label_path),
                                    'line': line_num,
                                    'issue': f'Bounding box outside image bounds: '
                                           f'({x1_px:.1f}, {y1_px:.1f}, {x2_px:.1f}, {y2_px:.1f})',
                                    'bbox': [x_center, y_center, width, height],
                                    'pixel_bbox': [x1_px, y1_px, x2_px, y2_px]
                                })
                                
                                # Auto-fix out of bounds boxes if enabled
                                if self.auto_fix:
                                    self._fix_out_of_bounds_bbox(label_path, line_num, 
                                                               x_center, y_center, width, height)
                    
                    except ValueError as e:
                        self.results.invalid_boxes.append({
                            'file': str(label_path),
                            'line': line_num,
                            'issue': f'Invalid numeric value: {e}',
                            'value': line
                        })
                        
            except Exception as e:
                logger.warning(f"Error checking bounding boxes in {label_path}: {e}")
        
        logger.info(f"Bounding box validation completed")
    
    def _fix_out_of_bounds_bbox(
        self, 
        label_path: Path, 
        line_num: int, 
        x_center: float, 
        y_center: float, 
        width: float, 
        height: float
    ) -> None:
        """Fix out-of-bounds bounding box by clipping to image bounds."""
        if not self.image_size:
            return
        
        img_w, img_h = self.image_size
        
        # Calculate pixel coordinates
        x1_px = max(0, min((x_center - width/2) * img_w, img_w))
        y1_px = max(0, min((y_center - height/2) * img_h, img_h))
        x2_px = max(0, min((x_center + width/2) * img_w, img_w))
        y2_px = max(0, min((y_center + height/2) * img_h, img_h))
        
        # Convert back to normalized coordinates
        new_x_center = ((x1_px + x2_px) / 2) / img_w
        new_y_center = ((y1_px + y2_px) / 2) / img_h
        new_width = (x2_px - x1_px) / img_w
        new_height = (y2_px - y1_px) / img_h
        
        # Read and update the label file
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            if 0 <= line_num - 1 < len(lines):
                # Update the line with fixed coordinates
                lines[line_num - 1] = f"0 {new_x_center:.6f} {new_y_center:.6f} {new_width:.6f} {new_height:.6f}\n"
                
                with open(label_path, 'w') as f:
                    f.writelines(lines)
                
                self.results.warnings.append(f"Auto-fixed out-of-bounds bbox in {label_path} line {line_num}")
                
        except Exception as e:
            logger.warning(f"Failed to auto-fix bbox in {label_path}: {e}")
    
    def _check_duplicates(self) -> None:
        """Check for duplicate images based on hash comparison."""
        if not self.results.duplicate_images:
            return
        
        logger.info(f"Found {len(self.results.duplicate_images)} groups of duplicate images")
        for i, duplicate_group in enumerate(self.results.duplicate_images):
            duplicate_paths = [self.filename_to_path[filename] for filename in duplicate_group]
            logger.warning(f"Duplicate group {i+1}: {[str(p) for p in duplicate_paths]}")
    
    def _load_file_lists(self) -> None:
        """Load lists of image and label files."""
        if not self.images_dir.exists():
            raise ValueError(f"Images directory not found: {self.images_dir}")
        
        if not self.labels_dir.exists():
            raise ValueError(f"Labels directory not found: {self.labels_dir}")
        
        # Find image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        self.image_files = []
        for ext in image_extensions:
            self.image_files.extend(list(self.images_dir.glob(f"*{ext}")))
            self.image_files.extend(list(self.images_dir.glob(f"*{ext.upper()}")))
        
        if not self.image_files:
            logger.warning(f"No image files found in {self.images_dir}")
        
        logger.info(f"Found {len(self.image_files)} image files")
    
    def _calculate_image_hash(self, image: np.ndarray) -> str:
        """Calculate hash for image to detect duplicates."""
        # Resize to small size for faster comparison
        small_image = cv2.resize(image, (32, 32))
        # Convert to grayscale
        gray = cv2.cvtColor(small_image, cv2.COLOR_BGR2GRAY)
        # Calculate hash
        return hashlib.md5(gray.tobytes()).hexdigest()
    
    def _generate_summary(self) -> None:
        """Generate validation summary statistics."""
        total_issues = (
            len(self.results.missing_labels) +
            len(self.results.empty_labels) +
            len(self.results.invalid_boxes) +
            len(self.results.corrupted_images) +
            len(self.results.malformed_labels) +
            sum(len(group) for group in self.results.duplicate_images)
        )
        
        valid_images = self.results.total_images - len(self.results.missing_labels) - len(self.results.corrupted_images)
        valid_labels = self.results.total_labels - len(self.results.empty_labels) - len(self.results.malformed_labels)
        
        self.results.warnings.append(f"Validation Summary:")
        self.results.warnings.append(f"  Total images: {self.results.total_images}")
        self.results.warnings.append(f"  Total labels: {self.results.total_labels}")
        self.results.warnings.append(f"  Valid images: {valid_images}")
        self.results.warnings.append(f"  Valid labels: {valid_labels}")
        self.results.warnings.append(f"  Total issues found: {total_issues}")
        self.results.warnings.append(f"  Missing labels: {len(self.results.missing_labels)}")
        self.results.warnings.append(f"  Empty labels: {len(self.results.empty_labels)}")
        self.results.warnings.append(f"  Invalid boxes: {len(self.results.invalid_boxes)}")
        self.results.warnings.append(f"  Corrupted images: {len(self.results.corrupted_images)}")
        self.results.warnings.append(f"  Malformed labels: {len(self.results.malformed_labels)}")
        self.results.warnings.append(f"  Duplicate image groups: {len(self.results.duplicate_images)}")
        self.results.warnings.append(f"  Out of bounds boxes: {len(self.results.out_of_bounds_boxes)}")
    
    def get_validation_report(self) -> Dict[str, Any]:
        """Get validation report in dictionary format."""
        return {
            "summary": {
                "total_images": self.results.total_images,
                "total_labels": self.results.total_labels,
                "valid_images": self.results.total_images - len(self.results.missing_labels) - len(self.results.corrupted_images),
                "valid_labels": self.results.total_labels - len(self.results.empty_labels) - len(self.results.malformed_labels),
                "total_issues": len([
                    self.results.missing_labels, self.results.empty_labels,
                    self.results.invalid_boxes, self.results.corrupted_images,
                    self.results.malformed_labels
                ])
            },
            "issues": {
                "missing_labels": self.results.missing_labels,
                "empty_labels": self.results.empty_labels,
                "invalid_boxes": self.results.invalid_boxes,
                "corrupted_images": self.results.corrupted_images,
                "malformed_labels": self.results.malformed_labels,
                "duplicate_images": self.results.duplicate_images,
                "out_of_bounds_boxes": self.results.out_of_bounds_boxes
            },
            "warnings": self.results.warnings
        }
    
    def save_validation_report(self, output_path: str) -> None:
        """Save validation report to JSON file."""
        report = self.get_validation_report()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Validation report saved to {output_path}")
    
    def print_validation_summary(self) -> None:
        """Print validation summary to console."""
        print("\n" + "="*60)
        print("DATASET VALIDATION SUMMARY")
        print("="*60)
        
        print(f"Total images: {self.results.total_images}")
        print(f"Total labels: {self.results.total_labels}")
        print(f"Missing labels: {len(self.results.missing_labels)}")
        print(f"Empty labels: {len(self.results.empty_labels)}")
        print(f"Invalid boxes: {len(self.results.invalid_boxes)}")
        print(f"Corrupted images: {len(self.results.corrupted_images)}")
        print(f"Malformed labels: {len(self.results.malformed_labels)}")
        print(f"Duplicate image groups: {len(self.results.duplicate_images)}")
        print(f"Out of bounds boxes: {len(self.results.out_of_bounds_boxes)}")
        print(f"Total warnings: {len(self.results.warnings)}")
        
        if self.results.missing_labels:
            print(f"\nMissing labels ({len(self.results.missing_labels)}):")
            for img in self.results.missing_labels[:5]:  # Show first 5
                print(f"  - {img}")
            if len(self.results.missing_labels) > 5:
                print(f"  ... and {len(self.results.missing_labels) - 5} more")
        
        if self.results.invalid_boxes:
            print(f"\nInvalid boxes ({len(self.results.invalid_boxes)}):")
            for box in self.results.invalid_boxes[:3]:  # Show first 3
                print(f"  - {box['file']} line {box['line']}: {box['issue']}")
            if len(self.results.invalid_boxes) > 3:
                print(f"  ... and {len(self.results.invalid_boxes) - 3} more")
        
        if self.results.corrupted_images:
            print(f"\nCorrupted images ({len(self.results.corrupted_images)}):")
            for img in self.results.corrupted_images[:3]:
                print(f"  - {img}")
            if len(self.results.corrupted_images) > 3:
                print(f"  ... and {len(self.results.corrupted_images) - 3} more")
        
        print("\n" + "="*60)


def validate_dataset(
    images_dir: str,
    labels_dir: str,
    image_size: Optional[Tuple[int, int]] = None,
    auto_fix: bool = False,
    save_report: Optional[str] = None
) -> ValidationResult:
    """
    Convenience function to validate a dataset.
    
    Args:
        images_dir: Directory containing image files
        labels_dir: Directory containing label files
        image_size: Expected image size (width, height)
        auto_fix: Whether to automatically fix minor issues
        save_report: Optional path to save validation report
    
    Returns:
        ValidationResult containing validation results
    """
    validator = DatasetValidator(images_dir, labels_dir, image_size, auto_fix)
    results = validator.validate_dataset()
    
    # Print summary
    validator.print_validation_summary()
    
    # Save report if requested
    if save_report:
        validator.save_validation_report(save_report)
    
    return results


def create_validator_from_config(config: Dict[str, Any]) -> DatasetValidator:
    """
    Create dataset validator from configuration.
    
    Args:
        config: Configuration dictionary with validator settings
    
    Returns:
        Configured DatasetValidator instance
    """
    validator_config = config.get('dataset_validator', {})
    
    return DatasetValidator(
        images_dir=validator_config.get('images_dir', './data/images'),
        labels_dir=validator_config.get('labels_dir', './data/labels'),
        image_size=validator_config.get('image_size'),
        auto_fix=validator_config.get('auto_fix', False)
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Dataset Validator for Shrimp Detection")
    parser.add_argument("--images-dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--labels-dir", type=str, required=True, help="Directory containing labels")
    parser.add_argument("--image-size", type=str, help="Expected image size (width,height)")
    parser.add_argument("--auto-fix", action="store_true", help="Automatically fix minor issues")
    parser.add_argument("--save-report", type=str, help="Save validation report to JSON file")
    parser.add_argument("--quiet", action="store_true", help="Suppress detailed output")
    
    args = parser.parse_args()
    
    # Parse image size
    image_size = None
    if args.image_size:
        try:
            width, height = map(int, args.image_size.split(','))
            image_size = (width, height)
        except ValueError:
            print("Error: image-size must be in format 'width,height' (e.g., '1280,720')")
            exit(1)
    
    try:
        # Validate dataset
        results = validate_dataset(
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            image_size=image_size,
            auto_fix=args.auto_fix,
            save_report=args.save_report
        )
        
        # Print final status
        total_issues = (
            len(results.missing_labels) + len(results.empty_labels) +
            len(results.invalid_boxes) + len(results.corrupted_images) +
            len(results.malformed_labels)
        )
        
        if total_issues == 0:
            print("\n✅ Dataset validation PASSED - No critical issues found!")
        else:
            print(f"\n⚠️  Dataset validation completed with {total_issues} issues found.")
            print("Please review the issues above and fix them before training.")
        
    except Exception as e:
        print(f"❌ Dataset validation FAILED: {e}")
        exit(1)