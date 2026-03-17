"""
Dataset validation utilities for the shrimp counting system.

This module provides validation functions to ensure dataset quality and
consistency for training and evaluation purposes.
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any
from dataclasses import dataclass
import logging

from core.logging import get_logger
from core.constants import SUPPORTED_VIDEO_FORMATS, SUPPORTED_IMAGE_FORMATS
from dataset.dataset_loader import DatasetLoader, ShrimpAnnotation

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of dataset validation."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    statistics: Dict[str, Any]


@dataclass
class ValidationConfig:
    """Configuration for dataset validation."""
    # Annotation validation
    check_annotation_format: bool = True
    check_annotation_bounds: bool = True
    check_annotation_overlap: bool = True
    min_annotation_area: float = 10.0
    
    # Image validation
    check_image_format: bool = True
    check_image_dimensions: bool = True
    check_image_corruption: bool = True
    min_image_width: int = 64
    min_image_height: int = 64
    max_image_width: int = 4096
    max_image_height: int = 4096
    
    # Video validation
    check_video_format: bool = True
    check_video_duration: bool = True
    check_video_fps: bool = True
    check_video_corruption: bool = True
    min_video_duration: float = 0.1
    max_video_duration: float = 300.0  # 5 minutes
    min_video_fps: float = 1.0
    max_video_fps: float = 120.0
    
    # Dataset validation
    check_class_balance: bool = True
    check_annotation_density: bool = True
    min_annotations_per_sample: int = 0
    max_annotations_per_sample: int = 1000


class DatasetValidator:
    """Validator for shrimp counting datasets."""
    
    def __init__(self, config: Optional[ValidationConfig] = None):
        """
        Initialize dataset validator.
        
        Args:
            config: Validation configuration
        """
        self.config = config or ValidationConfig()
    
    def validate_dataset(
        self,
        dataset_path: Union[str, Path],
        validate_annotations: bool = True,
        validate_images: bool = True,
        validate_videos: bool = True
    ) -> ValidationResult:
        """
        Validate entire dataset.
        
        Args:
            dataset_path: Path to dataset directory
            validate_annotations: Whether to validate annotations
            validate_images: Whether to validate images
            validate_videos: Whether to validate videos
            
        Returns:
            Validation result
        """
        dataset_path = Path(dataset_path)
        errors = []
        warnings = []
        statistics = {}
        
        logger.info(f"Validating dataset at {dataset_path}")
        
        # Initialize dataset loader
        loader = DatasetLoader(dataset_path)
        loader.load_dataset()
        
        # Validate annotations
        if validate_annotations and (loader.video_samples or loader.image_samples):
            ann_result = self._validate_annotations(loader)
            errors.extend(ann_result.errors)
            warnings.extend(ann_result.warnings)
            statistics.update(ann_result.statistics)
        
        # Validate images
        if validate_images and loader.image_samples:
            img_result = self._validate_images(loader.image_samples)
            errors.extend(img_result.errors)
            warnings.extend(img_result.warnings)
            statistics.update(img_result.statistics)
        
        # Validate videos
        if validate_videos and loader.video_samples:
            vid_result = self._validate_videos(loader.video_samples)
            errors.extend(vid_result.errors)
            warnings.extend(vid_result.warnings)
            statistics.update(vid_result.statistics)
        
        # Overall dataset statistics
        statistics.update(loader.get_statistics())
        
        is_valid = len(errors) == 0
        
        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            statistics=statistics
        )
    
    def _validate_annotations(self, loader: DatasetLoader) -> ValidationResult:
        """Validate annotation data."""
        errors = []
        warnings = []
        statistics = {}
        
        total_annotations = 0
        invalid_annotations = 0
        out_of_bounds_annotations = 0
        overlapping_annotations = 0
        
        # Validate video annotations
        for video_sample in loader.video_samples:
            for ann in video_sample.annotations:
                total_annotations += 1
                
                # Check annotation format
                if self.config.check_annotation_format:
                    format_errors = self._validate_annotation_format(ann)
                    errors.extend(format_errors)
                
                # Check annotation bounds
                if self.config.check_annotation_bounds:
                    bound_errors, bound_warnings = self._validate_annotation_bounds(
                        ann, video_sample.width, video_sample.height
                    )
                    errors.extend(bound_errors)
                    warnings.extend(bound_warnings)
                    if bound_errors:
                        out_of_bounds_annotations += 1
                
                # Check annotation overlap
                if self.config.check_annotation_overlap:
                    overlap_warnings = self._validate_annotation_overlap(
                        ann, video_sample.annotations
                    )
                    warnings.extend(overlap_warnings)
                    if overlap_warnings:
                        overlapping_annotations += 1
                
                # Check annotation area
                area = ann.width * ann.height
                if area < self.config.min_annotation_area:
                    warnings.append(
                        f"Annotation in video {video_sample.video_path} has very small area: {area}"
                    )
        
        # Validate image annotations
        for image_sample in loader.image_samples:
            for ann in image_sample.annotations:
                total_annotations += 1
                
                # Check annotation format
                if self.config.check_annotation_format:
                    format_errors = self._validate_annotation_format(ann)
                    errors.extend(format_errors)
                
                # Check annotation bounds
                if self.config.check_annotation_bounds:
                    bound_errors, bound_warnings = self._validate_annotation_bounds(
                        ann, image_sample.width, image_sample.height
                    )
                    errors.extend(bound_errors)
                    warnings.extend(bound_warnings)
                    if bound_errors:
                        out_of_bounds_annotations += 1
                
                # Check annotation overlap
                if self.config.check_annotation_overlap:
                    overlap_warnings = self._validate_annotation_overlap(
                        ann, image_sample.annotations
                    )
                    warnings.extend(overlap_warnings)
                    if overlap_warnings:
                        overlapping_annotations += 1
                
                # Check annotation area
                area = ann.width * ann.height
                if area < self.config.min_annotation_area:
                    warnings.append(
                        f"Annotation in image {image_sample.image_path} has very small area: {area}"
                    )
        
        # Class balance check
        if self.config.check_class_balance:
            class_balance_warnings = self._check_class_balance(loader)
            warnings.extend(class_balance_warnings)
        
        # Annotation density check
        if self.config.check_annotation_density:
            density_warnings = self._check_annotation_density(loader)
            warnings.extend(density_warnings)
        
        statistics.update({
            'total_annotations': total_annotations,
            'invalid_annotations': invalid_annotations,
            'out_of_bounds_annotations': out_of_bounds_annotations,
            'overlapping_annotations': overlapping_annotations,
            'annotation_validity_ratio': (total_annotations - invalid_annotations) / max(total_annotations, 1)
        })
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            statistics=statistics
        )
    
    def _validate_images(self, image_samples: List) -> ValidationResult:
        """Validate image files."""
        errors = []
        warnings = []
        statistics = {}
        
        valid_images = 0
        corrupted_images = 0
        wrong_format_images = 0
        wrong_size_images = 0
        
        for sample in image_samples:
            image_path = sample.image_path
            
            # Check file exists
            if not image_path.exists():
                errors.append(f"Image file does not exist: {image_path}")
                continue
            
            # Check file format
            if self.config.check_image_format:
                if image_path.suffix.lower() not in SUPPORTED_IMAGE_FORMATS:
                    errors.append(f"Unsupported image format: {image_path}")
                    wrong_format_images += 1
                    continue
            
            # Check image corruption
            if self.config.check_image_corruption:
                try:
                    image = cv2.imread(str(image_path))
                    if image is None:
                        errors.append(f"Corrupted image file: {image_path}")
                        corrupted_images += 1
                        continue
                except Exception as e:
                    errors.append(f"Error reading image {image_path}: {e}")
                    corrupted_images += 1
                    continue
            
            # Check image dimensions
            if self.config.check_image_dimensions:
                try:
                    image = cv2.imread(str(image_path))
                    height, width = image.shape[:2]
                    
                    if (width < self.config.min_image_width or height < self.config.min_image_height or
                        width > self.config.max_image_width or height > self.config.max_image_height):
                        warnings.append(
                            f"Image {image_path} has unusual dimensions: {width}x{height}"
                        )
                        wrong_size_images += 1
                except Exception as e:
                    errors.append(f"Error checking dimensions of image {image_path}: {e}")
            
            valid_images += 1
        
        statistics.update({
            'total_images': len(image_samples),
            'valid_images': valid_images,
            'corrupted_images': corrupted_images,
            'wrong_format_images': wrong_format_images,
            'wrong_size_images': wrong_size_images,
            'image_validity_ratio': valid_images / max(len(image_samples), 1)
        })
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            statistics=statistics
        )
    
    def _validate_videos(self, video_samples: List) -> ValidationResult:
        """Validate video files."""
        errors = []
        warnings = []
        statistics = {}
        
        valid_videos = 0
        corrupted_videos = 0
        wrong_format_videos = 0
        wrong_duration_videos = 0
        wrong_fps_videos = 0
        
        for sample in video_samples:
            video_path = sample.video_path
            
            # Check file exists
            if not video_path.exists():
                errors.append(f"Video file does not exist: {video_path}")
                continue
            
            # Check file format
            if self.config.check_video_format:
                if video_path.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
                    errors.append(f"Unsupported video format: {video_path}")
                    wrong_format_videos += 1
                    continue
            
            # Check video properties
            try:
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    errors.append(f"Cannot open video file: {video_path}")
                    corrupted_videos += 1
                    continue
                
                # Check duration
                if self.config.check_video_duration:
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    duration = frame_count / fps if fps > 0 else 0
                    
                    if duration < self.config.min_video_duration or duration > self.config.max_video_duration:
                        warnings.append(
                            f"Video {video_path} has unusual duration: {duration:.2f}s"
                        )
                        wrong_duration_videos += 1
                
                # Check FPS
                if self.config.check_video_fps:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if fps < self.config.min_video_fps or fps > self.config.max_video_fps:
                        warnings.append(f"Video {video_path} has unusual FPS: {fps}")
                        wrong_fps_videos += 1
                
                cap.release()
                valid_videos += 1
                
            except Exception as e:
                errors.append(f"Error validating video {video_path}: {e}")
                corrupted_videos += 1
        
        statistics.update({
            'total_videos': len(video_samples),
            'valid_videos': valid_videos,
            'corrupted_videos': corrupted_videos,
            'wrong_format_videos': wrong_format_videos,
            'wrong_duration_videos': wrong_duration_videos,
            'wrong_fps_videos': wrong_fps_videos,
            'video_validity_ratio': valid_videos / max(len(video_samples), 1)
        })
        
        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            statistics=statistics
        )
    
    def _validate_annotation_format(self, annotation: ShrimpAnnotation) -> List[str]:
        """Validate annotation format."""
        errors = []
        
        # Check required fields
        if not isinstance(annotation.x, (int, float)) or annotation.x < 0:
            errors.append(f"Invalid x coordinate: {annotation.x}")
        
        if not isinstance(annotation.y, (int, float)) or annotation.y < 0:
            errors.append(f"Invalid y coordinate: {annotation.y}")
        
        if not isinstance(annotation.width, (int, float)) or annotation.width <= 0:
            errors.append(f"Invalid width: {annotation.width}")
        
        if not isinstance(annotation.height, (int, float)) or annotation.height <= 0:
            errors.append(f"Invalid height: {annotation.height}")
        
        if not isinstance(annotation.confidence, (int, float)) or not (0 <= annotation.confidence <= 1):
            errors.append(f"Invalid confidence: {annotation.confidence}")
        
        if not isinstance(annotation.class_id, int) or annotation.class_id < 0:
            errors.append(f"Invalid class_id: {annotation.class_id}")
        
        return errors
    
    def _validate_annotation_bounds(
        self,
        annotation: ShrimpAnnotation,
        width: int,
        height: int
    ) -> Tuple[List[str], List[str]]:
        """Validate annotation bounds within image/video dimensions."""
        errors = []
        warnings = []
        
        # Check if annotation is completely outside image bounds
        if (annotation.x >= width or annotation.y >= height or
            annotation.x + annotation.width <= 0 or annotation.y + annotation.height <= 0):
            errors.append(f"Annotation completely outside bounds: {annotation.x}, {annotation.y}, {annotation.width}x{annotation.height}")
        
        # Check if annotation partially outside bounds
        if (annotation.x < 0 or annotation.y < 0 or
            annotation.x + annotation.width > width or annotation.y + annotation.height > height):
            warnings.append(f"Annotation partially outside bounds: {annotation.x}, {annotation.y}, {annotation.width}x{annotation.height}")
        
        return errors, warnings
    
    def _validate_annotation_overlap(
        self,
        annotation: ShrimpAnnotation,
        all_annotations: List[ShrimpAnnotation]
    ) -> List[str]:
        """Check for overlapping annotations."""
        warnings = []
        
        for other_ann in all_annotations:
            if annotation == other_ann:
                continue
            
            # Calculate overlap
            x_overlap = max(0, min(annotation.x + annotation.width, other_ann.x + other_ann.width) - max(annotation.x, other_ann.x))
            y_overlap = max(0, min(annotation.y + annotation.height, other_ann.y + other_ann.height) - max(annotation.y, other_ann.y))
            
            if x_overlap > 0 and y_overlap > 0:
                overlap_area = x_overlap * y_overlap
                ann_area = annotation.width * annotation.height
                other_area = other_ann.width * other_ann.height
                
                overlap_ratio = overlap_area / min(ann_area, other_area)
                
                if overlap_ratio > 0.5:  # More than 50% overlap
                    warnings.append(f"High overlap between annotations: {overlap_ratio:.2f}")
        
        return warnings
    
    def _check_class_balance(self, loader: DatasetLoader) -> List[str]:
        """Check class balance in annotations."""
        warnings = []
        
        class_counts = {}
        
        # Count classes in video annotations
        for sample in loader.video_samples:
            for ann in sample.annotations:
                class_id = ann.class_id
                class_counts[class_id] = class_counts.get(class_id, 0) + 1
        
        # Count classes in image annotations
        for sample in loader.image_samples:
            for ann in sample.annotations:
                class_id = ann.class_id
                class_counts[class_id] = class_counts.get(class_id, 0) + 1
        
        if len(class_counts) > 1:
            max_count = max(class_counts.values())
            min_count = min(class_counts.values())
            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
            
            if imbalance_ratio > 10:  # 10:1 ratio
                warnings.append(f"High class imbalance detected: {imbalance_ratio:.2f}")
        
        return warnings
    
    def _check_annotation_density(self, loader: DatasetLoader) -> List[str]:
        """Check annotation density per sample."""
        warnings = []
        
        # Check video samples
        for sample in loader.video_samples:
            density = len(sample.annotations) / max(sample.frame_count, 1)
            if density > self.config.max_annotations_per_sample:
                warnings.append(f"High annotation density in video {sample.video_path}: {density:.2f} annotations/frame")
        
        # Check image samples
        for sample in loader.image_samples:
            density = len(sample.annotations)
            if density > self.config.max_annotations_per_sample:
                warnings.append(f"High annotation density in image {sample.image_path}: {density} annotations")
        
        return warnings
    
    def save_validation_report(
        self,
        result: ValidationResult,
        output_path: Union[str, Path]
    ) -> None:
        """Save validation report to JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = {
            'validation_summary': {
                'is_valid': result.is_valid,
                'total_errors': len(result.errors),
                'total_warnings': len(result.warnings)
            },
            'errors': result.errors,
            'warnings': result.warnings,
            'statistics': result.statistics,
            'timestamp': str(result.statistics.get('timestamp', ''))
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Validation report saved to {output_path}")