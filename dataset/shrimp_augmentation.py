"""
Shrimp Larvae Data Augmentation Pipeline Module.

This module provides the ShrimpAugmentationPipeline class for applying data
augmentation to shrimp larvae images. It uses Albumentations for robust
augmentation while maintaining correct bounding box coordinates.

Designed specifically for shrimp larvae detection where:
- Shrimp are very small and semi-transparent
- Model must be robust to environmental variations
- Augmentations should simulate real hatchery environments
"""

import logging
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
import numpy as np
import cv2

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError:
    raise ImportError(
        "Albumentations is required for data augmentation. "
        "Install it with: pip install albumentations"
    )

from core.logging import get_logger
from core.config import config

logger = get_logger(__name__)


class ShrimpAugmentationPipeline:
    """
    Data augmentation pipeline for shrimp larvae images.
    
    Uses Albumentations to apply realistic augmentations that simulate
    hatchery environment variations while maintaining correct bounding box
    coordinates.
    
    Features:
    - Brightness/contrast adjustment
    - Gaussian blur
    - Image noise
    - Rotation (-10° to +10°)
    - Horizontal flip
    - Slight perspective distortion
    - Bounding box validation and clipping
    """
    
    def __init__(
        self,
        enable_brightness_contrast: bool = True,
        brightness_limit: float = 0.2,
        contrast_limit: float = 0.2,
        
        enable_gaussian_blur: bool = True,
        blur_limit: Tuple[int, int] = (1, 3),
        blur_probability: float = 0.3,
        
        enable_noise: bool = True,
        noise_limit: float = 0.05,
        noise_probability: float = 0.3,
        
        enable_rotation: bool = True,
        rotation_limit: float = 10.0,
        rotation_probability: float = 0.5,
        
        enable_horizontal_flip: bool = True,
        flip_probability: float = 0.5,
        
        enable_perspective: bool = True,
        perspective_scale: float = 0.05,
        perspective_probability: float = 0.3,
        
        image_size: Tuple[int, int] = (640, 640),
        normalize: bool = True,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        p: float = 1.0
    ):
        """
        Initialize the augmentation pipeline.
        
        Args:
            enable_brightness_contrast: Enable brightness/contrast adjustment
            brightness_limit: Brightness adjustment limit (-limit to +limit)
            contrast_limit: Contrast adjustment limit (-limit to +limit)
            
            enable_gaussian_blur: Enable Gaussian blur
            blur_limit: Blur kernel size range (min, max)
            blur_probability: Probability of applying blur
            
            enable_noise: Enable image noise
            noise_limit: Noise intensity limit
            noise_probability: Probability of applying noise
            
            enable_rotation: Enable rotation
            rotation_limit: Maximum rotation angle in degrees
            rotation_probability: Probability of applying rotation
            
            enable_horizontal_flip: Enable horizontal flip
            flip_probability: Probability of applying flip
            
            enable_perspective: Enable perspective distortion
            perspective_scale: Perspective distortion scale
            perspective_probability: Probability of applying perspective
            
            image_size: Target image size (height, width)
            normalize: Whether to normalize image
            mean: Normalization mean values
            std: Normalization standard deviation values
            p: Overall probability of applying augmentations
        """
        self.image_size = image_size
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.p = p
        
        # Configuration
        self.config = {
            'brightness_contrast': {
                'enabled': enable_brightness_contrast,
                'brightness_limit': brightness_limit,
                'contrast_limit': contrast_limit
            },
            'gaussian_blur': {
                'enabled': enable_gaussian_blur,
                'blur_limit': blur_limit,
                'probability': blur_probability
            },
            'noise': {
                'enabled': enable_noise,
                'noise_limit': noise_limit,
                'probability': noise_probability
            },
            'rotation': {
                'enabled': enable_rotation,
                'rotation_limit': rotation_limit,
                'probability': rotation_probability
            },
            'horizontal_flip': {
                'enabled': enable_horizontal_flip,
                'probability': flip_probability
            },
            'perspective': {
                'enabled': enable_perspective,
                'perspective_scale': perspective_scale,
                'probability': perspective_probability
            }
        }
        
        # Build augmentation pipeline
        self.transform = self._build_pipeline()
        
        logger.info(
            f"ShrimpAugmentationPipeline initialized with configuration: "
            f"brightness_contrast={self.config['brightness_contrast']['enabled']}, "
            f"gaussian_blur={self.config['gaussian_blur']['enabled']}, "
            f"noise={self.config['noise']['enabled']}, "
            f"rotation={self.config['rotation']['enabled']}, "
            f"horizontal_flip={self.config['horizontal_flip']['enabled']}, "
            f"perspective={self.config['perspective']['enabled']}, "
            f"image_size={self.image_size}, "
            f"normalize={self.normalize}"
        )
    
    def _build_pipeline(self) -> A.Compose:
        """
        Build the Albumentations augmentation pipeline.
        
        Returns:
            Configured Albumentations Compose object
        """
        transforms_list = []
        
        # Resize to target size
        transforms_list.append(
            A.Resize(
                height=self.image_size[0],
                width=self.image_size[1],
                interpolation=cv2.INTER_LINEAR,
                always_apply=True
            )
        )
        
        # Geometric transformations (applied with specific probabilities)
        if self.config['rotation']['enabled']:
            transforms_list.append(
                A.Rotate(
                    limit=self.config['rotation']['rotation_limit'],
                    p=self.config['rotation']['probability']
                )
            )
        
        if self.config['horizontal_flip']['enabled']:
            transforms_list.append(
                A.HorizontalFlip(p=self.config['horizontal_flip']['probability'])
            )
        
        if self.config['perspective']['enabled']:
            transforms_list.append(
                A.Perspective(
                    scale=self.config['perspective']['perspective_scale'],
                    p=self.config['perspective']['probability']
                )
            )
        
        # Photometric transformations (applied with specific probabilities)
        if self.config['brightness_contrast']['enabled']:
            transforms_list.append(
                A.RandomBrightnessContrast(
                    brightness_limit=self.config['brightness_contrast']['brightness_limit'],
                    contrast_limit=self.config['brightness_contrast']['contrast_limit'],
                    p=1.0  # Always apply when enabled, controlled by overall p
                )
            )
        
        if self.config['gaussian_blur']['enabled']:
            transforms_list.append(
                A.GaussianBlur(
                    blur_limit=self.config['gaussian_blur']['blur_limit'],
                    p=self.config['gaussian_blur']['probability']
                )
            )
        
        if self.config['noise']['enabled']:
            transforms_list.append(
                A.GaussNoise(
                    var_limit=(0.0, self.config['noise']['noise_limit'] ** 2),
                    p=self.config['noise']['probability']
                )
            )
        
        # Color adjustments to simulate hatchery lighting variations
        transforms_list.append(
            A.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1,
                hue=0.05,
                p=0.5
            )
        )
        
        # Random shadow simulation (common in hatchery environments)
        transforms_list.append(
            A.RandomShadow(
                shadow_roi=(0, 0.5, 1, 1),
                num_shadows_lower=1,
                num_shadows_upper=3,
                shadow_dimension=5,
                p=0.3
            )
        )
        
        # Normalize and convert to tensor
        if self.normalize:
            transforms_list.append(
                A.Normalize(mean=self.mean, std=self.std, always_apply=True)
            )
        
        transforms_list.append(ToTensorV2())
        
        return A.Compose(
            transforms_list,
            bbox_params=A.BboxParams(
                format='yolo',  # YOLO format: (x_center, y_center, width, height)
                label_fields=['class_labels'],
                min_visibility=0.1,  # Minimum visibility after augmentation
                clip=True  # Clip bounding boxes to image boundaries
            )
        )
    
    def augment(
        self,
        image: Union[np.ndarray, str, Path],
        bounding_boxes: List[Tuple[float, float, float, float]] = None,
        class_labels: List[int] = None
    ) -> Dict[str, Any]:
        """
        Apply augmentation to image and bounding boxes.
        
        Args:
            image: Input image as numpy array, or path to image file
            bounding_boxes: List of bounding boxes in YOLO format
                           (x_center, y_center, width, height) - normalized
            class_labels: List of class labels corresponding to bounding boxes
            
        Returns:
            Dictionary containing augmented image and updated bounding boxes
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise ValueError(f"Could not load image from path: {image}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Handle case with no bounding boxes
        if bounding_boxes is None or len(bounding_boxes) == 0:
            bounding_boxes = []
            class_labels = []
        else:
            if class_labels is None:
                class_labels = [0] * len(bounding_boxes)
        
        # Prepare albumentations input
        transform_input = {
            'image': image,
            'bboxes': bounding_boxes,
            'class_labels': class_labels
        }
        
        # Apply augmentation
        augmented = self.transform(**transform_input)
        
        # Extract results
        augmented_image = augmented['image']
        augmented_bboxes = augmented['bboxes']
        augmented_class_labels = augmented['class_labels']
        
        # Validate and clip bounding boxes
        augmented_bboxes, augmented_class_labels = self._validate_bounding_boxes(
            augmented_bboxes, augmented_class_labels, self.image_size
        )
        
        result = {
            'image': augmented_image,
            'bounding_boxes': augmented_bboxes,
            'class_labels': augmented_class_labels,
            'original_bounding_boxes': bounding_boxes,
            'original_class_labels': class_labels,
            'augmentation_applied': True
        }
        
        logger.debug(
            f"Augmentation applied: {len(bounding_boxes)} -> {len(augmented_bboxes)} bounding boxes"
        )
        
        return result
    
    def _validate_bounding_boxes(
        self,
        bboxes: List[Tuple[float, float, float, float]],
        class_labels: List[int],
        image_size: Tuple[int, int]
    ) -> Tuple[List[Tuple[float, float, float, float]], List[int]]:
        """
        Validate and clip bounding boxes to ensure they remain within image boundaries.
        
        Args:
            bboxes: List of bounding boxes in YOLO format
            class_labels: Corresponding class labels
            image_size: Image size (height, width)
            
        Returns:
            Validated and clipped bounding boxes and labels
        """
        validated_bboxes = []
        validated_labels = []
        
        for bbox, label in zip(bboxes, class_labels):
            x_center, y_center, width, height = bbox
            
            # Clip coordinates to image boundaries
            x_center = np.clip(x_center, 0.0, 1.0)
            y_center = np.clip(y_center, 0.0, 1.0)
            width = np.clip(width, 0.0, 1.0)
            height = np.clip(height, 0.0, 1.0)
            
            # Ensure bounding box doesn't exceed image boundaries
            half_width = width / 2
            half_height = height / 2
            
            # Adjust center if box would extend beyond boundaries
            if x_center - half_width < 0:
                x_center = half_width
            if x_center + half_width > 1:
                x_center = 1 - half_width
                
            if y_center - half_height < 0:
                y_center = half_height
            if y_center + half_height > 1:
                y_center = 1 - half_height
            
            # Recalculate width and height to ensure they fit
            max_width = min(x_center * 2, (1 - x_center) * 2)
            max_height = min(y_center * 2, (1 - y_center) * 2)
            
            width = min(width, max_width)
            height = min(height, max_height)
            
            # Only include valid bounding boxes
            if width > 0 and height > 0:
                validated_bboxes.append((x_center, y_center, width, height))
                validated_labels.append(label)
        
        return validated_bboxes, validated_labels
    
    def get_augmentation_summary(self) -> Dict[str, Any]:
        """
        Get summary of current augmentation configuration.
        
        Returns:
            Dictionary containing augmentation configuration summary
        """
        summary = {
            'enabled_augmentations': [],
            'disabled_augmentations': [],
            'configuration': self.config.copy(),
            'image_size': self.image_size,
            'normalization': {
                'enabled': self.normalize,
                'mean': self.mean,
                'std': self.std
            },
            'overall_probability': self.p
        }
        
        for aug_name, aug_config in self.config.items():
            if aug_config['enabled']:
                summary['enabled_augmentations'].append(aug_name)
            else:
                summary['disabled_augmentations'].append(aug_name)
        
        return summary
    
    def enable_augmentation(self, augmentation_type: str) -> None:
        """
        Enable a specific augmentation type.
        
        Args:
            augmentation_type: Type of augmentation to enable
        """
        if augmentation_type in self.config:
            self.config[augmentation_type]['enabled'] = True
            self.transform = self._build_pipeline()
            logger.info(f"Enabled augmentation: {augmentation_type}")
        else:
            logger.warning(f"Unknown augmentation type: {augmentation_type}")
    
    def disable_augmentation(self, augmentation_type: str) -> None:
        """
        Disable a specific augmentation type.
        
        Args:
            augmentation_type: Type of augmentation to disable
        """
        if augmentation_type in self.config:
            self.config[augmentation_type]['enabled'] = False
            self.transform = self._build_pipeline()
            logger.info(f"Disabled augmentation: {augmentation_type}")
        else:
            logger.warning(f"Unknown augmentation type: {augmentation_type}")
    
    def set_probability(self, augmentation_type: str, probability: float) -> None:
        """
        Set probability for a specific augmentation.
        
        Args:
            augmentation_type: Type of augmentation
            probability: Probability value (0.0 to 1.0)
        """
        if augmentation_type in self.config and 'probability' in self.config[augmentation_type]:
            if 0.0 <= probability <= 1.0:
                self.config[augmentation_type]['probability'] = probability
                self.transform = self._build_pipeline()
                logger.info(f"Set {augmentation_type} probability to {probability}")
            else:
                logger.warning(f"Invalid probability value: {probability}. Must be between 0.0 and 1.0")
        else:
            logger.warning(f"Cannot set probability for {augmentation_type}")
    
    def visualize_augmentation(self, image: Union[np.ndarray, str, Path]) -> Dict[str, Any]:
        """
        Visualize augmentation effects on an image.
        
        Args:
            image: Input image or path to image file
            
        Returns:
            Dictionary containing original and augmented images
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise ValueError(f"Could not load image from path: {image}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply augmentation
        result = self.augment(image)
        
        return {
            'original_image': image,
            'augmented_image': result['image'],
            'bounding_boxes_before': result['original_bounding_boxes'],
            'bounding_boxes_after': result['bounding_boxes'],
            'class_labels_before': result['original_class_labels'],
            'class_labels_after': result['class_labels']
        }


def create_default_augmentation_pipeline(
    image_size: Tuple[int, int] = (640, 640),
    enable_all: bool = True
) -> ShrimpAugmentationPipeline:
    """
    Create a default augmentation pipeline with recommended settings for shrimp larvae.
    
    Args:
        image_size: Target image size
        enable_all: Whether to enable all augmentations
        
    Returns:
        Configured ShrimpAugmentationPipeline instance
    """
    return ShrimpAugmentationPipeline(
        enable_brightness_contrast=enable_all,
        brightness_limit=0.2,
        contrast_limit=0.2,
        
        enable_gaussian_blur=enable_all,
        blur_limit=(1, 3),
        blur_probability=0.3,
        
        enable_noise=enable_all,
        noise_limit=0.05,
        noise_probability=0.3,
        
        enable_rotation=enable_all,
        rotation_limit=10.0,
        rotation_probability=0.5,
        
        enable_horizontal_flip=enable_all,
        flip_probability=0.5,
        
        enable_perspective=enable_all,
        perspective_scale=0.05,
        perspective_probability=0.3,
        
        image_size=image_size,
        normalize=True,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        p=1.0
    )


def create_minimal_augmentation_pipeline(
    image_size: Tuple[int, int] = (640, 640)
) -> ShrimpAugmentationPipeline:
    """
    Create a minimal augmentation pipeline for testing or conservative augmentation.
    
    Args:
        image_size: Target image size
        
    Returns:
        Configured ShrimpAugmentationPipeline instance
    """
    return ShrimpAugmentationPipeline(
        enable_brightness_contrast=True,
        brightness_limit=0.1,
        contrast_limit=0.1,
        
        enable_gaussian_blur=False,
        enable_noise=False,
        enable_rotation=True,
        rotation_limit=5.0,
        rotation_probability=0.3,
        
        enable_horizontal_flip=True,
        flip_probability=0.5,
        
        enable_perspective=False,
        
        image_size=image_size,
        normalize=True,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        p=0.8
    )


def create_aggressive_augmentation_pipeline(
    image_size: Tuple[int, int] = (640, 640)
) -> ShrimpAugmentationPipeline:
    """
    Create an aggressive augmentation pipeline for maximum robustness.
    
    Args:
        image_size: Target image size
        
    Returns:
        Configured ShrimpAugmentationPipeline instance
    """
    return ShrimpAugmentationPipeline(
        enable_brightness_contrast=True,
        brightness_limit=0.3,
        contrast_limit=0.3,
        
        enable_gaussian_blur=True,
        blur_limit=(1, 5),
        blur_probability=0.5,
        
        enable_noise=True,
        noise_limit=0.1,
        noise_probability=0.5,
        
        enable_rotation=True,
        rotation_limit=15.0,
        rotation_probability=0.7,
        
        enable_horizontal_flip=True,
        flip_probability=0.5,
        
        enable_perspective=True,
        perspective_scale=0.1,
        perspective_probability=0.5,
        
        image_size=image_size,
        normalize=True,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        p=1.0
    )