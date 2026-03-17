"""
Shrimp Dataset Loader Module.

This module provides the ShrimpDatasetLoader class for loading YOLO format datasets
for training shrimp larvae detection models. It handles image loading, label parsing,
data validation, and PyTorch integration.
"""

import os
import logging
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from core.logging import get_logger
from core.config import config
from core.constants import DatasetSplit, DetectionStatus

logger = get_logger(__name__)


@dataclass
class DatasetStats:
    """Statistics for dataset loading."""
    total_images: int = 0
    valid_images: int = 0
    invalid_images: int = 0
    total_labels: int = 0
    valid_labels: int = 0
    invalid_labels: int = 0
    skipped_files: int = 0
    class_distribution: Dict[int, int] = None
    image_sizes: List[Tuple[int, int]] = None
    
    def __post_init__(self):
        if self.class_distribution is None:
            self.class_distribution = defaultdict(int)
        if self.image_sizes is None:
            self.image_sizes = []


class ShrimpDatasetLoader(Dataset):
    """
    PyTorch Dataset loader for shrimp larvae detection in YOLO format.
    
    Supports loading images and corresponding labels for training and validation.
    Handles missing/corrupt labels gracefully and provides comprehensive statistics.
    """
    
    def __init__(
        self,
        dataset_root: Union[str, Path],
        split: Union[str, DatasetSplit] = DatasetSplit.TRAIN,
        image_size: Tuple[int, int] = (640, 640),
        augment: bool = False,
        confidence_threshold: float = 0.0,
        max_objects: int = 1000,
        skip_invalid: bool = True,
        return_original_size: bool = False
    ):
        """
        Initialize the dataset loader.
        
        Args:
            dataset_root: Root directory of the dataset
            split: Dataset split (train/val)
            image_size: Target image size for resizing
            augment: Whether to apply data augmentation
            confidence_threshold: Minimum confidence for label inclusion
            max_objects: Maximum number of objects per image
            skip_invalid: Whether to skip invalid annotations
            return_original_size: Whether to return original image size
        """
        self.dataset_root = Path(dataset_root)
        self.split = DatasetSplit(split) if isinstance(split, str) else split
        self.image_size = image_size
        self.augment = augment
        self.confidence_threshold = confidence_threshold
        self.max_objects = max_objects
        self.skip_invalid = skip_invalid
        self.return_original_size = return_original_size
        
        # Dataset paths
        self.images_dir = self.dataset_root / "images" / self.split.value
        self.labels_dir = self.dataset_root / "labels" / self.split.value
        
        # Statistics
        self.stats = DatasetStats()
        
        # Data storage
        self.image_paths = []
        self.label_paths = []
        self.annotations = []
        
        # Image transformations
        self.transform = self._create_transforms()
        
        # Load dataset
        self._load_dataset()
        
        logger.info(
            f"ShrimpDatasetLoader initialized for {self.split.value} split: "
            f"{self.stats.valid_images} valid images, "
            f"{self.stats.total_labels} total labels, "
            f"{self.stats.invalid_labels} invalid labels"
        )
    
    def _create_transforms(self) -> transforms.Compose:
        """Create image transformation pipeline."""
        transform_list = [
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
        ]
        
        if self.augment:
            # Add augmentation transforms
            augment_transforms = [
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
            ]
            transform_list = augment_transforms + transform_list
        
        # Add normalization
        transform_list.append(
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )
        
        return transforms.Compose(transform_list)
    
    def _load_dataset(self) -> None:
        """Load dataset images and labels."""
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        
        if not self.labels_dir.exists():
            raise FileNotFoundError(f"Labels directory not found: {self.labels_dir}")
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = [
            f for f in self.images_dir.iterdir()
            if f.suffix.lower() in image_extensions
        ]
        
        self.stats.total_images = len(image_files)
        
        logger.info(f"Found {len(image_files)} image files in {self.images_dir}")
        
        for image_path in image_files:
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            
            # Check if label file exists
            if not label_path.exists():
                self.stats.skipped_files += 1
                if self.skip_invalid:
                    continue
                else:
                    # Create empty label file for missing labels
                    label_path.touch()
            
            # Parse label file
            try:
                annotations = self.parse_label_file(label_path)
                
                if annotations is not None:
                    self.image_paths.append(image_path)
                    self.label_paths.append(label_path)
                    self.annotations.append(annotations)
                    self.stats.valid_images += 1
                else:
                    self.stats.invalid_images += 1
                    if not self.skip_invalid:
                        self.image_paths.append(image_path)
                        self.label_paths.append(label_path)
                        self.annotations.append([])
                        self.stats.valid_images += 1
            
            except Exception as e:
                logger.warning(f"Failed to parse label file {label_path}: {e}")
                self.stats.invalid_images += 1
                self.stats.skipped_files += 1
                
                if not self.skip_invalid:
                    self.image_paths.append(image_path)
                    self.label_paths.append(label_path)
                    self.annotations.append([])
                    self.stats.valid_images += 1
    
    def parse_label_file(self, label_path: Union[str, Path]) -> Optional[List[Dict[str, Any]]]:
        """
        Parse YOLO format label file.
        
        Args:
            label_path: Path to label file
            
        Returns:
            List of annotations or None if invalid
        """
        label_path = Path(label_path)
        
        try:
            annotations = []
            
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            self.stats.total_labels += len(lines)
            
            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    # Parse YOLO format: class_id x_center y_center width height
                    parts = line.split()
                    if len(parts) != 5:
                        logger.warning(f"Invalid label format in {label_path}:{line_num}: {line}")
                        self.stats.invalid_labels += 1
                        continue
                    
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Validate values
                    if not (0 <= class_id <= 1000):  # Reasonable class ID range
                        logger.warning(f"Invalid class ID in {label_path}:{line_num}: {class_id}")
                        self.stats.invalid_labels += 1
                        continue
                    
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                        logger.warning(f"Invalid center coordinates in {label_path}:{line_num}: {x_center}, {y_center}")
                        self.stats.invalid_labels += 1
                        continue
                    
                    if not (0 < width <= 1 and 0 < height <= 1):
                        logger.warning(f"Invalid bounding box size in {label_path}:{line_num}: {width}, {height}")
                        self.stats.invalid_labels += 1
                        continue
                    
                    # Convert to absolute coordinates (will be converted back during training)
                    annotation = {
                        'class_id': class_id,
                        'x_center': x_center,
                        'y_center': y_center,
                        'width': width,
                        'height': height,
                        'confidence': 1.0  # Default confidence for ground truth
                    }
                    
                    # Apply confidence threshold (for filtered datasets)
                    if annotation['confidence'] >= self.confidence_threshold:
                        annotations.append(annotation)
                        self.stats.valid_labels += 1
                        self.stats.class_distribution[class_id] += 1
                    
                except ValueError as e:
                    logger.warning(f"Invalid numeric values in {label_path}:{line_num}: {line}")
                    self.stats.invalid_labels += 1
                    continue
            
            return annotations if annotations else []
            
        except Exception as e:
            logger.error(f"Error parsing label file {label_path}: {e}")
            return None
    
    def __len__(self) -> int:
        """Return the number of valid images in the dataset."""
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get item from dataset.
        
        Args:
            idx: Index of the item
            
        Returns:
            Dictionary containing image tensor, bounding boxes, and metadata
        """
        image_path = self.image_paths[idx]
        annotations = self.annotations[idx]
        
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            original_size = image.size  # (width, height)
            
            # Apply transformations
            image_tensor = self.transform(image)
            
            # Convert annotations to tensors
            boxes = []
            labels = []
            confidences = []
            
            for ann in annotations:
                # Convert YOLO format to bounding box format
                # YOLO: (x_center, y_center, width, height) - normalized
                # We'll keep in YOLO format for YOLO training
                
                x_center = ann['x_center']
                y_center = ann['y_center']
                width = ann['width']
                height = ann['height']
                
                # Convert to absolute coordinates for some use cases
                abs_x_center = x_center * original_size[0]
                abs_y_center = y_center * original_size[1]
                abs_width = width * original_size[0]
                abs_height = height * original_size[1]
                
                # Create bounding box tensor
                box = torch.tensor([
                    x_center, y_center, width, height  # YOLO format
                ], dtype=torch.float32)
                
                boxes.append(box)
                labels.append(ann['class_id'])
                confidences.append(ann['confidence'])
            
            # Convert to tensors
            if boxes:
                boxes_tensor = torch.stack(boxes)
                labels_tensor = torch.tensor(labels, dtype=torch.long)
                confidences_tensor = torch.tensor(confidences, dtype=torch.float32)
            else:
                # Empty tensors for images with no annotations
                boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
                labels_tensor = torch.zeros(0, dtype=torch.long)
                confidences_tensor = torch.zeros(0, dtype=torch.float32)
            
            # Limit number of objects if specified
            if len(boxes_tensor) > self.max_objects:
                boxes_tensor = boxes_tensor[:self.max_objects]
                labels_tensor = labels_tensor[:self.max_objects]
                confidences_tensor = confidences_tensor[:self.max_objects]
            
            # Create result dictionary
            result = {
                'image': image_tensor,
                'boxes': boxes_tensor,
                'labels': labels_tensor,
                'confidences': confidences_tensor,
                'image_path': str(image_path),
                'original_size': original_size,
                'split': self.split.value
            }
            
            if self.return_original_size:
                result['original_size'] = original_size
            
            return result
            
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            # Return empty tensors if image loading fails
            return {
                'image': torch.zeros((3,) + self.image_size, dtype=torch.float32),
                'boxes': torch.zeros((0, 4), dtype=torch.float32),
                'labels': torch.zeros(0, dtype=torch.long),
                'confidences': torch.zeros(0, dtype=torch.float32),
                'image_path': str(image_path),
                'original_size': (0, 0),
                'split': self.split.value
            }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        return {
            'total_images': self.stats.total_images,
            'valid_images': self.stats.valid_images,
            'invalid_images': self.stats.invalid_images,
            'total_labels': self.stats.total_labels,
            'valid_labels': self.stats.valid_labels,
            'invalid_labels': self.stats.invalid_labels,
            'skipped_files': self.stats.skipped_files,
            'class_distribution': dict(self.stats.class_distribution),
            'image_sizes': self.stats.image_sizes,
            'split': self.split.value,
            'dataset_root': str(self.dataset_root)
        }
    
    def filter_by_class(self, class_ids: List[int]) -> 'ShrimpDatasetLoader':
        """Create a filtered dataset containing only specified classes."""
        filtered_dataset = ShrimpDatasetLoader(
            dataset_root=self.dataset_root,
            split=self.split,
            image_size=self.image_size,
            augment=self.augment,
            confidence_threshold=self.confidence_threshold,
            max_objects=self.max_objects,
            skip_invalid=self.skip_invalid,
            return_original_size=self.return_original_size
        )
        
        # Filter annotations
        filtered_indices = []
        for i, annotations in enumerate(filtered_dataset.annotations):
            if any(ann['class_id'] in class_ids for ann in annotations):
                filtered_indices.append(i)
        
        # Update dataset
        filtered_dataset.image_paths = [filtered_dataset.image_paths[i] for i in filtered_indices]
        filtered_dataset.label_paths = [filtered_dataset.label_paths[i] for i in filtered_indices]
        filtered_dataset.annotations = [filtered_dataset.annotations[i] for i in filtered_indices]
        
        # Update statistics
        filtered_dataset.stats.valid_images = len(filtered_indices)
        
        logger.info(f"Filtered dataset to {len(filtered_indices)} images containing classes {class_ids}")
        
        return filtered_dataset
    
    def get_class_names(self) -> Dict[int, str]:
        """Get class names mapping."""
        # Default class names for shrimp detection
        class_names = {
            0: 'shrimp_larvae',
            1: 'shrimp_adult',
            2: 'shrimp_egg',
            3: 'debris',
            4: 'bubble'
        }
        
        # Try to load from class names file if it exists
        class_names_file = self.dataset_root / "class_names.txt"
        if class_names_file.exists():
            try:
                with open(class_names_file, 'r') as f:
                    class_names = {}
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if line and not line.startswith('#'):
                            parts = line.split(None, 1)
                            if len(parts) >= 2:
                                class_id = int(parts[0])
                                class_name = parts[1].strip()
                                class_names[class_id] = class_name
            except Exception as e:
                logger.warning(f"Failed to load class names from {class_names_file}: {e}")
        
        return class_names
    
    def save_statistics(self, output_path: Union[str, Path]) -> None:
        """Save dataset statistics to JSON file."""
        stats = self.get_statistics()
        class_names = self.get_class_names()
        
        output_data = {
            'statistics': stats,
            'class_names': class_names,
            'configuration': {
                'image_size': self.image_size,
                'augment': self.augment,
                'confidence_threshold': self.confidence_threshold,
                'max_objects': self.max_objects,
                'skip_invalid': self.skip_invalid
            }
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2, default=str)
        
        logger.info(f"Dataset statistics saved to {output_path}")


def load_training_dataset(
    dataset_root: Union[str, Path],
    image_size: Tuple[int, int] = (640, 640),
    augment: bool = True,
    confidence_threshold: float = 0.0,
    max_objects: int = 1000,
    skip_invalid: bool = True,
    return_original_size: bool = False,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """
    Load training dataset with PyTorch DataLoader.
    
    Args:
        dataset_root: Root directory of the dataset
        image_size: Target image size
        augment: Whether to apply augmentation
        confidence_threshold: Minimum confidence for labels
        max_objects: Maximum objects per image
        skip_invalid: Whether to skip invalid annotations
        return_original_size: Whether to return original image size
        batch_size: Batch size for DataLoader
        shuffle: Whether to shuffle the dataset
        num_workers: Number of workers for DataLoader
        pin_memory: Whether to use pinned memory
        
    Returns:
        PyTorch DataLoader for training
    """
    dataset = ShrimpDatasetLoader(
        dataset_root=dataset_root,
        split=DatasetSplit.TRAIN,
        image_size=image_size,
        augment=augment,
        confidence_threshold=confidence_threshold,
        max_objects=max_objects,
        skip_invalid=skip_invalid,
        return_original_size=return_original_size
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    
    logger.info(f"Training dataset loaded: {len(dataset)} images, batch size: {batch_size}")
    
    return dataloader


def load_validation_dataset(
    dataset_root: Union[str, Path],
    image_size: Tuple[int, int] = (640, 640),
    augment: bool = False,
    confidence_threshold: float = 0.0,
    max_objects: int = 1000,
    skip_invalid: bool = True,
    return_original_size: bool = False,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """
    Load validation dataset with PyTorch DataLoader.
    
    Args:
        dataset_root: Root directory of the dataset
        image_size: Target image size
        augment: Whether to apply augmentation
        confidence_threshold: Minimum confidence for labels
        max_objects: Maximum objects per image
        skip_invalid: Whether to skip invalid annotations
        return_original_size: Whether to return original image size
        batch_size: Batch size for DataLoader
        shuffle: Whether to shuffle the dataset
        num_workers: Number of workers for DataLoader
        pin_memory: Whether to use pinned memory
        
    Returns:
        PyTorch DataLoader for validation
    """
    dataset = ShrimpDatasetLoader(
        dataset_root=dataset_root,
        split=DatasetSplit.VAL,
        image_size=image_size,
        augment=augment,
        confidence_threshold=confidence_threshold,
        max_objects=max_objects,
        skip_invalid=skip_invalid,
        return_original_size=return_original_size
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    
    logger.info(f"Validation dataset loaded: {len(dataset)} images, batch size: {batch_size}")
    
    return dataloader


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for handling variable number of objects per image.
    
    Args:
        batch: List of batch items
        
    Returns:
        Batched tensors with proper padding
    """
    images = torch.stack([item['image'] for item in batch])
    
    # Handle variable number of boxes
    boxes = [item['boxes'] for item in batch]
    labels = [item['labels'] for item in batch]
    confidences = [item['confidences'] for item in batch]
    
    # Create batch info
    batch_info = {
        'image_paths': [item['image_path'] for item in batch],
        'original_sizes': [item['original_size'] for item in batch],
        'splits': [item['split'] for item in batch]
    }
    
    return {
        'images': images,
        'boxes': boxes,
        'labels': labels,
        'confidences': confidences,
        **batch_info
    }


def create_dataset_from_config(config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation datasets from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (train_dataloader, val_dataloader)
    """
    dataset_config = config.get('dataset', {})
    
    # Training dataset
    train_loader = load_training_dataset(
        dataset_root=dataset_config.get('root', 'dataset'),
        image_size=tuple(dataset_config.get('image_size', [640, 640])),
        augment=dataset_config.get('augment', True),
        confidence_threshold=dataset_config.get('confidence_threshold', 0.0),
        max_objects=dataset_config.get('max_objects', 1000),
        skip_invalid=dataset_config.get('skip_invalid', True),
        return_original_size=dataset_config.get('return_original_size', False),
        batch_size=dataset_config.get('batch_size', 16),
        shuffle=dataset_config.get('shuffle', True),
        num_workers=dataset_config.get('num_workers', 4),
        pin_memory=dataset_config.get('pin_memory', True)
    )
    
    # Validation dataset
    val_loader = load_validation_dataset(
        dataset_root=dataset_config.get('root', 'dataset'),
        image_size=tuple(dataset_config.get('image_size', [640, 640])),
        augment=dataset_config.get('augment', False),
        confidence_threshold=dataset_config.get('confidence_threshold', 0.0),
        max_objects=dataset_config.get('max_objects', 1000),
        skip_invalid=dataset_config.get('skip_invalid', True),
        return_original_size=dataset_config.get('return_original_size', False),
        batch_size=dataset_config.get('batch_size', 16),
        shuffle=dataset_config.get('shuffle', False),
        num_workers=dataset_config.get('num_workers', 4),
        pin_memory=dataset_config.get('pin_memory', True)
    )
    
    logger.info("Datasets created from configuration")
    
    return train_loader, val_loader


def validate_dataset_structure(dataset_root: Union[str, Path]) -> Dict[str, Any]:
    """
    Validate dataset directory structure and content.
    
    Args:
        dataset_root: Root directory of the dataset
        
    Returns:
        Validation results
    """
    dataset_root = Path(dataset_root)
    
    validation_results = {
        'structure_valid': False,
        'images_dir_exists': False,
        'labels_dir_exists': False,
        'train_split_valid': False,
        'val_split_valid': False,
        'image_count': 0,
        'label_count': 0,
        'missing_labels': [],
        'corrupt_labels': [],
        'errors': []
    }
    
    try:
        # Check directory structure
        images_dir = dataset_root / "images"
        labels_dir = dataset_root / "labels"
        
        validation_results['images_dir_exists'] = images_dir.exists()
        validation_results['labels_dir_exists'] = labels_dir.exists()
        
        if not images_dir.exists() or not labels_dir.exists():
            validation_results['errors'].append("Missing required directories (images/ or labels/)")
            return validation_results
        
        # Check splits
        for split in ['train', 'val']:
            split_images_dir = images_dir / split
            split_labels_dir = labels_dir / split
            
            split_valid = split_images_dir.exists() and split_labels_dir.exists()
            validation_results[f'{split}_split_valid'] = split_valid
            
            if not split_valid:
                validation_results['errors'].append(f"Missing {split} split directories")
        
        # Count files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        for split in ['train', 'val']:
            split_images_dir = images_dir / split
            split_labels_dir = labels_dir / split
            
            if split_images_dir.exists():
                image_files = [f for f in split_images_dir.iterdir() if f.suffix.lower() in image_extensions]
                validation_results['image_count'] += len(image_files)
                
                for image_file in image_files:
                    label_file = split_labels_dir / f"{image_file.stem}.txt"
                    
                    if not label_file.exists():
                        validation_results['missing_labels'].append(str(image_file))
                    else:
                        # Try to parse label file
                        try:
                            with open(label_file, 'r') as f:
                                lines = f.readlines()
                            validation_results['label_count'] += len(lines)
                        except Exception as e:
                            validation_results['corrupt_labels'].append(str(label_file))
        
        # Overall structure validation
        validation_results['structure_valid'] = all([
            validation_results['images_dir_exists'],
            validation_results['labels_dir_exists'],
            validation_results['train_split_valid'],
            validation_results['val_split_valid']
        ])
        
        logger.info(f"Dataset validation completed: {validation_results}")
        
    except Exception as e:
        validation_results['errors'].append(f"Validation error: {str(e)}")
        logger.error(f"Dataset validation failed: {e}")
    
    return validation_results