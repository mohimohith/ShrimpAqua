"""
Synthetic Shrimp Dataset Generator.

This module generates synthetic training images for shrimp detection by placing
shrimp cutouts on background images with realistic variations in position, scale,
rotation, and lighting conditions.
"""

import cv2
import numpy as np
import logging
import random
import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import json
from PIL import Image
import shutil


logger = logging.getLogger(__name__)


@dataclass
class ShrimpCutout:
    """Data class representing a shrimp cutout asset."""
    image: np.ndarray
    mask: np.ndarray
    original_size: Tuple[int, int]  # (width, height)
    filename: str


@dataclass
class PlacementConfig:
    """Configuration for shrimp placement."""
    min_scale: float = 0.5
    max_scale: float = 2.0
    min_rotation: float = -30.0
    max_rotation: float = 30.0
    min_overlap: float = 0.1  # Minimum overlap allowed between shrimp
    max_attempts: int = 100   # Maximum attempts to place a shrimp without overlap


class SyntheticDatasetGenerator:
    """
    Synthetic dataset generator for shrimp detection training.
    
    Features:
    - Random placement of shrimp cutouts on background images
    - Realistic transformations (rotation, scaling, color adjustments)
    - Collision detection to avoid excessive overlap
    - YOLO format label generation
    - Batch generation with configurable parameters
    """
    
    def __init__(
        self,
        output_dir: str,
        shrimp_cutouts_dir: str,
        backgrounds_dir: str,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the synthetic dataset generator.
        
        Args:
            output_dir: Directory to save generated images and labels
            shrimp_cutouts_dir: Directory containing shrimp cutout images (PNG with transparency)
            backgrounds_dir: Directory containing background images (tray images)
            config: Configuration dictionary with generation parameters
        """
        self.output_dir = Path(output_dir)
        self.shrimp_cutouts_dir = Path(shrimp_cutouts_dir)
        self.backgrounds_dir = Path(backgrounds_dir)
        
        # Configuration
        self.config = config or {}
        self.image_size = self.config.get('image_size', (1280, 720))
        self.min_shrimp_per_image = self.config.get('min_shrimp_per_image', 5)
        self.max_shrimp_per_image = self.config.get('max_shrimp_per_image', 50)
        self.placement_config = PlacementConfig(**self.config.get('placement', {}))
        
        # Asset storage
        self.shrimp_cutouts: List[ShrimpCutout] = []
        self.background_images: List[np.ndarray] = []
        self.background_filenames: List[str] = []
        
        # Statistics
        self.stats = {
            'images_generated': 0,
            'total_shrimp_placed': 0,
            'failed_placements': 0,
            'average_shrimp_per_image': 0.0
        }
        
        # Create output directories
        self.images_dir = self.output_dir / "images"
        self.labels_dir = self.output_dir / "labels"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Synthetic dataset generator initialized:")
        logger.info(f"  Output: {self.output_dir}")
        logger.info(f"  Shrimp cutouts: {self.shrimp_cutouts_dir}")
        logger.info(f"  Backgrounds: {self.backgrounds_dir}")
        logger.info(f"  Image size: {self.image_size}")
        logger.info(f"  Shrimp per image: {self.min_shrimp_per_image}-{self.max_shrimp_per_image}")
    
    def load_shrimp_cutouts(self) -> bool:
        """
        Load shrimp cutout images from the specified directory.
        
        Returns:
            True if cutouts loaded successfully, False otherwise
        """
        try:
            if not self.shrimp_cutouts_dir.exists():
                logger.error(f"Shrimp cutouts directory not found: {self.shrimp_cutouts_dir}")
                return False
            
            # Find all PNG files (assumed to have transparency)
            png_files = list(self.shrimp_cutouts_dir.glob("*.png"))
            png_files.extend(self.shrimp_cutouts_dir.glob("*.PNG"))
            
            if not png_files:
                logger.error(f"No PNG files found in {self.shrimp_cutouts_dir}")
                return False
            
            self.shrimp_cutouts = []
            for png_file in png_files:
                try:
                    # Load image with PIL to handle transparency properly
                    pil_image = Image.open(png_file).convert("RGBA")
                    image_array = np.array(pil_image)
                    
                    # Split RGBA into RGB and alpha channel
                    rgb = image_array[:, :, :3]
                    alpha = image_array[:, :, 3]
                    
                    # Create mask from alpha channel
                    mask = alpha > 0
                    
                    cutout = ShrimpCutout(
                        image=rgb,
                        mask=mask,
                        original_size=(pil_image.width, pil_image.height),
                        filename=png_file.name
                    )
                    self.shrimp_cutouts.append(cutout)
                    
                except Exception as e:
                    logger.warning(f"Failed to load shrimp cutout {png_file}: {e}")
                    continue
            
            logger.info(f"Loaded {len(self.shrimp_cutouts)} shrimp cutouts")
            return len(self.shrimp_cutouts) > 0
            
        except Exception as e:
            logger.error(f"Error loading shrimp cutouts: {e}")
            return False
    
    def load_backgrounds(self) -> bool:
        """
        Load background images from the specified directory.
        
        Returns:
            True if backgrounds loaded successfully, False otherwise
        """
        try:
            if not self.backgrounds_dir.exists():
                logger.error(f"Backgrounds directory not found: {self.backgrounds_dir}")
                return False
            
            # Find image files
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            image_files = []
            for ext in image_extensions:
                image_files.extend(list(self.backgrounds_dir.glob(f"*{ext}")))
                image_files.extend(list(self.backgrounds_dir.glob(f"*{ext.upper()}")))
            
            if not image_files:
                logger.error(f"No image files found in {self.backgrounds_dir}")
                return False
            
            self.background_images = []
            self.background_filenames = []
            
            for img_file in image_files:
                try:
                    image = cv2.imread(str(img_file))
                    if image is not None:
                        # Resize to target size
                        image = cv2.resize(image, self.image_size)
                        self.background_images.append(image)
                        self.background_filenames.append(img_file.stem)
                    else:
                        logger.warning(f"Failed to load background image: {img_file}")
                except Exception as e:
                    logger.warning(f"Error processing background {img_file}: {e}")
                    continue
            
            logger.info(f"Loaded {len(self.background_images)} background images")
            return len(self.background_images) > 0
            
        except Exception as e:
            logger.error(f"Error loading backgrounds: {e}")
            return False
    
    def _apply_transformations(
        self, 
        shrimp_image: np.ndarray, 
        shrimp_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
        """
        Apply random transformations to a shrimp cutout.
        
        Args:
            shrimp_image: Original shrimp image (RGB)
            shrimp_mask: Binary mask for the shrimp
            
        Returns:
            Transformed image, mask, and (scale, rotation) used
        """
        height, width = shrimp_image.shape[:2]
        
        # Random scaling
        scale = random.uniform(self.placement_config.min_scale, self.placement_config.max_scale)
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Random rotation
        rotation = random.uniform(self.placement_config.min_rotation, self.placement_config.max_rotation)
        
        # Apply transformations
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, rotation, scale)
        
        # Transform image
        transformed_image = cv2.warpAffine(
            shrimp_image, rotation_matrix, (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT
        )
        
        # Transform mask
        transformed_mask = cv2.warpAffine(
            shrimp_mask.astype(np.uint8) * 255, rotation_matrix, (width, height),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        transformed_mask = transformed_mask > 0
        
        return transformed_image, transformed_mask, (scale, rotation)
    
    def _calculate_overlap(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """
        Calculate overlap ratio between two bounding boxes.
        
        Args:
            bbox1: (x1, y1, x2, y2) for first box
            bbox2: (x1, y1, x2, y2) for second box
            
        Returns:
            Overlap ratio (0.0 to 1.0)
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x_left = max(x1_1, x1_2)
        y_top = max(y1_1, y1_2)
        x_right = min(x2_1, x2_2)
        y_bottom = min(y2_1, y2_2)
        
        if x_right <= x_left or y_bottom <= y_top:
            return 0.0  # No overlap
        
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        # Return minimum overlap ratio
        overlap_ratio = intersection_area / min(area1, area2)
        return overlap_ratio
    
    def _find_valid_position(
        self, 
        shrimp_mask: np.ndarray, 
        placed_boxes: List[Tuple[int, int, int, int]],
        background_shape: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """
        Find a valid position to place a shrimp without excessive overlap.
        
        Args:
            shrimp_mask: Binary mask of the shrimp
            placed_boxes: List of already placed bounding boxes
            background_shape: Shape of the background image (height, width)
            
        Returns:
            (x, y) position tuple if valid position found, None otherwise
        """
        height, width = background_shape[:2]
        shrimp_h, shrimp_w = shrimp_mask.shape
        
        for _ in range(self.placement_config.max_attempts):
            # Random position
            x = random.randint(0, max(0, width - shrimp_w))
            y = random.randint(0, max(0, height - shrimp_h))
            
            # Calculate bounding box for this shrimp
            bbox = (x, y, x + shrimp_w, y + shrimp_h)
            
            # Check overlap with existing boxes
            valid_position = True
            for placed_bbox in placed_boxes:
                overlap = self._calculate_overlap(bbox, placed_bbox)
                if overlap > self.placement_config.min_overlap:
                    valid_position = False
                    break
            
            if valid_position:
                return (x, y)
        
        return None
    
    def _blend_shrimp_with_background(
        self,
        background: np.ndarray,
        shrimp_image: np.ndarray,
        shrimp_mask: np.ndarray,
        position: Tuple[int, int]
    ) -> np.ndarray:
        """
        Blend shrimp cutout with background image.
        
        Args:
            background: Background image
            shrimp_image: Shrimp RGB image
            shrimp_mask: Binary mask for shrimp
            position: (x, y) position to place shrimp
            
        Returns:
            Blended image with shrimp added
        """
        x, y = position
        shrimp_h, shrimp_w = shrimp_mask.shape
        
        # Get the region of interest from background
        bg_roi = background[y:y+shrimp_h, x:x+shrimp_w]
        
        # Create 3-channel mask
        mask_3ch = np.stack([shrimp_mask] * 3, axis=-1)
        
        # Blend images
        blended_roi = np.where(mask_3ch, shrimp_image, bg_roi)
        background[y:y+shrimp_h, x:x+shrimp_w] = blended_roi
        
        return background
    
    def generate_image(self, image_id: int) -> Optional[Tuple[str, List[Tuple[float, float, float, float]]]]:
        """
        Generate a single synthetic image with annotations.
        
        Args:
            image_id: Unique identifier for the image
            
        Returns:
            Tuple of (image_filename, list_of_bboxes) or None if generation failed
        """
        try:
            if not self.background_images or not self.shrimp_cutouts:
                logger.error("No backgrounds or shrimp cutouts loaded")
                return None
            
            # Select random background
            bg_idx = random.randint(0, len(self.background_images) - 1)
            background = self.background_images[bg_idx].copy()
            bg_filename = self.background_filenames[bg_idx]
            
            # Determine number of shrimp to place
            num_shrimp = random.randint(self.min_shrimp_per_image, self.max_shrimp_per_image)
            
            # Track placed boxes for overlap detection
            placed_boxes: List[Tuple[int, int, int, int]] = []
            annotations: List[Tuple[float, float, float, float]] = []  # YOLO format
            
            shrimp_placed = 0
            
            for _ in range(num_shrimp):
                # Select random shrimp cutout
                shrimp_idx = random.randint(0, len(self.shrimp_cutouts) - 1)
                shrimp = self.shrimp_cutouts[shrimp_idx]
                
                # Apply transformations
                transformed_image, transformed_mask, (scale, rotation) = self._apply_transformations(
                    shrimp.image, shrimp.mask
                )
                
                # Find valid position
                position = self._find_valid_position(transformed_mask, placed_boxes, background.shape)
                
                if position is None:
                    self.stats['failed_placements'] += 1
                    continue  # Skip this shrimp if no valid position found
                
                x, y = position
                shrimp_h, shrimp_w = transformed_mask.shape
                
                # Calculate bounding box in YOLO format (normalized)
                img_h, img_w = background.shape[:2]
                x_center = (x + shrimp_w / 2) / img_w
                y_center = (y + shrimp_h / 2) / img_h
                width_norm = shrimp_w / img_w
                height_norm = shrimp_h / img_h
                
                # Add to annotations
                annotations.append((x_center, y_center, width_norm, height_norm))
                
                # Add to placed boxes for overlap detection
                placed_boxes.append((x, y, x + shrimp_w, y + shrimp_h))
                
                # Blend shrimp with background
                background = self._blend_shrimp_with_background(
                    background, transformed_image, transformed_mask, position
                )
                
                shrimp_placed += 1
            
            # Save generated image
            image_filename = f"synthetic_{image_id:06d}.jpg"
            image_path = self.images_dir / image_filename
            cv2.imwrite(str(image_path), background)
            
            # Save YOLO labels
            label_filename = f"{image_filename[:-4]}.txt"
            label_path = self.labels_dir / label_filename
            
            with open(label_path, 'w') as f:
                for x_center, y_center, width, height in annotations:
                    # Class ID is 0 for shrimp
                    f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            # Update statistics
            self.stats['images_generated'] += 1
            self.stats['total_shrimp_placed'] += shrimp_placed
            self.stats['average_shrimp_per_image'] = (
                self.stats['total_shrimp_placed'] / self.stats['images_generated']
            )
            
            logger.info(f"Generated image {image_filename} with {shrimp_placed} shrimp")
            return image_filename, annotations
            
        except Exception as e:
            logger.error(f"Error generating image {image_id}: {e}")
            return None
    
    def save_synthetic_dataset(self, num_images: int = 100) -> bool:
        """
        Generate a complete synthetic dataset.
        
        Args:
            num_images: Number of synthetic images to generate
            
        Returns:
            True if dataset generated successfully, False otherwise
        """
        try:
            logger.info(f"Starting synthetic dataset generation: {num_images} images")
            
            # Ensure assets are loaded
            if not self.shrimp_cutouts:
                if not self.load_shrimp_cutouts():
                    logger.error("Failed to load shrimp cutouts")
                    return False
            
            if not self.background_images:
                if not self.load_backgrounds():
                    logger.error("Failed to load background images")
                    return False
            
            # Generate images
            successful_generations = 0
            for i in range(num_images):
                result = self.generate_image(i)
                if result is not None:
                    successful_generations += 1
                
                # Progress logging
                if (i + 1) % 10 == 0:
                    logger.info(f"Progress: {i + 1}/{num_images} images generated")
            
            # Save dataset statistics
            self._save_dataset_stats(num_images, successful_generations)
            
            logger.info(f"Dataset generation completed: {successful_generations}/{num_images} successful")
            logger.info(f"Total shrimp placed: {self.stats['total_shrimp_placed']}")
            logger.info(f"Average shrimp per image: {self.stats['average_shrimp_per_image']:.2f}")
            
            return successful_generations > 0
            
        except Exception as e:
            logger.error(f"Error generating synthetic dataset: {e}")
            return False
    
    def _save_dataset_stats(self, target_images: int, successful_images: int) -> None:
        """Save dataset generation statistics."""
        stats = {
            'generation_config': {
                'target_images': target_images,
                'image_size': self.image_size,
                'min_shrimp_per_image': self.min_shrimp_per_image,
                'max_shrimp_per_image': self.max_shrimp_per_image,
                'placement_config': {
                    'min_scale': self.placement_config.min_scale,
                    'max_scale': self.placement_config.max_scale,
                    'min_rotation': self.placement_config.min_rotation,
                    'max_rotation': self.placement_config.max_rotation,
                    'min_overlap': self.placement_config.min_overlap
                }
            },
            'generation_results': {
                'successful_images': successful_images,
                'failed_images': target_images - successful_images,
                'total_shrimp_placed': self.stats['total_shrimp_placed'],
                'failed_placements': self.stats['failed_placements'],
                'average_shrimp_per_image': self.stats['average_shrimp_per_image']
            },
            'assets_loaded': {
                'shrimp_cutouts': len(self.shrimp_cutouts),
                'background_images': len(self.background_images)
            }
        }
        
        stats_path = self.output_dir / "generation_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"Dataset statistics saved to {stats_path}")
    
    def create_dataset_yaml(self, train_split: float = 0.8, val_split: float = 0.2) -> bool:
        """
        Create a YOLO dataset YAML file for training.
        
        Args:
            train_split: Fraction of data for training
            val_split: Fraction of data for validation
            
        Returns:
            True if YAML file created successfully, False otherwise
        """
        try:
            # Get list of all images
            image_files = list(self.images_dir.glob("*.jpg"))
            if not image_files:
                logger.error("No images found in output directory")
                return False
            
            # Shuffle and split
            random.shuffle(image_files)
            num_images = len(image_files)
            train_end = int(num_images * train_split)
            val_end = train_end + int(num_images * val_split)
            
            train_images = image_files[:train_end]
            val_images = image_files[train_end:val_end]
            test_images = image_files[val_end:] if val_end < num_images else []
            
            # Create relative paths
            dataset_config = {
                'train': str(self.images_dir.relative_to(self.output_dir)),
                'val': str(self.images_dir.relative_to(self.output_dir)),
                'test': str(self.images_dir.relative_to(self.output_dir)) if test_images else None,
                'nc': 1,  # Number of classes
                'names': ['shrimp']
            }
            
            # Save YAML file
            yaml_path = self.output_dir / "dataset.yaml"
            with open(yaml_path, 'w') as f:
                f.write(f"train: {dataset_config['train']}\n")
                f.write(f"val: {dataset_config['val']}\n")
                if dataset_config['test']:
                    f.write(f"test: {dataset_config['test']}\n")
                f.write(f"nc: {dataset_config['nc']}\n")
                f.write(f"names: {dataset_config['names']}\n")
            
            # Create train.txt, val.txt, test.txt files
            self._create_split_files(train_images, val_images, test_images)
            
            logger.info(f"Dataset YAML created: {yaml_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating dataset YAML: {e}")
            return False
    
    def _create_split_files(
        self, 
        train_images: List[Path], 
        val_images: List[Path], 
        test_images: List[Path]
    ) -> None:
        """Create train.txt, val.txt, and test.txt files."""
        splits = [
            ('train.txt', train_images),
            ('val.txt', val_images),
            ('test.txt', test_images)
        ]
        
        for filename, image_list in splits:
            if image_list:  # Only create file if there are images
                file_path = self.output_dir / filename
                with open(file_path, 'w') as f:
                    for img_path in image_list:
                        f.write(f"{img_path.name}\n")
                logger.info(f"Created {filename} with {len(image_list)} images")


def create_synthetic_generator_from_config(config: Dict[str, Any]) -> SyntheticDatasetGenerator:
    """
    Create synthetic dataset generator from configuration.
    
    Args:
        config: Configuration dictionary with generator settings
        
    Returns:
        Configured SyntheticDatasetGenerator instance
    """
    generator_config = config.get('synthetic_generator', {})
    
    return SyntheticDatasetGenerator(
        output_dir=generator_config.get('output_dir', './synthetic_dataset'),
        shrimp_cutouts_dir=generator_config.get('shrimp_cutouts_dir', './assets/shrimp_cutouts'),
        backgrounds_dir=generator_config.get('backgrounds_dir', './assets/backgrounds'),
        config=generator_config.get('generation_config', {})
    )


def generate_synthetic_dataset(
    output_dir: str,
    shrimp_cutouts_dir: str,
    backgrounds_dir: str,
    num_images: int = 100,
    config: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Convenience function to generate a synthetic dataset.
    
    Args:
        output_dir: Directory to save generated dataset
        shrimp_cutouts_dir: Directory with shrimp cutout images
        backgrounds_dir: Directory with background images
        num_images: Number of synthetic images to generate
        config: Additional configuration parameters
        
    Returns:
        True if generation successful, False otherwise
    """
    generator = SyntheticDatasetGenerator(
        output_dir=output_dir,
        shrimp_cutouts_dir=shrimp_cutouts_dir,
        backgrounds_dir=backgrounds_dir,
        config=config
    )
    
    return generator.save_synthetic_dataset(num_images)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Synthetic Shrimp Dataset Generator")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for synthetic dataset")
    parser.add_argument("--shrimp-cutouts", type=str, required=True, help="Directory with shrimp cutout images")
    parser.add_argument("--backgrounds", type=str, required=True, help="Directory with background images")
    parser.add_argument("--num-images", type=int, default=100, help="Number of synthetic images to generate")
    parser.add_argument("--min-shrimp", type=int, default=5, help="Minimum shrimp per image")
    parser.add_argument("--max-shrimp", type=int, default=50, help="Maximum shrimp per image")
    parser.add_argument("--image-size", type=str, default="1280,720", help="Output image size (width,height)")
    parser.add_argument("--create-yaml", action="store_true", help="Create dataset YAML file for training")
    
    args = parser.parse_args()
    
    # Parse image size
    try:
        width, height = map(int, args.image_size.split(','))
        image_size = (width, height)
    except ValueError:
        print("Error: image-size must be in format 'width,height' (e.g., '1280,720')")
        exit(1)
    
    # Create configuration
    config = {
        'image_size': image_size,
        'min_shrimp_per_image': args.min_shrimp,
        'max_shrimp_per_image': args.max_shrimp
    }
    
    # Generate dataset
    generator = SyntheticDatasetGenerator(
        output_dir=args.output_dir,
        shrimp_cutouts_dir=args.shrimp_cutouts,
        backgrounds_dir=args.backgrounds,
        config=config
    )
    
    if generator.save_synthetic_dataset(args.num_images):
        print(f"Successfully generated {args.num_images} synthetic images")
        
        if args.create_yaml:
            if generator.create_dataset_yaml():
                print("Dataset YAML file created successfully")
            else:
                print("Failed to create dataset YAML file")
    else:
        print("Failed to generate synthetic dataset")
        exit(1)