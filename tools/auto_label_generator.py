#!/usr/bin/env python3
"""
Automatic Label Generator for Shrimp Larvae Datasets.

This tool uses a trained shrimp detection model to automatically generate bounding box labels
for unlabeled images in YOLO format. It provides efficient processing with progress tracking
and comprehensive logging.
"""

import os
import sys
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime

try:
    import cv2
    import numpy as np
    from ultralytics import YOLO
    from tqdm import tqdm
except ImportError as e:
    raise ImportError(
        "Required dependencies not found. Install them with: "
        "pip install opencv-python numpy ultralytics tqdm"
    )

from core.logging import get_logger
from core.config import config
from core.constants import DetectionStatus, JobStatus

logger = get_logger(__name__)


@dataclass
class LabelingConfig:
    """Configuration for automatic labeling."""
    # Model configuration
    model_path: str = "best.pt"
    confidence_threshold: float = 0.5
    image_size: int = 1280
    device: str = "auto"
    half_precision: bool = True
    
    # Processing configuration
    image_extensions: List[str] = None  # ['.jpg', '.jpeg', '.png']
    skip_existing_labels: bool = True
    label_class_id: int = 0  # Default shrimp class
    
    # Output configuration
    output_dir: str = "auto_labels"
    create_subdirs: bool = False  # Create subdirectories matching input structure
    
    # Performance configuration
    batch_size: int = 1
    num_workers: int = 1
    progress_bar: bool = True
    
    # Logging configuration
    log_statistics: bool = True
    save_detection_visualizations: bool = False
    visualization_dir: str = "label_visualizations"
    
    def __post_init__(self):
        if self.image_extensions is None:
            self.image_extensions = ['.jpg', '.jpeg', '.png']


@dataclass
class LabelingStats:
    """Statistics for labeling process."""
    total_images: int = 0
    processed_images: int = 0
    skipped_images: int = 0
    total_detections: int = 0
    total_shrimp_detected: int = 0
    processing_time: float = 0.0
    average_detections_per_image: float = 0.0
    images_with_detections: int = 0
    images_without_detections: int = 0
    
    # Per-image statistics
    image_stats: Dict[str, Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.image_stats is None:
            self.image_stats = {}


class AutoLabelGenerator:
    """
    Automatic label generator for shrimp larvae datasets.
    
    Features:
    - Load trained YOLO model for inference
    - Process images in batch or single mode
    - Generate YOLO format label files
    - Skip already labeled images
    - Comprehensive progress tracking and logging
    - Generate detection visualizations
    """
    
    def __init__(self, config: Optional[LabelingConfig] = None):
        """
        Initialize the auto label generator.
        
        Args:
            config: Labeling configuration
        """
        self.config = config or LabelingConfig()
        self.model = None
        self.device = self._detect_device()
        self.stats = LabelingStats()
        
        # Setup directories
        self.setup_directories()
        
        # Statistics tracking
        self.start_time = None
        self.image_count = 0
        self.detection_count = 0
        
        logger.info(
            f"AutoLabelGenerator initialized with configuration: "
            f"model_path={self.config.model_path}, "
            f"confidence_threshold={self.config.confidence_threshold}, "
            f"image_size={self.config.image_size}, "
            f"device={self.device}"
        )
    
    def _detect_device(self) -> str:
        """Detect and configure the best available device for inference."""
        if self.config.device == "auto":
            if hasattr(torch, 'cuda') and torch.cuda.is_available():
                device = "cuda"
                logger.info("CUDA GPU detected, using GPU for inference")
            else:
                device = "cpu"
                logger.warning("CUDA not available, using CPU for inference (slower)")
        else:
            device = self.config.device
        
        return device
    
    def setup_directories(self) -> None:
        """Setup required directories for output."""
        # Create output directory
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create visualization directory if needed
        if self.config.save_detection_visualizations:
            self.visualization_dir = Path(self.config.visualization_dir)
            self.visualization_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Output directory: {self.output_dir}")
        if self.config.save_detection_visualizations:
            logger.info(f"Visualization directory: {self.visualization_dir}")
    
    def load_model(self) -> bool:
        """
        Load the trained model for inference.
        
        Returns:
            True if model loaded successfully, False otherwise.
        """
        try:
            logger.info(f"Loading model from {self.config.model_path}")
            self.model = YOLO(self.config.model_path)
            
            # Configure model for inference
            self.model.conf = self.config.confidence_threshold
            self.model.iou = 0.5  # Default IoU for NMS
            
            # Set device
            if self.device == 'cuda' and hasattr(torch, 'cuda') and torch.cuda.is_available():
                self.model.to('cuda')
                logger.info("Model moved to CUDA device")
                
                # Enable half precision if requested and supported
                if self.config.half_precision and torch.cuda.is_available():
                    self.model.half()
                    logger.info("Enabled half-precision (FP16) inference")
            else:
                self.model.to('cpu')
                logger.info("Model using CPU device")
            
            # Warm up model
            self._warmup_model()
            
            logger.info("Model loaded successfully for inference")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def _warmup_model(self, warmup_images: int = 2) -> None:
        """Warm up the model with dummy inference to optimize performance."""
        try:
            # Create dummy images for warmup
            dummy_images = [np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8) 
                          for _ in range(warmup_images)]
            
            logger.info(f"Warming up model with {warmup_images} dummy images")
            _ = self.model.predict(
                dummy_images,
                verbose=False,
                device=self.device,
                imgsz=self.config.image_size,
                conf=self.config.confidence_threshold
            )
            logger.info("Model warmup completed")
            
        except Exception as e:
            logger.warning(f"Model warmup failed: {e}")
    
    def generate_labels(self, image_directory: Union[str, Path]) -> Dict[str, Any]:
        """
        Generate labels for all images in the specified directory.
        
        Args:
            image_directory: Path to directory containing images
            
        Returns:
            Dictionary containing labeling statistics and results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        image_dir = Path(image_directory)
        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        
        # Find all image files
        image_files = self._find_image_files(image_dir)
        if not image_files:
            logger.warning(f"No image files found in {image_dir}")
            return self._get_final_stats()
        
        logger.info(f"Found {len(image_files)} images to process")
        logger.info(f"Starting labeling process...")
        
        self.start_time = time.time()
        self.stats.total_images = len(image_files)
        
        # Process images with progress bar
        if self.config.progress_bar:
            pbar = tqdm(image_files, desc="Processing images", unit="image")
        else:
            pbar = image_files
        
        for image_path in pbar:
            try:
                # Check if label already exists
                if self.config.skip_existing_labels and self._label_exists(image_path):
                    self.stats.skipped_images += 1
                    if self.config.progress_bar:
                        pbar.set_postfix({"Skipped": self.stats.skipped_images})
                    continue
                
                # Process image
                detections = self._process_image(image_path)
                self._save_label_file(image_path, detections)
                
                # Save visualization if enabled
                if self.config.save_detection_visualizations:
                    self._save_detection_visualization(image_path, detections)
                
                # Update statistics
                self._update_statistics(image_path, detections)
                
                self.stats.processed_images += 1
                self.stats.total_detections += len(detections)
                self.stats.total_shrimp_detected += len(detections)
                
                if self.config.progress_bar:
                    pbar.set_postfix({
                        "Processed": self.stats.processed_images,
                        "Detections": self.stats.total_detections,
                        "Avg": f"{self.stats.total_detections / max(self.stats.processed_images, 1):.1f}"
                    })
                
            except Exception as e:
                logger.error(f"Error processing image {image_path}: {e}")
                continue
        
        # Calculate final statistics
        self._calculate_final_statistics()
        
        # Log final results
        self._log_final_results()
        
        return self._get_final_stats()
    
    def _find_image_files(self, image_dir: Path) -> List[Path]:
        """Find all image files in the directory."""
        image_files = []
        for ext in self.config.image_extensions:
            image_files.extend(image_dir.glob(f"*{ext}"))
            image_files.extend(image_dir.glob(f"*{ext.upper()}"))
        
        # Sort for consistent processing order
        image_files = sorted(list(set(image_files)))
        return image_files
    
    def _label_exists(self, image_path: Path) -> bool:
        """Check if label file already exists for the image."""
        label_path = self._get_label_path(image_path)
        return label_path.exists()
    
    def _get_label_path(self, image_path: Path) -> Path:
        """Get the path for the label file corresponding to an image."""
        if self.config.create_subdirs:
            # Create subdirectory structure matching input
            relative_path = image_path.relative_to(image_path.parent.parent)
            label_path = self.output_dir / relative_path.with_suffix('.txt')
            label_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            # Flat structure in output directory
            label_path = self.output_dir / f"{image_path.stem}.txt"
        
        return label_path
    
    def _process_image(self, image_path: Path) -> List[Tuple[float, float, float, float]]:
        """Process a single image and return detections."""
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                logger.warning(f"Could not load image: {image_path}")
                return []
            
            # Convert BGR to RGB for YOLO
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Run inference
            results = self.model.predict(
                image_rgb,
                imgsz=self.config.image_size,
                conf=self.config.confidence_threshold,
                iou=0.5,
                verbose=False,
                device=self.device
            )
            
            # Extract detections
            detections = []
            if results and results[0].boxes:
                image_height, image_width = image.shape[:2]
                
                for box in results[0].boxes:
                    # Get bounding box coordinates (x1, y1, x2, y2)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Convert to YOLO format (x_center, y_center, width, height) - normalized
                    x_center = ((x1 + x2) / 2) / image_width
                    y_center = ((y1 + y2) / 2) / image_height
                    width = (x2 - x1) / image_width
                    height = (y2 - y1) / image_height
                    
                    # Validate bounding box
                    if self._is_valid_bbox(x_center, y_center, width, height):
                        detections.append((x_center, y_center, width, height))
            
            return detections
            
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return []
    
    def _is_valid_bbox(self, x_center: float, y_center: float, width: float, height: float) -> bool:
        """Validate bounding box coordinates."""
        # Check if coordinates are within valid range [0, 1]
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1):
            return False
        
        # Check if bounding box has positive area
        if width <= 0 or height <= 0:
            return False
        
        # Check if bounding box is too small (optional filter)
        min_size = 0.001  # Minimum size threshold
        if width < min_size or height < min_size:
            return False
        
        return True
    
    def save_label_file(self, image_name: Union[str, Path], detections: List[Tuple[float, float, float, float]]) -> None:
        """
        Save detections to a YOLO format label file.
        
        Args:
            image_name: Name or path of the image
            detections: List of (x_center, y_center, width, height) tuples
        """
        image_path = Path(image_name)
        label_path = self._get_label_path(image_path)
        
        try:
            with open(label_path, 'w') as f:
                for detection in detections:
                    x_center, y_center, width, height = detection
                    # Format: class_id x_center y_center width height
                    f.write(f"{self.config.label_class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            logger.debug(f"Saved label file: {label_path} with {len(detections)} detections")
            
        except Exception as e:
            logger.error(f"Failed to save label file {label_path}: {e}")
    
    def _save_detection_visualization(self, image_path: Path, detections: List[Tuple[float, float, float, float]]) -> None:
        """Save visualization of detections for the image."""
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                return
            
            image_height, image_width = image.shape[:2]
            
            # Draw bounding boxes
            for detection in detections:
                x_center, y_center, width, height = detection
                
                # Convert normalized coordinates to pixel coordinates
                x1 = int((x_center - width/2) * image_width)
                y1 = int((y_center - height/2) * image_height)
                x2 = int((x_center + width/2) * image_width)
                y2 = int((y_center + height/2) * image_height)
                
                # Draw rectangle
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Add label text
                label = f"Shrimp"
                cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Save visualization
            viz_filename = f"{image_path.stem}_detections.jpg"
            viz_path = self.visualization_dir / viz_filename
            cv2.imwrite(str(viz_path), image)
            
            logger.debug(f"Saved detection visualization: {viz_path}")
            
        except Exception as e:
            logger.error(f"Failed to save detection visualization for {image_path}: {e}")
    
    def _update_statistics(self, image_path: Path, detections: List[Tuple[float, float, float, float]]) -> None:
        """Update per-image and overall statistics."""
        num_detections = len(detections)
        
        # Update per-image statistics
        self.stats.image_stats[image_path.name] = {
            'detections': num_detections,
            'processed': True,
            'has_detections': num_detections > 0
        }
        
        # Update overall statistics
        if num_detections > 0:
            self.stats.images_with_detections += 1
        else:
            self.stats.images_without_detections += 1
    
    def _calculate_final_statistics(self) -> None:
        """Calculate final statistics after processing all images."""
        self.stats.processing_time = time.time() - self.start_time
        
        if self.stats.processed_images > 0:
            self.stats.average_detections_per_image = self.stats.total_detections / self.stats.processed_images
        else:
            self.stats.average_detections_per_image = 0.0
    
    def _log_final_results(self) -> None:
        """Log final labeling results."""
        logger.info("=" * 60)
        logger.info("LABELING COMPLETED")
        logger.info("=" * 60)
        logger.info(f"Total images found: {self.stats.total_images}")
        logger.info(f"Images processed: {self.stats.processed_images}")
        logger.info(f"Images skipped: {self.stats.skipped_images}")
        logger.info(f"Total detections: {self.stats.total_detections}")
        logger.info(f"Total shrimp detected: {self.stats.total_shrimp_detected}")
        logger.info(f"Processing time: {self.stats.processing_time:.2f} seconds")
        logger.info(f"Average detections per image: {self.stats.average_detections_per_image:.2f}")
        logger.info(f"Images with detections: {self.stats.images_with_detections}")
        logger.info(f"Images without detections: {self.stats.images_without_detections}")
        logger.info(f"Output directory: {self.output_dir}")
        if self.config.save_detection_visualizations:
            logger.info(f"Visualization directory: {self.visualization_dir}")
        logger.info("=" * 60)
    
    def _get_final_stats(self) -> Dict[str, Any]:
        """Get final statistics as dictionary."""
        return {
            'config': asdict(self.config),
            'statistics': asdict(self.stats),
            'output_directory': str(self.output_dir),
            'processing_time': self.stats.processing_time,
            'summary': {
                'total_images': self.stats.total_images,
                'processed_images': self.stats.processed_images,
                'skipped_images': self.stats.skipped_images,
                'total_detections': self.stats.total_detections,
                'average_detections_per_image': self.stats.average_detections_per_image,
                'images_with_detections': self.stats.images_with_detections,
                'images_without_detections': self.stats.images_without_detections
            }
        }
    
    def cleanup(self) -> None:
        """Clean up resources."""
        if self.model is not None:
            del self.model
            self.model = None
            if hasattr(torch, 'cuda'):
                torch.cuda.empty_cache()
            logger.info("AutoLabelGenerator cleanup completed")


def auto_label_images(
    image_directory: Union[str, Path],
    model_path: str = "best.pt",
    confidence_threshold: float = 0.5,
    image_size: int = 1280,
    output_dir: str = "auto_labels",
    skip_existing_labels: bool = True,
    save_visualizations: bool = False
) -> Dict[str, Any]:
    """
    Convenience function for automatic labeling.
    
    Args:
        image_directory: Path to directory containing images
        model_path: Path to trained model weights
        confidence_threshold: Confidence threshold for detections
        image_size: Input image size for inference
        output_dir: Output directory for label files
        skip_existing_labels: Skip images that already have labels
        save_visualizations: Save detection visualizations
        
    Returns:
        Dictionary containing labeling results and statistics
    """
    # Create configuration
    config = LabelingConfig(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        image_size=image_size,
        output_dir=output_dir,
        skip_existing_labels=skip_existing_labels,
        save_detection_visualizations=save_visualizations
    )
    
    # Create and run label generator
    generator = AutoLabelGenerator(config)
    
    try:
        # Load model
        if not generator.load_model():
            raise RuntimeError("Failed to load model for labeling")
        
        # Generate labels
        results = generator.generate_labels(image_directory)
        
        return results
        
    finally:
        generator.cleanup()


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Auto-label shrimp images using trained model')
    parser.add_argument('--image-directory', type=str, required=True, help='Directory containing images to label')
    parser.add_argument('--model-path', type=str, default='best.pt', help='Path to trained model weights')
    parser.add_argument('--confidence-threshold', type=float, default=0.5, help='Confidence threshold for detections')
    parser.add_argument('--image-size', type=int, default=1280, help='Input image size for inference')
    parser.add_argument('--output-dir', type=str, default='auto_labels', help='Output directory for label files')
    parser.add_argument('--skip-existing', action='store_true', default=True, help='Skip images that already have labels')
    parser.add_argument('--save-visualizations', action='store_true', help='Save detection visualizations')
    parser.add_argument('--no-progress-bar', action='store_true', help='Disable progress bar')
    
    args = parser.parse_args()
    
    try:
        # Create configuration
        config = LabelingConfig(
            model_path=args.model_path,
            confidence_threshold=args.confidence_threshold,
            image_size=args.image_size,
            output_dir=args.output_dir,
            skip_existing_labels=args.skip_existing,
            save_detection_visualizations=args.save_visualizations,
            progress_bar=not args.no_progress_bar
        )
        
        # Create and run label generator
        generator = AutoLabelGenerator(config)
        
        # Load model
        if not generator.load_model():
            raise RuntimeError("Failed to load model for labeling")
        
        # Generate labels
        results = generator.generate_labels(args.image_directory)
        
        # Print summary
        print("\n" + "="*60)
        print("AUTO-LABELING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Images processed: {results['summary']['processed_images']}")
        print(f"Total detections: {results['summary']['total_detections']}")
        print(f"Average detections per image: {results['summary']['average_detections_per_image']:.2f}")
        print(f"Output directory: {results['output_directory']}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Auto-labeling failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    import torch
    main()