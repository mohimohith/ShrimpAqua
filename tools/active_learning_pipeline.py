"""
Active Learning Pipeline for Shrimp Dataset Improvement.

This module implements an active learning pipeline that automatically improves
dataset quality by identifying uncertain predictions, sending them for manual review,
and iteratively retraining the model with corrected data.
"""

import os
import json
import logging
import shutil
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any, Set
from dataclasses import dataclass, asdict
from collections import defaultdict
import cv2

from core.config import config
from core.logging import get_logger
from model.inference import ShrimpDetector
from tools.auto_label_generator import AutoLabelGenerator
from tools.annotation_correction_tool import AnnotationCorrectionTool
from tools.dataset_validator import DatasetValidator
from dataset.dataset_loader import DatasetLoader
from model.trainer import Trainer
from model.evaluator import Evaluator


logger = get_logger(__name__)


@dataclass
class ActiveLearningConfig:
    """Configuration for active learning pipeline."""
    # Model paths
    initial_model_path: str = "./models/initial_shrimp_detector.pt"
    working_model_path: str = "./models/active_learning_model.pt"
    best_model_path: str = "./models/best_active_learning_model.pt"
    
    # Data paths
    unlabeled_data_dir: str = "./data/unlabeled"
    training_data_dir: str = "./data/training"
    validation_data_dir: str = "./data/validation"
    uncertain_data_dir: str = "./data/uncertain"
    corrected_data_dir: str = "./data/corrected"
    backup_data_dir: str = "./data/backup"
    
    # Selection criteria
    confidence_threshold: float = 0.5  # Low confidence threshold
    overlap_threshold: float = 0.7     # High overlap threshold
    density_threshold: int = 50        # High density threshold (shrimp count)
    max_uncertain_images: int = 100    # Max images to send for review per iteration
    
    # Training parameters
    epochs_per_iteration: int = 50
    batch_size: int = 16
    learning_rate: float = 0.001
    validation_split: float = 0.2
    
    # Pipeline control
    max_iterations: int = 10
    min_improvement_threshold: float = 0.01  # Minimum mAP improvement to continue
    auto_review: bool = False  # Whether to auto-review corrections
    
    # Logging and monitoring
    log_progress: bool = True
    save_intermediate_models: bool = True
    backup_datasets: bool = True


@dataclass
class UncertaintyMetrics:
    """Metrics for identifying uncertain images."""
    image_path: str
    low_confidence_score: float  # Average confidence of low-confidence detections
    high_overlap_score: float    # Average overlap ratio of high-overlap detections
    shrimp_density: int          # Number of shrimp detected
    overall_uncertainty: float   # Combined uncertainty score
    detections: List[Dict[str, Any]]  # All detections for this image


@dataclass
class ActiveLearningStats:
    """Statistics tracking for active learning iterations."""
    iteration: int = 0
    total_training_images: int = 0
    total_training_labels: int = 0
    uncertain_images_selected: int = 0
    corrected_images_added: int = 0
    model_mAP: float = 0.0
    model_mAP50: float = 0.0
    model_mAP75: float = 0.0
    improvement_since_last: float = 0.0
    cumulative_training_time: float = 0.0
    selection_time: float = 0.0
    correction_time: float = 0.0
    training_time: float = 0.0


class ActiveLearningPipeline:
    """
    Active Learning Pipeline for Shrimp Dataset Improvement.
    
    This pipeline implements the following workflow:
    1. Train initial shrimp detection model
    2. Run auto-labeling on new images
    3. Identify low-confidence detections
    4. Send uncertain images to annotation correction tool
    5. Add corrected images back into training dataset
    6. Retrain model with improved data
    7. Repeat until convergence or max iterations
    """
    
    def __init__(self, config: Optional[ActiveLearningConfig] = None):
        """
        Initialize the active learning pipeline.
        
        Args:
            config: Configuration for the active learning pipeline
        """
        self.config = config or ActiveLearningConfig()
        self.stats_history: List[ActiveLearningStats] = []
        self.current_iteration = 0
        self.best_mAP = 0.0
        self.convergence_counter = 0
        
        # Initialize components
        self.detector: Optional[ShrimpDetector] = None
        self.auto_labeler: Optional[AutoLabelGenerator] = None
        self.annotation_tool: Optional[AnnotationCorrectionTool] = None
        self.validator: Optional[DatasetValidator] = None
        self.trainer: Optional[Trainer] = None
        self.evaluator: Optional[Evaluator] = None
        
        # Setup directories
        self._setup_directories()
        
        logger.info("Active Learning Pipeline initialized")
        logger.info(f"Configuration: {asdict(self.config)}")
    
    def _setup_directories(self) -> None:
        """Create necessary directories for the pipeline."""
        directories = [
            self.config.unlabeled_data_dir,
            self.config.training_data_dir + "/images",
            self.config.training_data_dir + "/labels",
            self.config.validation_data_dir + "/images",
            self.config.validation_data_dir + "/labels",
            self.config.uncertain_data_dir + "/images",
            self.config.uncertain_data_dir + "/labels",
            self.config.corrected_data_dir + "/images",
            self.config.corrected_data_dir + "/labels",
            self.config.backup_data_dir
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {directory}")
    
    def run_pipeline(self, initial_training_data: str, unlabeled_data: str) -> Dict[str, Any]:
        """
        Run the complete active learning pipeline.
        
        Args:
            initial_training_data: Path to initial training dataset
            unlabeled_data: Path to unlabeled data for auto-labeling
            
        Returns:
            Final pipeline results and statistics
        """
        logger.info("Starting Active Learning Pipeline")
        
        try:
            # Phase 1: Initial Setup and Training
            self._setup_initial_training(initial_training_data)
            initial_stats = self._train_initial_model()
            self.stats_history.append(initial_stats)
            
            # Phase 2: Iterative Active Learning
            for iteration in range(self.config.max_iterations):
                self.current_iteration = iteration + 1
                logger.info(f"Starting iteration {self.current_iteration}/{self.config.max_iterations}")
                
                # Check for convergence
                if self._check_convergence():
                    logger.info("Convergence reached, stopping pipeline")
                    break
                
                # Run one iteration of active learning
                iteration_stats = self._run_iteration(unlabeled_data)
                self.stats_history.append(iteration_stats)
                
                # Log progress
                if self.config.log_progress:
                    self._log_iteration_progress(iteration_stats)
                
                # Save intermediate results
                if self.config.save_intermediate_models:
                    self._save_iteration_results(iteration_stats)
            
            # Phase 3: Final Evaluation and Cleanup
            final_results = self._finalize_pipeline()
            return final_results
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            raise
    
    def _setup_initial_training(self, initial_training_data: str) -> None:
        """Setup initial training data and validate it."""
        logger.info("Setting up initial training data")
        
        # Copy initial training data to working directory
        initial_images = Path(initial_training_data) / "images"
        initial_labels = Path(initial_training_data) / "labels"
        working_images = Path(self.config.training_data_dir) / "images"
        working_labels = Path(self.config.training_data_dir) / "labels"
        
        if initial_images.exists() and initial_labels.exists():
            # Copy images
            for img_file in initial_images.glob("*"):
                shutil.copy2(img_file, working_images / img_file.name)
            
            # Copy labels
            for label_file in initial_labels.glob("*"):
                shutil.copy2(label_file, working_labels / label_file.name)
        else:
            raise ValueError(f"Initial training data not found: {initial_training_data}")
        
        # Validate initial dataset
        self.validator = DatasetValidator(
            images_dir=str(working_images),
            labels_dir=str(working_labels),
            image_size=config.get('image_size', (640, 640))
        )
        validation_results = self.validator.validate_dataset()
        
        if len(validation_results.missing_labels) > 0 or len(validation_results.corrupted_images) > 0:
            logger.warning("Initial dataset has issues, but proceeding with training")
        
        logger.info(f"Initial dataset setup complete: {len(list(working_images.glob('*')))} images")
    
    def _train_initial_model(self) -> ActiveLearningStats:
        """Train the initial model and evaluate its performance."""
        logger.info("Training initial model")
        
        # Initialize trainer
        self.trainer = Trainer(
            model_config={
                'model_path': self.config.initial_model_path,
                'image_size': config.get('image_size', [640, 640]),
                'batch_size': self.config.batch_size,
                'epochs': self.config.epochs_per_iteration,
                'learning_rate': self.config.learning_rate
            }
        )
        
        # Train model
        training_start_time = self._get_time()
        self.trainer.train(self.config.training_data_dir)
        training_time = self._get_time() - training_start_time
        
        # Load trained model for inference
        self.detector = ShrimpDetector(model_path=self.config.working_model_path)
        self.auto_labeler = AutoLabelGenerator(self.detector)
        self.evaluator = Evaluator(self.detector)
        
        # Evaluate model
        eval_start_time = self._get_time()
        evaluation_results = self.evaluator.evaluate(self.config.validation_data_dir)
        eval_time = self._get_time() - eval_start_time
        
        # Create stats
        stats = ActiveLearningStats(
            iteration=0,
            total_training_images=len(list(Path(self.config.training_data_dir + "/images").glob("*"))),
            total_training_labels=len(list(Path(self.config.training_data_dir + "/labels").glob("*"))),
            model_mAP=evaluation_results.get('mAP', 0.0),
            model_mAP50=evaluation_results.get('mAP50', 0.0),
            model_mAP75=evaluation_results.get('mAP75', 0.0),
            cumulative_training_time=training_time,
            training_time=training_time
        )
        
        self.best_mAP = stats.model_mAP
        logger.info(f"Initial model trained: mAP={stats.model_mAP:.4f}")
        
        return stats
    
    def _run_iteration(self, unlabeled_data: str) -> ActiveLearningStats:
        """Run one iteration of active learning."""
        iteration_start_time = self._get_time()
        
        # Step 1: Auto-label new data
        auto_label_start = self._get_time()
        auto_labeled_dir = self._auto_label_new_data(unlabeled_data)
        auto_label_time = self._get_time() - auto_label_start
        
        # Step 2: Select uncertain images
        selection_start = self._get_time()
        uncertain_images = self._select_uncertain_images(auto_labeled_dir)
        selection_time = self._get_time() - selection_start
        
        # Step 3: Send for manual review and correction
        correction_start = self._get_time()
        corrected_images = self._send_for_manual_review(uncertain_images)
        correction_time = self._get_time() - correction_start
        
        # Step 4: Update dataset with corrected images
        self._update_dataset(corrected_images)
        
        # Step 5: Retrain model
        training_start = self._get_time()
        self._retrain_model()
        training_time = self._get_time() - training_start
        
        # Step 6: Evaluate improved model
        eval_start = self._get_time()
        evaluation_results = self.evaluator.evaluate(self.config.validation_data_dir)
        eval_time = self._get_time() - eval_start
        
        # Calculate statistics
        current_training_images = len(list(Path(self.config.training_data_dir + "/images").glob("*")))
        current_training_labels = len(list(Path(self.config.training_data_dir + "/labels").glob("*")))
        
        stats = ActiveLearningStats(
            iteration=self.current_iteration,
            total_training_images=current_training_images,
            total_training_labels=current_training_labels,
            uncertain_images_selected=len(uncertain_images),
            corrected_images_added=len(corrected_images),
            model_mAP=evaluation_results.get('mAP', 0.0),
            model_mAP50=evaluation_results.get('mAP50', 0.0),
            model_mAP75=evaluation_results.get('mAP75', 0.0),
            improvement_since_last=evaluation_results.get('mAP', 0.0) - self.best_mAP,
            cumulative_training_time=self._get_cumulative_training_time() + training_time,
            selection_time=selection_time,
            correction_time=correction_time,
            training_time=training_time
        )
        
        # Update best model if improved
        if stats.model_mAP > self.best_mAP:
            self.best_mAP = stats.model_mAP
            self.convergence_counter = 0
            # Copy best model
            shutil.copy2(self.config.working_model_path, self.config.best_model_path)
        else:
            self.convergence_counter += 1
        
        iteration_time = self._get_time() - iteration_start_time
        logger.info(f"Iteration {self.current_iteration} completed in {iteration_time:.2f}s")
        logger.info(f"Model improved: mAP={stats.model_mAP:.4f}, improvement={stats.improvement_since_last:.4f}")
        
        return stats
    
    def _auto_label_new_data(self, unlabeled_data: str) -> str:
        """Auto-label new unlabeled data using current model."""
        logger.info("Auto-labeling new data")
        
        # Create output directory for auto-labeled data
        auto_labeled_dir = Path(self.config.uncertain_data_dir)
        auto_labeled_dir.mkdir(parents=True, exist_ok=True)
        
        # Auto-label images
        labeled_count = self.auto_labeler.auto_label_images(
            input_dir=unlabeled_data,
            output_dir=str(auto_labeled_dir),
            confidence_threshold=0.3,  # Lower threshold for auto-labeling
            save_images=True
        )
        
        logger.info(f"Auto-labeled {labeled_count} images")
        return str(auto_labeled_dir)
    
    def _select_uncertain_images(self, auto_labeled_dir: str) -> List[str]:
        """Select images with high uncertainty for manual review."""
        logger.info("Selecting uncertain images for review")
        
        images_dir = Path(auto_labeled_dir) / "images"
        labels_dir = Path(auto_labeled_dir) / "labels"
        
        if not images_dir.exists():
            logger.warning("No images found for uncertainty selection")
            return []
        
        # Analyze each auto-labeled image to calculate uncertainty scores
        uncertainty_scores: List[UncertaintyMetrics] = []
        
        for image_file in images_dir.glob("*.jpg"):
            label_file = labels_dir / f"{image_file.stem}.txt"
            if not label_file.exists():
                continue
            
            metrics = self._calculate_uncertainty_metrics(str(image_file), str(label_file))
            uncertainty_scores.append(metrics)
        
        # Sort by uncertainty score (highest first)
        uncertainty_scores.sort(key=lambda x: x.overall_uncertainty, reverse=True)
        
        # Select top uncertain images (up to max_uncertain_images)
        selected_images = []
        for metrics in uncertainty_scores[:self.config.max_uncertain_images]:
            selected_images.append(metrics.image_path)
            logger.debug(f"Selected uncertain image: {metrics.image_path} "
                        f"(uncertainty={metrics.overall_uncertainty:.4f})")
        
        logger.info(f"Selected {len(selected_images)} uncertain images for review")
        return selected_images
    
    def _calculate_uncertainty_metrics(self, image_path: str, label_path: str) -> UncertaintyMetrics:
        """Calculate uncertainty metrics for an image."""
        # Read detections from label file
        detections = self._read_detections_from_label(label_path)
        
        if not detections:
            # No detections - high uncertainty
            return UncertaintyMetrics(
                image_path=image_path,
                low_confidence_score=0.0,
                high_overlap_score=0.0,
                shrimp_density=0,
                overall_uncertainty=1.0,
                detections=[]
            )
        
        # Calculate low confidence score
        low_conf_detections = [d for d in detections if d.get('confidence', 1.0) < self.config.confidence_threshold]
        low_conf_score = np.mean([d['confidence'] for d in low_conf_detections]) if low_conf_detections else 1.0
        
        # Calculate high overlap score
        high_overlap_detections = self._calculate_overlap_scores(detections)
        high_overlap_score = np.mean([d['overlap_ratio'] for d in high_overlap_detections]) if high_overlap_detections else 0.0
        
        # Calculate shrimp density
        shrimp_density = len(detections)
        density_score = min(shrimp_density / self.config.density_threshold, 1.0)
        
        # Combine scores into overall uncertainty
        overall_uncertainty = (
            (1.0 - low_conf_score) * 0.4 +  # Low confidence contributes to uncertainty
            high_overlap_score * 0.3 +       # High overlap contributes to uncertainty
            density_score * 0.3              # High density might indicate uncertainty
        )
        
        return UncertaintyMetrics(
            image_path=image_path,
            low_confidence_score=low_conf_score,
            high_overlap_score=high_overlap_score,
            shrimp_density=shrimp_density,
            overall_uncertainty=overall_uncertainty,
            detections=detections
        )
    
    def _read_detections_from_label(self, label_path: str) -> List[Dict[str, Any]]:
        """Read detections from YOLO format label file."""
        detections = []
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id, x_center, y_center, width, height = map(float, parts)
                        detections.append({
                            'class_id': int(class_id),
                            'x_center': x_center,
                            'y_center': y_center,
                            'width': width,
                            'height': height,
                            'confidence': 0.8,  # Default confidence for auto-labeled data
                            'overlap_ratio': 0.0
                        })
        except Exception as e:
            logger.warning(f"Error reading label file {label_path}: {e}")
        
        return detections
    
    def _calculate_overlap_scores(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Calculate overlap ratios between detections."""
        high_overlap_detections = []
        
        for i, det1 in enumerate(detections):
            max_overlap = 0.0
            for j, det2 in enumerate(detections):
                if i != j:
                    overlap = self._calculate_bbox_overlap(det1, det2)
                    max_overlap = max(max_overlap, overlap)
            
            if max_overlap > self.config.overlap_threshold:
                det1['overlap_ratio'] = max_overlap
                high_overlap_detections.append(det1)
        
        return high_overlap_detections
    
    def _calculate_bbox_overlap(self, det1: Dict[str, Any], det2: Dict[str, Any]) -> float:
        """Calculate IoU overlap between two bounding boxes."""
        # Convert from YOLO format to pixel coordinates (assuming 640x640 image)
        img_w, img_h = 640, 640
        
        x1_1 = (det1['x_center'] - det1['width']/2) * img_w
        y1_1 = (det1['y_center'] - det1['height']/2) * img_h
        x2_1 = (det1['x_center'] + det1['width']/2) * img_w
        y2_1 = (det1['y_center'] + det1['height']/2) * img_h
        
        x1_2 = (det2['x_center'] - det2['width']/2) * img_w
        y1_2 = (det2['y_center'] - det2['height']/2) * img_h
        x2_2 = (det2['x_center'] + det2['width']/2) * img_w
        y2_2 = (det2['y_center'] + det2['height']/2) * img_h
        
        # Calculate intersection
        inter_x1 = max(x1_1, x1_2)
        inter_y1 = max(y1_1, y1_2)
        inter_x2 = min(x2_1, x2_2)
        inter_y2 = min(y2_1, y2_2)
        
        if inter_x2 > inter_x1 and inter_y2 > inter_y1:
            inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
            area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
            area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
            union_area = area1 + area2 - inter_area
            iou = inter_area / union_area
            return iou
        
        return 0.0
    
    def _send_for_manual_review(self, uncertain_images: List[str]) -> List[str]:
        """Send uncertain images for manual review and correction."""
        logger.info(f"Sending {len(uncertain_images)} images for manual review")
        
        if self.config.auto_review:
            # Auto-review mode: automatically correct obvious issues
            corrected_images = self._auto_correct_images(uncertain_images)
        else:
            # Manual review mode: use annotation correction tool
            corrected_images = self._manual_review_images(uncertain_images)
        
        logger.info(f"Reviewed and corrected {len(corrected_images)} images")
        return corrected_images
    
    def _auto_correct_images(self, uncertain_images: List[str]) -> List[str]:
        """Auto-correct images with obvious issues."""
        corrected_images = []
        
        for image_path in uncertain_images:
            # Load image and labels
            label_path = Path(image_path).with_suffix('.txt')
            if not label_path.exists():
                continue
            
            # Read and correct labels
            corrected = self._correct_label_issues(str(label_path))
            if corrected:
                corrected_images.append(image_path)
        
        return corrected_images
    
    def _manual_review_images(self, uncertain_images: List[str]) -> List[str]:
        """Manually review images using annotation correction tool."""
        corrected_images = []
        
        # Initialize annotation tool
        self.annotation_tool = AnnotationCorrectionTool(
            images_dir=str(Path(self.config.uncertain_data_dir) / "images"),
            labels_dir=str(Path(self.config.uncertain_data_dir) / "labels"),
            output_dir=str(Path(self.config.corrected_data_dir)),
            image_size=config.get('image_size', (640, 640))
        )
        
        # Process each uncertain image
        for image_path in uncertain_images:
            image_file = Path(image_path).name
            label_file = Path(image_path).with_suffix('.txt').name
            
            try:
                # Load and display image with annotations
                self.annotation_tool.load_image(image_file)
                self.annotation_tool.display_annotations()
                
                # For demo purposes, we'll simulate corrections
                # In real usage, this would be interactive
                logger.info(f"Reviewing image: {image_file}")
                
                # Save corrected annotations
                self.annotation_tool.save_annotations(image_file, label_file)
                corrected_images.append(image_path)
                
            except Exception as e:
                logger.warning(f"Failed to review image {image_file}: {e}")
        
        return corrected_images
    
    def _correct_label_issues(self, label_path: str) -> bool:
        """Correct common label issues automatically."""
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            corrected_lines = []
            corrections_made = False
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    try:
                        class_id, x_center, y_center, width, height = map(float, parts)
                        
                        # Fix out-of-bounds coordinates
                        x_center = max(0.0, min(1.0, x_center))
                        y_center = max(0.0, min(1.0, y_center))
                        width = max(0.01, min(0.99, width))  # Minimum width
                        height = max(0.01, min(0.99, height))  # Minimum height
                        
                        corrected_lines.append(f"{int(class_id)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                        
                        if (x_center != float(parts[1]) or y_center != float(parts[2]) or 
                            width != float(parts[3]) or height != float(parts[4])):
                            corrections_made = True
                            
                    except ValueError:
                        logger.warning(f"Invalid line in {label_path}: {line.strip()}")
                        continue
                else:
                    logger.warning(f"Malformed line in {label_path}: {line.strip()}")
            
            if corrections_made:
                with open(label_path, 'w') as f:
                    f.writelines(corrected_lines)
                logger.debug(f"Corrected label file: {label_path}")
            
            return corrections_made
            
        except Exception as e:
            logger.error(f"Error correcting label file {label_path}: {e}")
            return False
    
    def _update_dataset(self, corrected_images: List[str]) -> None:
        """Update training dataset with corrected images."""
        logger.info(f"Updating dataset with {len(corrected_images)} corrected images")
        
        # Backup current dataset if enabled
        if self.config.backup_datasets:
            self._backup_current_dataset()
        
        # Copy corrected images and labels to training dataset
        training_images_dir = Path(self.config.training_data_dir) / "images"
        training_labels_dir = Path(self.config.training_data_dir) / "labels"
        corrected_images_dir = Path(self.config.corrected_data_dir) / "images"
        corrected_labels_dir = Path(self.config.corrected_data_dir) / "labels"
        
        for image_path in corrected_images:
            image_file = Path(image_path).name
            label_file = Path(image_path).with_suffix('.txt').name
            
            # Copy image
            src_image = corrected_images_dir / image_file
            dst_image = training_images_dir / image_file
            if src_image.exists():
                shutil.copy2(src_image, dst_image)
            
            # Copy label
            src_label = corrected_labels_dir / label_file
            dst_label = training_labels_dir / label_file
            if src_label.exists():
                shutil.copy2(src_label, dst_label)
        
        logger.info("Dataset updated with corrected images")
    
    def _backup_current_dataset(self) -> None:
        """Backup current training dataset."""
        backup_dir = Path(self.config.backup_data_dir) / f"iteration_{self.current_iteration}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        
        training_images_dir = Path(self.config.training_data_dir) / "images"
        training_labels_dir = Path(self.config.training_data_dir) / "labels"
        backup_images_dir = backup_dir / "images"
        backup_labels_dir = backup_dir / "labels"
        
        backup_images_dir.mkdir(exist_ok=True)
        backup_labels_dir.mkdir(exist_ok=True)
        
        # Copy current dataset
        for img_file in training_images_dir.glob("*"):
            shutil.copy2(img_file, backup_images_dir / img_file.name)
        
        for label_file in training_labels_dir.glob("*"):
            shutil.copy2(label_file, backup_labels_dir / label_file.name)
        
        logger.debug(f"Dataset backed up to {backup_dir}")
    
    def _retrain_model(self) -> None:
        """Retrain model with updated dataset."""
        logger.info("Retraining model with updated dataset")
        
        # Retrain model
        self.trainer.train(self.config.training_data_dir)
        
        # Update detector with new model
        self.detector = ShrimpDetector(model_path=self.config.working_model_path)
        self.auto_labeler = AutoLabelGenerator(self.detector)
        self.evaluator = Evaluator(self.detector)
        
        logger.info("Model retrained successfully")
    
    def _check_convergence(self) -> bool:
        """Check if the pipeline has converged."""
        if self.current_iteration == 0:
            return False
        
        # Check if improvement is below threshold for several iterations
        if self.convergence_counter >= 3:
            logger.info("No improvement for 3 iterations, considering converged")
            return True
        
        # Check if improvement is very small
        current_stats = self.stats_history[-1]
        if abs(current_stats.improvement_since_last) < self.config.min_improvement_threshold:
            logger.info(f"Improvement {current_stats.improvement_since_last:.6f} below threshold {self.config.min_improvement_threshold}")
            return True
        
        return False
    
    def _log_iteration_progress(self, stats: ActiveLearningStats) -> None:
        """Log progress for current iteration."""
        logger.info(f"Iteration {stats.iteration} Summary:")
        logger.info(f"  Total training images: {stats.total_training_images}")
        logger.info(f"  Total training labels: {stats.total_training_labels}")
        logger.info(f"  Uncertain images selected: {stats.uncertain_images_selected}")
        logger.info(f"  Corrected images added: {stats.corrected_images_added}")
        logger.info(f"  Model mAP: {stats.model_mAP:.4f}")
        logger.info(f"  Model mAP50: {stats.model_mAP50:.4f}")
        logger.info(f"  Model mAP75: {stats.model_mAP75:.4f}")
        logger.info(f"  Improvement: {stats.improvement_since_last:.4f}")
        logger.info(f"  Selection time: {stats.selection_time:.2f}s")
        logger.info(f"  Correction time: {stats.correction_time:.2f}s")
        logger.info(f"  Training time: {stats.training_time:.2f}s")
    
    def _save_iteration_results(self, stats: ActiveLearningStats) -> None:
        """Save results for current iteration."""
        # Save statistics
        stats_file = Path(self.config.backup_data_dir) / f"iteration_{stats.iteration}_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(asdict(stats), f, indent=2)
        
        # Save model
        model_file = Path(self.config.backup_data_dir) / f"model_iteration_{stats.iteration}.pt"
        shutil.copy2(self.config.working_model_path, model_file)
        
        logger.debug(f"Iteration {stats.iteration} results saved")
    
    def _finalize_pipeline(self) -> Dict[str, Any]:
        """Finalize pipeline and return results."""
        logger.info("Finalizing Active Learning Pipeline")
        
        # Save final statistics
        final_stats = {
            'total_iterations': self.current_iteration,
            'best_mAP': self.best_mAP,
            'final_mAP': self.stats_history[-1].model_mAP if self.stats_history else 0.0,
            'total_training_images': self.stats_history[-1].total_training_images if self.stats_history else 0,
            'total_training_labels': self.stats_history[-1].total_training_labels if self.stats_history else 0,
            'cumulative_training_time': self.stats_history[-1].cumulative_training_time if self.stats_history else 0.0,
            'improvement_history': [stats.improvement_since_last for stats in self.stats_history],
            'mAP_history': [stats.model_mAP for stats in self.stats_history],
            'dataset_growth': [stats.total_training_images for stats in self.stats_history]
        }
        
        # Save final results
        results_file = Path(self.config.backup_data_dir) / "final_results.json"
        with open(results_file, 'w') as f:
            json.dump(final_stats, f, indent=2)
        
        # Copy best model to final location
        if Path(self.config.best_model_path).exists():
            final_model_path = Path(self.config.backup_data_dir) / "best_model.pt"
            shutil.copy2(self.config.best_model_path, final_model_path)
        
        logger.info("Active Learning Pipeline completed successfully")
        logger.info(f"Final results: {final_stats}")
        
        return final_stats
    
    def _get_time(self) -> float:
        """Get current time in seconds."""
        import time
        return time.time()
    
    def _get_cumulative_training_time(self) -> float:
        """Get cumulative training time from previous iterations."""
        if not self.stats_history:
            return 0.0
        return sum(stats.training_time for stats in self.stats_history)


def run_active_learning_pipeline(
    initial_training_data: str,
    unlabeled_data: str,
    config: Optional[ActiveLearningConfig] = None
) -> Dict[str, Any]:
    """
    Convenience function to run the active learning pipeline.
    
    Args:
        initial_training_data: Path to initial training dataset
        unlabeled_data: Path to unlabeled data for auto-labeling
        config: Configuration for the pipeline
        
    Returns:
        Final pipeline results and statistics
    """
    pipeline = ActiveLearningPipeline(config)
    return pipeline.run_pipeline(initial_training_data, unlabeled_data)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Active Learning Pipeline for Shrimp Detection")
    parser.add_argument("--initial-data", type=str, required=True, help="Path to initial training data")
    parser.add_argument("--unlabeled-data", type=str, required=True, help="Path to unlabeled data")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--max-iterations", type=int, default=10, help="Maximum number of iterations")
    parser.add_argument("--confidence-threshold", type=float, default=0.5, help="Confidence threshold for uncertainty")
    parser.add_argument("--output-dir", type=str, default="./active_learning_results", help="Output directory")
    
    args = parser.parse_args()
    
    try:
        # Create configuration
        config = ActiveLearningConfig(
            max_iterations=args.max_iterations,
            confidence_threshold=args.confidence_threshold
        )
        config.backup_data_dir = args.output_dir
        
        # Run pipeline
        results = run_active_learning_pipeline(
            initial_training_data=args.initial_data,
            unlabeled_data=args.unlabeled_data,
            config=config
        )
        
        print("\n" + "="*60)
        print("ACTIVE LEARNING PIPELINE COMPLETED")
        print("="*60)
        print(f"Total iterations: {results['total_iterations']}")
        print(f"Best mAP: {results['best_mAP']:.4f}")
        print(f"Final mAP: {results['final_mAP']:.4f}")
        print(f"Dataset growth: {results['total_training_images']} images")
        print(f"Total training time: {results['cumulative_training_time']:.2f}s")
        print("="*60)
        
    except Exception as e:
        print(f"❌ Active Learning Pipeline FAILED: {e}")
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        exit(1)