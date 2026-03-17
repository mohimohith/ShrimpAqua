#!/usr/bin/env python3
"""
Shrimp Model Evaluator Module.

This module provides comprehensive evaluation capabilities for shrimp detection models,
including detection metrics (precision, recall, mAP) and counting error analysis.
"""

import os
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import cv2

try:
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
except ImportError as e:
    raise ImportError(
        "PyTorch and Ultralytics YOLOv8 are required for model evaluation. "
        "Install them with: pip install torch ultralytics"
    )

from core.logging import get_logger
from core.config import config
from core.constants import DetectionStatus, JobStatus

logger = get_logger(__name__)


@dataclass
class EvaluationMetrics:
    """Data class for storing evaluation metrics."""
    # Detection metrics
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    mAP50: float = 0.0
    mAP50_95: float = 0.0
    
    # Counting metrics
    count_error_absolute: float = 0.0
    count_error_percent: float = 0.0
    mean_absolute_error: float = 0.0
    mean_squared_error: float = 0.0
    
    # Additional metrics
    total_images: int = 0
    total_predictions: int = 0
    total_ground_truth: int = 0
    
    # Per-class metrics (if multi-class)
    class_metrics: Dict[str, Dict[str, float]] = None
    
    def __post_init__(self):
        if self.class_metrics is None:
            self.class_metrics = {}


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""
    # Model configuration
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.5
    device: str = "auto"
    half_precision: bool = True
    
    # Evaluation parameters
    dataset_config: str = "dataset.yaml"
    batch_size: int = 16
    image_size: int = 1280
    num_workers: int = 4
    
    # Evaluation settings
    compute_counting_error: bool = True
    save_predictions: bool = True
    save_visualizations: bool = True
    visualization_dir: str = "evaluations/visualizations"
    
    # Output settings
    output_dir: str = "evaluations"
    output_format: str = "json"  # json, csv, both


class ShrimpModelEvaluator:
    """
    Comprehensive evaluator for shrimp detection models.
    
    Features:
    - Detection metrics (precision, recall, mAP)
    - Counting error analysis
    - Ground truth vs prediction comparison
    - Visualization of results
    - Comprehensive logging and reporting
    """
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        """
        Initialize the model evaluator.
        
        Args:
            config: Evaluation configuration
        """
        self.config = config or EvaluationConfig()
        self.model = None
        self.device = self._detect_device()
        self.dataset_config = None
        
        # Setup directories
        self.setup_directories()
        
        # Statistics
        self.evaluation_stats = {
            'total_images': 0,
            'total_predictions': 0,
            'total_ground_truth': 0,
            'evaluation_time': 0.0,
            'images_with_predictions': 0,
            'images_without_predictions': 0
        }
        
        logger.info(
            f"ShrimpModelEvaluator initialized with configuration: "
            f"model_path={self.config.model_path}, "
            f"confidence_threshold={self.config.confidence_threshold}, "
            f"iou_threshold={self.config.iou_threshold}, "
            f"device={self.device}"
        )
    
    def _detect_device(self) -> str:
        """Detect and configure the best available device for evaluation."""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
                logger.info("CUDA GPU detected, using GPU for evaluation")
            else:
                device = "cpu"
                logger.warning("CUDA not available, using CPU for evaluation (slower)")
        else:
            device = self.config.device
        
        return device
    
    def setup_directories(self) -> None:
        """Setup required directories for evaluation outputs."""
        # Create output directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(self.config.output_dir) / f"evaluation_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.predictions_dir = self.output_dir / "predictions"
        self.predictions_dir.mkdir(exist_ok=True)
        
        if self.config.save_visualizations:
            self.visualization_dir = Path(self.config.visualization_dir) / f"evaluation_{timestamp}"
            self.visualization_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Evaluation outputs will be saved to: {self.output_dir}")
    
    def load_model(self) -> bool:
        """
        Load the trained model for evaluation.
        
        Returns:
            True if model loaded successfully, False otherwise.
        """
        try:
            logger.info(f"Loading model from {self.config.model_path}")
            self.model = YOLO(self.config.model_path)
            
            # Configure model for evaluation
            self.model.conf = self.config.confidence_threshold
            self.model.iou = self.config.iou_threshold
            
            # Set device
            if self.device == 'cuda' and torch.cuda.is_available():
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
            
            logger.info("Model loaded successfully for evaluation")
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
                device=self.device
            )
            logger.info("Model warmup completed")
            
        except Exception as e:
            logger.warning(f"Model warmup failed: {e}")
    
    def load_dataset_config(self) -> Dict[str, Any]:
        """Load and validate dataset configuration."""
        dataset_config_path = Path(self.config.dataset_config)
        
        if not dataset_config_path.exists():
            raise FileNotFoundError(f"Dataset configuration file not found: {dataset_config_path}")
        
        with open(dataset_config_path, 'r') as f:
            dataset_config = yaml.safe_load(f)
        
        # Validate required fields
        required_fields = ['path', 'val']
        for field in required_fields:
            if field not in dataset_config:
                raise ValueError(f"Missing required field '{field}' in dataset configuration")
        
        self.dataset_config = dataset_config
        logger.info(f"Loaded dataset configuration: {dataset_config_path}")
        return dataset_config
    
    def evaluate_detection(self) -> EvaluationMetrics:
        """
        Evaluate detection performance on validation dataset.
        
        Returns:
            EvaluationMetrics containing detection metrics.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if self.dataset_config is None:
            self.load_dataset_config()
        
        logger.info("Starting detection evaluation on validation dataset...")
        start_time = time.time()
        
        try:
            # Use YOLOv8's built-in validation
            validation_results = self.model.val(
                data=self.config.dataset_config,
                batch=self.config.batch_size,
                imgsz=self.config.image_size,
                device=self.device,
                half=self.config.half_precision if self.device == 'cuda' else False,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                plots=True,  # Generate evaluation plots
                save_json=True,  # Save results as JSON
                project=str(self.output_dir),
                name="validation",
                exist_ok=True
            )
            
            # Extract metrics from validation results
            metrics = self._extract_validation_metrics(validation_results)
            
            # Update evaluation statistics
            self.evaluation_stats['evaluation_time'] = time.time() - start_time
            self.evaluation_stats['total_images'] = metrics.total_images
            self.evaluation_stats['total_predictions'] = metrics.total_predictions
            self.evaluation_stats['total_ground_truth'] = metrics.total_ground_truth
            
            logger.info(f"Detection evaluation completed in {self.evaluation_stats['evaluation_time']:.2f}s")
            logger.info(f"Processed {metrics.total_images} images with {metrics.total_predictions} predictions")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Detection evaluation failed: {e}")
            raise
    
    def compute_count_error(self) -> Dict[str, float]:
        """
        Compute counting error metrics by comparing predicted vs actual counts.
        
        Returns:
            Dictionary containing counting error metrics.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if self.dataset_config is None:
            self.load_dataset_config()
        
        logger.info("Computing counting error metrics...")
        start_time = time.time()
        
        try:
            # Get validation dataset paths
            dataset_path = Path(self.dataset_config['path'])
            val_images_path = dataset_path / self.dataset_config['val']
            val_labels_path = dataset_path / "labels" / "val"
            
            if not val_images_path.exists():
                raise FileNotFoundError(f"Validation images directory not found: {val_images_path}")
            if not val_labels_path.exists():
                raise FileNotFoundError(f"Validation labels directory not found: {val_labels_path}")
            
            # Process validation images
            image_files = list(val_images_path.glob("*.jpg")) + list(val_images_path.glob("*.png"))
            image_files.extend(list(val_images_path.glob("*.jpeg")))
            
            if not image_files:
                raise ValueError("No validation images found in the specified directory")
            
            count_errors = []
            total_absolute_error = 0.0
            total_squared_error = 0.0
            total_ground_truth_count = 0
            total_predicted_count = 0
            
            logger.info(f"Processing {len(image_files)} validation images for counting error analysis...")
            
            for i, image_path in enumerate(image_files):
                try:
                    # Load and process image
                    image = cv2.imread(str(image_path))
                    if image is None:
                        logger.warning(f"Could not load image: {image_path}")
                        continue
                    
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Run inference
                    results = self.model.predict(
                        image,
                        conf=self.config.confidence_threshold,
                        iou=self.config.iou_threshold,
                        verbose=False
                    )
                    
                    # Get predicted count
                    predicted_count = len(results[0].boxes) if results else 0
                    total_predicted_count += predicted_count
                    
                    # Get ground truth count
                    label_file = val_labels_path / f"{image_path.stem}.txt"
                    ground_truth_count = self._load_ground_truth_count(label_file)
                    total_ground_truth_count += ground_truth_count
                    
                    # Compute errors
                    absolute_error = abs(predicted_count - ground_truth_count)
                    squared_error = absolute_error ** 2
                    
                    count_errors.append({
                        'image_name': image_path.name,
                        'predicted_count': predicted_count,
                        'ground_truth_count': ground_truth_count,
                        'absolute_error': absolute_error,
                        'squared_error': squared_error,
                        'percent_error': (absolute_error / max(ground_truth_count, 1)) * 100
                    })
                    
                    total_absolute_error += absolute_error
                    total_squared_error += squared_error
                    
                    # Save predictions if enabled
                    if self.config.save_predictions:
                        self._save_image_predictions(image_path, results, ground_truth_count)
                    
                    # Create visualization if enabled
                    if self.config.save_visualizations:
                        self._create_counting_visualization(image, results, ground_truth_count, image_path.stem)
                    
                    # Log progress
                    if (i + 1) % 10 == 0:
                        logger.info(f"Processed {i + 1}/{len(image_files)} images")
                
                except Exception as e:
                    logger.warning(f"Error processing image {image_path}: {e}")
                    continue
            
            # Calculate final metrics
            num_images = len(count_errors)
            if num_images == 0:
                logger.warning("No valid images processed for counting error analysis")
                return {}
            
            mean_absolute_error = total_absolute_error / num_images
            mean_squared_error = total_squared_error / num_images
            root_mean_squared_error = np.sqrt(mean_squared_error)
            
            # Overall percent error
            total_percent_error = (abs(total_predicted_count - total_ground_truth_count) / max(total_ground_truth_count, 1)) * 100
            
            counting_metrics = {
                'count_error_absolute': mean_absolute_error,
                'count_error_percent': total_percent_error,
                'mean_absolute_error': mean_absolute_error,
                'mean_squared_error': mean_squared_error,
                'root_mean_squared_error': root_mean_squared_error,
                'total_images_processed': num_images,
                'total_ground_truth_count': total_ground_truth_count,
                'total_predicted_count': total_predicted_count,
                'counting_accuracy': (num_images - sum(1 for error in count_errors if error['absolute_error'] > 0)) / num_images * 100
            }
            
            # Save detailed counting results
            self._save_counting_results(count_errors, counting_metrics)
            
            evaluation_time = time.time() - start_time
            logger.info(f"Counting error analysis completed in {evaluation_time:.2f}s")
            logger.info(f"Overall counting error: {total_percent_error:.2f}%")
            logger.info(f"Mean absolute error: {mean_absolute_error:.2f}")
            
            return counting_metrics
            
        except Exception as e:
            logger.error(f"Counting error computation failed: {e}")
            raise
    
    def _load_ground_truth_count(self, label_file: Path) -> int:
        """Load ground truth count from YOLO label file."""
        if not label_file.exists():
            return 0
        
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
            return len(lines)
        except Exception as e:
            logger.warning(f"Error reading label file {label_file}: {e}")
            return 0
    
    def _extract_validation_metrics(self, validation_results) -> EvaluationMetrics:
        """Extract metrics from YOLOv8 validation results."""
        metrics = EvaluationMetrics()
        
        # Extract basic metrics if available
        if hasattr(validation_results, 'results_dict'):
            results_dict = validation_results.results_dict
            
            # Detection metrics
            metrics.precision = results_dict.get('metrics/precision', 0.0)
            metrics.recall = results_dict.get('metrics/recall', 0.0)
            metrics.mAP50 = results_dict.get('metrics/mAP50', 0.0)
            metrics.mAP50_95 = results_dict.get('metrics/mAP50-95', 0.0)
            
            # Calculate F1 score
            if metrics.precision + metrics.recall > 0:
                metrics.f1_score = 2 * (metrics.precision * metrics.recall) / (metrics.precision + metrics.recall)
        
        # Additional statistics
        if hasattr(validation_results, 'box'):
            metrics.total_ground_truth = validation_results.box
        if hasattr(validation_results, 'nlabels'):
            metrics.total_images = validation_results.nlabels
        
        return metrics
    
    def _save_image_predictions(self, image_path: Path, results, ground_truth_count: int) -> None:
        """Save prediction results for an image."""
        try:
            prediction_data = {
                'image_path': str(image_path),
                'ground_truth_count': ground_truth_count,
                'predicted_count': len(results[0].boxes) if results else 0,
                'predictions': []
            }
            
            if results and results[0].boxes:
                for box in results[0].boxes:
                    prediction_data['predictions'].append({
                        'x1': float(box.xyxy[0][0]),
                        'y1': float(box.xyxy[0][1]),
                        'x2': float(box.xyxy[0][2]),
                        'y2': float(box.xyxy[0][3]),
                        'confidence': float(box.conf[0]),
                        'class_id': int(box.cls[0])
                    })
            
            # Save to JSON file
            prediction_file = self.predictions_dir / f"{image_path.stem}_predictions.json"
            with open(prediction_file, 'w') as f:
                json.dump(prediction_data, f, indent=2)
                
        except Exception as e:
            logger.warning(f"Failed to save predictions for {image_path}: {e}")
    
    def _create_counting_visualization(self, image: np.ndarray, results, ground_truth_count: int, image_name: str) -> None:
        """Create visualization showing ground truth vs predicted counts."""
        try:
            # Create visualization image
            viz_image = image.copy()
            
            # Draw predicted bounding boxes
            if results and results[0].boxes:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(viz_image, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green for predictions
            
            # Add text overlay with counts
            predicted_count = len(results[0].boxes) if results else 0
            error = abs(predicted_count - ground_truth_count)
            percent_error = (error / max(ground_truth_count, 1)) * 100
            
            text_lines = [
                f"Image: {image_name}",
                f"Ground Truth: {ground_truth_count}",
                f"Predicted: {predicted_count}",
                f"Error: {error} ({percent_error:.1f}%)"
            ]
            
            # Add text to image
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2
            color = (255, 255, 255)
            background_color = (0, 0, 0)
            
            for i, text in enumerate(text_lines):
                text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                text_x = 10
                text_y = 30 + i * 30
                
                # Draw background rectangle
                cv2.rectangle(viz_image, (text_x - 5, text_y - text_size[1] - 5), 
                             (text_x + text_size[0] + 5, text_y + 5), background_color, -1)
                
                # Draw text
                cv2.putText(viz_image, text, (text_x, text_y), font, font_scale, color, thickness)
            
            # Save visualization
            viz_file = self.visualization_dir / f"{image_name}_counting_viz.jpg"
            cv2.imwrite(str(viz_file), cv2.cvtColor(viz_image, cv2.COLOR_RGB2BGR))
            
        except Exception as e:
            logger.warning(f"Failed to create visualization for {image_name}: {e}")
    
    def _save_counting_results(self, count_errors: List[Dict], counting_metrics: Dict[str, float]) -> None:
        """Save detailed counting results to file."""
        try:
            # Save detailed errors
            errors_file = self.output_dir / "counting_errors.json"
            with open(errors_file, 'w') as f:
                json.dump(count_errors, f, indent=2)
            
            # Save summary metrics
            metrics_file = self.output_dir / "counting_metrics.json"
            with open(metrics_file, 'w') as f:
                json.dump(counting_metrics, f, indent=2)
            
            # Create summary report
            report_file = self.output_dir / "counting_report.txt"
            with open(report_file, 'w') as f:
                f.write("Shrimp Counting Evaluation Report\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Total images processed: {counting_metrics['total_images_processed']}\n")
                f.write(f"Total ground truth count: {counting_metrics['total_ground_truth_count']}\n")
                f.write(f"Total predicted count: {counting_metrics['total_predicted_count']}\n\n")
                f.write("Counting Metrics:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Overall percent error: {counting_metrics['count_error_percent']:.2f}%\n")
                f.write(f"Mean absolute error: {counting_metrics['mean_absolute_error']:.2f}\n")
                f.write(f"Root mean squared error: {counting_metrics['root_mean_squared_error']:.2f}\n")
                f.write(f"Counting accuracy: {counting_metrics['counting_accuracy']:.2f}%\n")
            
            logger.info(f"Counting results saved to {self.output_dir}")
            
        except Exception as e:
            logger.warning(f"Failed to save counting results: {e}")
    
    def evaluate_model(self) -> Dict[str, Any]:
        """
        Perform complete model evaluation including detection and counting metrics.
        
        Returns:
            Dictionary containing all evaluation results.
        """
        logger.info("Starting comprehensive model evaluation...")
        start_time = time.time()
        
        try:
            # Load model if not already loaded
            if self.model is None:
                if not self.load_model():
                    raise RuntimeError("Failed to load model for evaluation")
            
            # Evaluate detection metrics
            detection_metrics = self.evaluate_detection()
            
            # Compute counting error metrics
            counting_metrics = self.compute_count_error()
            
            # Combine results
            evaluation_results = {
                'detection_metrics': asdict(detection_metrics),
                'counting_metrics': counting_metrics,
                'evaluation_summary': {
                    'total_evaluation_time': time.time() - start_time,
                    'model_path': self.config.model_path,
                    'confidence_threshold': self.config.confidence_threshold,
                    'iou_threshold': self.config.iou_threshold,
                    'device': self.device,
                    'dataset_config': self.config.dataset_config
                },
                'evaluation_stats': self.evaluation_stats
            }
            
            # Save complete results
            results_file = self.output_dir / "evaluation_results.json"
            with open(results_file, 'w') as f:
                json.dump(evaluation_results, f, indent=2, default=str)
            
            # Log summary
            self._log_evaluation_summary(detection_metrics, counting_metrics)
            
            logger.info("Comprehensive model evaluation completed successfully!")
            return evaluation_results
            
        except Exception as e:
            logger.error(f"Model evaluation failed: {e}")
            raise
    
    def _log_evaluation_summary(self, detection_metrics: EvaluationMetrics, counting_metrics: Dict[str, float]) -> None:
        """Log comprehensive evaluation summary."""
        logger.info("=" * 60)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Detection Metrics:")
        logger.info(f"  Precision: {detection_metrics.precision:.4f}")
        logger.info(f"  Recall: {detection_metrics.recall:.4f}")
        logger.info(f"  F1 Score: {detection_metrics.f1_score:.4f}")
        logger.info(f"  mAP@0.5: {detection_metrics.mAP50:.4f}")
        logger.info(f"  mAP@0.5:0.95: {detection_metrics.mAP50_95:.4f}")
        logger.info("")
        logger.info(f"Counting Metrics:")
        logger.info(f"  Count Error (percent): {counting_metrics.get('count_error_percent', 0):.2f}%")
        logger.info(f"  Mean Absolute Error: {counting_metrics.get('mean_absolute_error', 0):.2f}")
        logger.info(f"  Root Mean Squared Error: {counting_metrics.get('root_mean_squared_error', 0):.2f}")
        logger.info(f"  Counting Accuracy: {counting_metrics.get('counting_accuracy', 0):.2f}%")
        logger.info("=" * 60)
    
    def cleanup(self) -> None:
        """Clean up resources."""
        if self.model is not None:
            del self.model
            self.model = None
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            logger.info("Model evaluation cleanup completed")


def evaluate_shrimp_model(
    model_path: str,
    dataset_config: str,
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    device: str = "auto"
) -> Dict[str, Any]:
    """
    Convenience function for quick model evaluation.
    
    Args:
        model_path: Path to trained model weights
        dataset_config: Path to dataset configuration file
        confidence_threshold: Confidence threshold for evaluation
        iou_threshold: IoU threshold for evaluation
        device: Device for evaluation
        
    Returns:
        Dictionary containing evaluation results
    """
    config = EvaluationConfig(
        model_path=model_path,
        dataset_config=dataset_config,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        device=device
    )
    
    evaluator = ShrimpModelEvaluator(config)
    
    try:
        results = evaluator.evaluate_model()
        return results
    finally:
        evaluator.cleanup()


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate shrimp detection model')
    parser.add_argument('--model-path', type=str, required=True, help='Path to trained model weights')
    parser.add_argument('--dataset-config', type=str, required=True, help='Path to dataset configuration')
    parser.add_argument('--confidence-threshold', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--iou-threshold', type=float, default=0.5, help='IoU threshold')
    parser.add_argument('--device', type=str, default='auto', help='Device for evaluation')
    parser.add_argument('--output-dir', type=str, default='evaluations', help='Output directory')
    
    args = parser.parse_args()
    
    try:
        results = evaluate_shrimp_model(
            model_path=args.model_path,
            dataset_config=args.dataset_config,
            confidence_threshold=args.confidence_threshold,
            iou_threshold=args.iou_threshold,
            device=args.device
        )
        
        print("\nEvaluation completed successfully!")
        print(f"Results saved to: {results['evaluation_summary']['output_dir']}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    import sys
    import time
    import yaml
    
    main()