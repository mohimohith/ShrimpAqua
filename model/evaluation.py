"""
Model evaluation utilities for the shrimp counting system.

This module provides functionality to evaluate model performance using
various metrics including mAP, precision, recall, and counting accuracy.
"""

import os
import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
import logging
from sklearn.metrics import precision_score, recall_score, f1_score
from collections import defaultdict

from core.logging import get_logger
from core.config import config
from core.constants import JobStatus, DetectionStatus
from model.inference import ShrimpInferenceEngine, InferenceConfig
from dataset.dataset_loader import DatasetLoader, ShrimpAnnotation

logger = get_logger(__name__)


@dataclass
class EvaluationMetrics:
    """Evaluation metrics for model performance."""
    # Detection metrics
    mAP: float = 0.0
    mAP_50: float = 0.0
    mAP_75: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    
    # Counting metrics
    counting_accuracy: float = 0.0
    mean_absolute_error: float = 0.0
    mean_squared_error: float = 0.0
    relative_error: float = 0.0
    
    # Performance metrics
    inference_time: float = 0.0
    frames_per_second: float = 0.0
    
    # Per-class metrics
    class_metrics: Dict[str, Dict[str, float]] = None


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""
    # Evaluation parameters
    iou_thresholds: List[float] = None
    confidence_thresholds: List[float] = None
    max_detections: int = 100
    
    # Evaluation dataset
    dataset_path: Optional[str] = None
    test_split: float = 0.2
    
    # Evaluation mode
    evaluate_detection: bool = True
    evaluate_counting: bool = True
    evaluate_performance: bool = True
    
    # Output
    save_results: bool = True
    output_dir: Optional[str] = None
    
    def __post_init__(self):
        if self.iou_thresholds is None:
            self.iou_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        if self.confidence_thresholds is None:
            self.confidence_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class ModelEvaluator:
    """Evaluator for shrimp detection and counting models."""
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        """
        Initialize model evaluator.
        
        Args:
            config: Evaluation configuration
        """
        self.config = config or EvaluationConfig()
        self.inference_engine = None
        
        # Setup directories
        self.setup_directories()
        
        logger.info(f"Initialized evaluator with config: {self.config}")
    
    def setup_directories(self) -> None:
        """Setup required directories for evaluation."""
        self.output_dir = Path(self.config.output_dir or config.storage.results_dir / "evaluation")
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def setup_inference_engine(self, model_path: str) -> None:
        """Setup inference engine for evaluation."""
        inference_config = InferenceConfig(
            model_path=model_path,
            confidence_threshold=0.5,
            device=config.model.device
        )
        self.inference_engine = ShrimpInferenceEngine(inference_config)
        logger.info(f"Setup inference engine with model: {model_path}")
    
    def evaluate_model(
        self,
        model_path: str,
        dataset_path: Optional[str] = None
    ) -> EvaluationMetrics:
        """
        Evaluate model performance.
        
        Args:
            model_path: Path to model file
            dataset_path: Path to evaluation dataset
            
        Returns:
            Evaluation metrics
        """
        dataset_path = dataset_path or self.config.dataset_path
        
        if not dataset_path:
            raise ValueError("Dataset path must be provided for evaluation")
        
        logger.info(f"Starting model evaluation with {model_path} on {dataset_path}")
        
        # Setup inference engine
        self.setup_inference_engine(model_path)
        
        # Load dataset
        loader = DatasetLoader(dataset_path)
        loader.load_dataset()
        
        # Split dataset for evaluation
        _, _, test_samples = loader.split_dataset(
            train_ratio=0.6, val_ratio=0.2, test_ratio=0.2
        )
        
        metrics = EvaluationMetrics()
        
        # Evaluate detection
        if self.config.evaluate_detection:
            detection_metrics = self._evaluate_detection(test_samples)
            metrics = self._merge_metrics(metrics, detection_metrics)
        
        # Evaluate counting
        if self.config.evaluate_counting:
            counting_metrics = self._evaluate_counting(test_samples)
            metrics = self._merge_metrics(metrics, counting_metrics)
        
        # Evaluate performance
        if self.config.evaluate_performance:
            performance_metrics = self._evaluate_performance(test_samples)
            metrics = self._merge_metrics(metrics, performance_metrics)
        
        # Save results
        if self.config.save_results:
            self._save_evaluation_results(metrics, model_path)
        
        logger.info("Model evaluation completed")
        return metrics
    
    def _evaluate_detection(self, test_samples: List) -> EvaluationMetrics:
        """Evaluate detection performance."""
        logger.info("Evaluating detection performance")
        
        all_predictions = []
        all_ground_truths = []
        all_confidences = []
        
        # Process each sample
        for sample in test_samples:
            try:
                # Run inference
                result = self.inference_engine.run_inference(sample.video_path)
                
                # Extract predictions
                predictions = []
                for detection_result in result.detection_results:
                    for detection in detection_result.detections:
                        predictions.append({
                            'x': detection['x'],
                            'y': detection['y'],
                            'width': detection['width'],
                            'height': detection['height'],
                            'confidence': detection['confidence']
                        })
                
                # Extract ground truth
                ground_truths = []
                for annotation in sample.annotations:
                    ground_truths.append({
                        'x': annotation.x,
                        'y': annotation.y,
                        'width': annotation.width,
                        'height': annotation.height
                    })
                
                all_predictions.extend(predictions)
                all_ground_truths.extend(ground_truths)
                all_confidences.extend([p['confidence'] for p in predictions])
                
            except Exception as e:
                logger.warning(f"Failed to evaluate sample {sample.video_path}: {e}")
                continue
        
        # Calculate mAP
        mAP, mAP_50, mAP_75 = self._calculate_map(
            all_predictions, all_ground_truths, all_confidences
        )
        
        # Calculate precision, recall, F1
        precision, recall, f1 = self._calculate_classification_metrics(
            all_predictions, all_ground_truths
        )
        
        metrics = EvaluationMetrics(
            mAP=mAP,
            mAP_50=mAP_50,
            mAP_75=mAP_75,
            precision=precision,
            recall=recall,
            f1_score=f1
        )
        
        logger.info(f"Detection evaluation completed: mAP={mAP:.3f}, Precision={precision:.3f}, Recall={recall:.3f}")
        return metrics
    
    def _evaluate_counting(self, test_samples: List) -> EvaluationMetrics:
        """Evaluate counting performance."""
        logger.info("Evaluating counting performance")
        
        predicted_counts = []
        ground_truth_counts = []
        
        # Process each sample
        for sample in test_samples:
            try:
                # Run inference
                result = self.inference_engine.run_inference(sample.video_path)
                
                # Get predicted count
                predicted_count = result.shrimp_count
                
                # Get ground truth count
                ground_truth_count = len(sample.annotations)
                
                predicted_counts.append(predicted_count)
                ground_truth_counts.append(ground_truth_count)
                
            except Exception as e:
                logger.warning(f"Failed to evaluate counting for sample {sample.video_path}: {e}")
                continue
        
        # Calculate counting metrics
        if len(predicted_counts) > 0:
            # Accuracy (percentage of exact matches)
            exact_matches = sum(1 for p, g in zip(predicted_counts, ground_truth_counts) if p == g)
            counting_accuracy = exact_matches / len(predicted_counts)
            
            # MAE, MSE
            absolute_errors = [abs(p - g) for p, g in zip(predicted_counts, ground_truth_counts)]
            mean_absolute_error = np.mean(absolute_errors)
            mean_squared_error = np.mean([e**2 for e in absolute_errors])
            
            # Relative error
            relative_errors = [abs(p - g) / max(g, 1) for p, g in zip(predicted_counts, ground_truth_counts)]
            relative_error = np.mean(relative_errors)
            
            metrics = EvaluationMetrics(
                counting_accuracy=counting_accuracy,
                mean_absolute_error=mean_absolute_error,
                mean_squared_error=mean_squared_error,
                relative_error=relative_error
            )
            
            logger.info(f"Counting evaluation completed: Accuracy={counting_accuracy:.3f}, MAE={mean_absolute_error:.3f}")
        else:
            metrics = EvaluationMetrics()
            logger.warning("No samples evaluated for counting")
        
        return metrics
    
    def _evaluate_performance(self, test_samples: List) -> EvaluationMetrics:
        """Evaluate inference performance."""
        logger.info("Evaluating inference performance")
        
        inference_times = []
        frame_counts = []
        
        # Process a subset of samples for performance evaluation
        test_subset = test_samples[:min(10, len(test_samples))]
        
        for sample in test_subset:
            try:
                start_time = time.time()
                result = self.inference_engine.run_inference(sample.video_path)
                end_time = time.time()
                
                inference_time = end_time - start_time
                inference_times.append(inference_time)
                frame_counts.append(result.frame_count)
                
            except Exception as e:
                logger.warning(f"Failed to evaluate performance for sample {sample.video_path}: {e}")
                continue
        
        if len(inference_times) > 0:
            avg_inference_time = np.mean(inference_times)
            avg_fps = np.mean([fc / it for fc, it in zip(frame_counts, inference_times)])
            
            metrics = EvaluationMetrics(
                inference_time=avg_inference_time,
                frames_per_second=avg_fps
            )
            
            logger.info(f"Performance evaluation completed: Avg time={avg_inference_time:.3f}s, FPS={avg_fps:.1f}")
        else:
            metrics = EvaluationMetrics()
            logger.warning("No samples evaluated for performance")
        
        return metrics
    
    def _calculate_map(
        self,
        predictions: List[Dict[str, float]],
        ground_truths: List[Dict[str, float]],
        confidences: List[float]
    ) -> Tuple[float, float, float]:
        """Calculate mean Average Precision."""
        if len(predictions) == 0 or len(ground_truths) == 0:
            return 0.0, 0.0, 0.0
        
        # Sort predictions by confidence
        sorted_indices = np.argsort(confidences)[::-1]
        sorted_predictions = [predictions[i] for i in sorted_indices]
        
        # Calculate AP for different IoU thresholds
        ap_values = []
        ap_50 = 0.0
        ap_75 = 0.0
        
        for iou_threshold in self.config.iou_thresholds:
            ap = self._calculate_ap(sorted_predictions, ground_truths, iou_threshold)
            ap_values.append(ap)
            
            if iou_threshold == 0.5:
                ap_50 = ap
            elif iou_threshold == 0.75:
                ap_75 = ap
        
        mAP = np.mean(ap_values)
        
        return mAP, ap_50, ap_75
    
    def _calculate_ap(
        self,
        predictions: List[Dict[str, float]],
        ground_truths: List[Dict[str, float]],
        iou_threshold: float
    ) -> float:
        """Calculate Average Precision for a specific IoU threshold."""
        if len(predictions) == 0 or len(ground_truths) == 0:
            return 0.0
        
        # Match predictions to ground truths
        true_positives = np.zeros(len(predictions))
        false_positives = np.zeros(len(predictions))
        matched_gt = set()
        
        for i, pred in enumerate(predictions):
            max_iou = 0
            best_gt_idx = -1
            
            for j, gt in enumerate(ground_truths):
                if j in matched_gt:
                    continue
                
                iou = self._calculate_iou(pred, gt)
                if iou > max_iou:
                    max_iou = iou
                    best_gt_idx = j
            
            if max_iou >= iou_threshold and best_gt_idx != -1:
                true_positives[i] = 1
                matched_gt.add(best_gt_idx)
            else:
                false_positives[i] = 1
        
        # Calculate precision and recall
        cum_tp = np.cumsum(true_positives)
        cum_fp = np.cumsum(false_positives)
        
        recalls = cum_tp / len(ground_truths)
        precisions = cum_tp / (cum_tp + cum_fp)
        
        # Interpolate precision
        for i in range(len(precisions) - 1, 0, -1):
            precisions[i - 1] = max(precisions[i - 1], precisions[i])
        
        # Calculate AP using 101-point interpolation
        recall_levels = np.linspace(0, 1, 101)
        ap = 0
        for r in recall_levels:
            precision_at_r = max([p for r_val, p in zip(recalls, precisions) if r_val >= r] + [0])
            ap += precision_at_r / 101
        
        return ap
    
    def _calculate_iou(self, pred: Dict[str, float], gt: Dict[str, float]) -> float:
        """Calculate IoU between prediction and ground truth."""
        # Calculate intersection
        x1 = max(pred['x'], gt['x'])
        y1 = max(pred['y'], gt['y'])
        x2 = min(pred['x'] + pred['width'], gt['x'] + gt['width'])
        y2 = min(pred['y'] + pred['height'], gt['y'] + gt['height'])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Calculate union
        pred_area = pred['width'] * pred['height']
        gt_area = gt['width'] * gt['height']
        union = pred_area + gt_area - intersection
        
        return intersection / union
    
    def _calculate_classification_metrics(
        self,
        predictions: List[Dict[str, float]],
        ground_truths: List[Dict[str, float]]
    ) -> Tuple[float, float, float]:
        """Calculate precision, recall, and F1 score."""
        if len(predictions) == 0 or len(ground_truths) == 0:
            return 0.0, 0.0, 0.0
        
        # Create binary classification arrays
        y_true = np.ones(len(ground_truths))
        y_pred = np.ones(len(predictions))
        
        # For simplicity, we'll use IoU matching to determine true positives
        true_positives = 0
        for pred in predictions:
            for gt in ground_truths:
                if self._calculate_iou(pred, gt) >= 0.5:
                    true_positives += 1
                    break
        
        precision = true_positives / len(predictions) if len(predictions) > 0 else 0.0
        recall = true_positives / len(ground_truths) if len(ground_truths) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return precision, recall, f1
    
    def _merge_metrics(self, metrics1: EvaluationMetrics, metrics2: EvaluationMetrics) -> EvaluationMetrics:
        """Merge two sets of evaluation metrics."""
        merged = EvaluationMetrics()
        
        # Detection metrics
        merged.mAP = max(metrics1.mAP, metrics2.mAP)
        merged.mAP_50 = max(metrics1.mAP_50, metrics2.mAP_50)
        merged.mAP_75 = max(metrics1.mAP_75, metrics2.mAP_75)
        merged.precision = max(metrics1.precision, metrics2.precision)
        merged.recall = max(metrics1.recall, metrics2.recall)
        merged.f1_score = max(metrics1.f1_score, metrics2.f1_score)
        
        # Counting metrics
        merged.counting_accuracy = max(metrics1.counting_accuracy, metrics2.counting_accuracy)
        merged.mean_absolute_error = min(metrics1.mean_absolute_error, metrics2.mean_absolute_error)
        merged.mean_squared_error = min(metrics1.mean_squared_error, metrics2.mean_squared_error)
        merged.relative_error = min(metrics1.relative_error, metrics2.relative_error)
        
        # Performance metrics
        merged.inference_time = metrics2.inference_time or metrics1.inference_time
        merged.frames_per_second = max(metrics1.frames_per_second, metrics2.frames_per_second)
        
        return merged
    
    def _save_evaluation_results(self, metrics: EvaluationMetrics, model_path: str) -> None:
        """Save evaluation results to file."""
        # Create result filename
        model_name = Path(model_path).stem
        result_filename = f"evaluation_results_{model_name}_{int(time.time())}.json"
        result_path = self.output_dir / result_filename
        
        # Convert metrics to dict
        metrics_dict = {
            'model_path': model_path,
            'timestamp': time.time(),
            'detection_metrics': {
                'mAP': metrics.mAP,
                'mAP_50': metrics.mAP_50,
                'mAP_75': metrics.mAP_75,
                'precision': metrics.precision,
                'recall': metrics.recall,
                'f1_score': metrics.f1_score
            },
            'counting_metrics': {
                'counting_accuracy': metrics.counting_accuracy,
                'mean_absolute_error': metrics.mean_absolute_error,
                'mean_squared_error': metrics.mean_squared_error,
                'relative_error': metrics.relative_error
            },
            'performance_metrics': {
                'inference_time': metrics.inference_time,
                'frames_per_second': metrics.frames_per_second
            }
        }
        
        # Save to file
        with open(result_path, 'w') as f:
            json.dump(metrics_dict, f, indent=2)
        
        logger.info(f"Evaluation results saved to {result_path}")
    
    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.inference_engine:
            self.inference_engine.cleanup()
        
        logger.info("Evaluator cleanup completed")


class CrossValidator:
    """Cross-validation for model evaluation."""
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.evaluator = ModelEvaluator(config)
    
    def cross_validate(
        self,
        model_path: str,
        dataset_path: str,
        n_splits: int = 5
    ) -> Dict[str, List[float]]:
        """
        Perform cross-validation.
        
        Args:
            model_path: Path to model file
            dataset_path: Path to dataset
            n_splits: Number of cross-validation splits
            
        Returns:
            Cross-validation results
        """
        logger.info(f"Starting {n_splits}-fold cross-validation")
        
        # Load dataset
        loader = DatasetLoader(dataset_path)
        loader.load_dataset()
        
        # Create folds
        samples = loader.get_all_videos()
        fold_size = len(samples) // n_splits
        folds = []
        
        for i in range(n_splits):
            start_idx = i * fold_size
            end_idx = start_idx + fold_size if i < n_splits - 1 else len(samples)
            folds.append(samples[start_idx:end_idx])
        
        # Perform cross-validation
        cv_results = {
            'mAP': [],
            'precision': [],
            'recall': [],
            'counting_accuracy': [],
            'mean_absolute_error': []
        }
        
        for fold_idx, test_fold in enumerate(folds):
            logger.info(f"Processing fold {fold_idx + 1}/{n_splits}")
            
            # Create train/validation split for this fold
            train_folds = [f for i, f in enumerate(folds) if i != fold_idx]
            train_samples = [s for fold in train_folds for s in fold]
            
            # Create temporary dataset for this fold
            temp_dataset_path = self.evaluator.output_dir / f"temp_fold_{fold_idx}"
            self._create_temp_dataset(train_samples, test_fold, temp_dataset_path)
            
            # Evaluate model
            metrics = self.evaluator.evaluate_model(model_path, str(temp_dataset_path))
            
            # Store results
            cv_results['mAP'].append(metrics.mAP)
            cv_results['precision'].append(metrics.precision)
            cv_results['recall'].append(metrics.recall)
            cv_results['counting_accuracy'].append(metrics.counting_accuracy)
            cv_results['mean_absolute_error'].append(metrics.mean_absolute_error)
        
        # Calculate statistics
        cv_summary = {}
        for metric, values in cv_results.items():
            cv_summary[f"{metric}_mean"] = np.mean(values)
            cv_summary[f"{metric}_std"] = np.std(values)
            cv_summary[f"{metric}_min"] = np.min(values)
            cv_summary[f"{metric}_max"] = np.max(values)
        
        # Save results
        cv_results_path = self.evaluator.output_dir / "cross_validation_results.json"
        with open(cv_results_path, 'w') as f:
            json.dump(cv_summary, f, indent=2)
        
        logger.info("Cross-validation completed")
        return cv_summary
    
    def _create_temp_dataset(self, train_samples: List, test_samples: List, output_path: Path) -> None:
        """Create temporary dataset for cross-validation."""
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create directory structure
        (output_path / "videos" / "train").mkdir(parents=True, exist_ok=True)
        (output_path / "videos" / "test").mkdir(parents=True, exist_ok=True)
        
        # Copy videos and create annotations
        train_annotations = {}
        test_annotations = {}
        
        for sample in train_samples:
            # Copy video file
            dest = output_path / "videos" / "train" / sample.video_path.name
            import shutil
            shutil.copy(sample.video_path, dest)
            
            # Store annotations
            train_annotations[sample.video_path.stem] = [
                {
                    'x': ann.x,
                    'y': ann.y,
                    'width': ann.width,
                    'height': ann.height,
                    'confidence': ann.confidence,
                    'class_id': ann.class_id
                }
                for ann in sample.annotations
            ]
        
        for sample in test_samples:
            # Copy video file
            dest = output_path / "videos" / "test" / sample.video_path.name
            import shutil
            shutil.copy(sample.video_path, dest)
            
            # Store annotations
            test_annotations[sample.video_path.stem] = [
                {
                    'x': ann.x,
                    'y': ann.y,
                    'width': ann.width,
                    'height': ann.height,
                    'confidence': ann.confidence,
                    'class_id': ann.class_id
                }
                for ann in sample.annotations
            ]
        
        # Save annotations
        with open(output_path / "videos" / "train" / "annotations.json", 'w') as f:
            json.dump(train_annotations, f, indent=2)
        
        with open(output_path / "videos" / "test" / "annotations.json", 'w') as f:
            json.dump(test_annotations, f, indent=2)