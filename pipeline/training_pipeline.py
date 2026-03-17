#!/usr/bin/env python3
"""
Shrimp Training Pipeline Orchestrator.

This module provides a complete automated pipeline for shrimp detection model training,
including dataset validation, data augmentation, model training, evaluation, and export.
"""

import os
import sys
import json
import yaml
import logging
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum

# Import required modules
try:
    import torch
    from ultralytics import YOLO
except ImportError as e:
    raise ImportError(
        "PyTorch and Ultralytics YOLOv8 are required for training pipeline. "
        "Install them with: pip install torch ultralytics"
    )

from core.logging import get_logger
from core.config import config
from core.constants import DetectionStatus, JobStatus

# Import pipeline components
from dataset.shrimp_augmentation import ShrimpAugmentationPipeline, ShrimpAugmentationConfig
from model.evaluator import ShrimpModelEvaluator, EvaluationConfig, evaluate_shrimp_model
from model.trainer import ShrimpDetectionTrainer  # Will create this
from dataset.dataset_validator import DatasetValidator

logger = get_logger(__name__)


class PipelineStage(Enum):
    """Enumeration of pipeline stages."""
    DATASET_VALIDATION = "dataset_validation"
    AUGMENTATION_SETUP = "augmentation_setup"
    MODEL_TRAINING = "model_training"
    MODEL_EVALUATION = "model_evaluation"
    MODEL_EXPORT = "model_export"
    REPORT_GENERATION = "report_generation"


@dataclass
class TrainingMetadata:
    """Data class for storing training metadata."""
    # Pipeline information
    pipeline_version: str = "1.0.0"
    pipeline_start_time: str = ""
    pipeline_end_time: str = ""
    pipeline_duration: float = 0.0
    pipeline_status: str = "running"
    
    # Dataset information
    dataset_path: str = ""
    dataset_config: str = ""
    training_images: int = 0
    validation_images: int = 0
    test_images: int = 0
    total_images: int = 0
    classes: List[str] = None
    
    # Augmentation information
    augmentation_enabled: bool = True
    augmentation_config: Dict[str, Any] = None
    
    # Training information
    model_version: str = ""
    model_path: str = ""
    base_model: str = "yolov8n.pt"
    image_size: int = 1280
    epochs: int = 100
    batch_size: int = 16
    optimizer: str = "AdamW"
    learning_rate: float = 0.001
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.5
    device: str = "auto"
    early_stopping: bool = True
    patience: int = 10
    
    # Evaluation information
    evaluation_metrics: Dict[str, Any] = None
    counting_metrics: Dict[str, Any] = None
    
    # Export information
    exported_models: List[str] = None
    model_weights_path: str = ""
    model_onnx_path: str = ""
    model_engine_path: str = ""
    
    # Performance information
    training_time: float = 0.0
    evaluation_time: float = 0.0
    total_pipeline_time: float = 0.0
    
    def __post_init__(self):
        if self.classes is None:
            self.classes = []
        if self.augmentation_config is None:
            self.augmentation_config = {}
        if self.evaluation_metrics is None:
            self.evaluation_metrics = {}
        if self.counting_metrics is None:
            self.counting_metrics = {}
        if self.exported_models is None:
            self.exported_models = []


@dataclass
class PipelineConfig:
    """Configuration for the training pipeline."""
    # Dataset configuration
    dataset_config: str = "dataset.yaml"
    validate_dataset: bool = True
    
    # Augmentation configuration
    enable_augmentation: bool = True
    augmentation_config: Dict[str, Any] = None
    
    # Training configuration
    model_path: str = "yolov8n.pt"
    image_size: int = 1280
    epochs: int = 100
    batch_size: int = 16
    optimizer: str = "AdamW"
    learning_rate: float = 0.001
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.5
    device: str = "auto"
    early_stopping: bool = True
    patience: int = 10
    warmup_epochs: int = 3
    label_smoothing: float = 0.0
    
    # Evaluation configuration
    evaluate_model: bool = True
    evaluation_confidence_threshold: float = 0.5
    evaluation_iou_threshold: float = 0.5
    
    # Export configuration
    export_model: bool = True
    export_formats: List[str] = None  # ['pt', 'onnx', 'engine']
    export_int8: bool = False
    export_fp16: bool = True
    
    # Output configuration
    output_dir: str = "training_pipeline"
    save_training_logs: bool = True
    save_evaluation_results: bool = True
    save_augmentation_samples: bool = True
    generate_report: bool = True
    
    def __post_init__(self):
        if self.augmentation_config is None:
            self.augmentation_config = {}
        if self.export_formats is None:
            self.export_formats = ['pt', 'onnx']


class ShrimpTrainingPipeline:
    """
    Complete training pipeline orchestrator for shrimp detection models.
    
    Pipeline stages:
    1. Dataset validation
    2. Data augmentation setup
    3. Model training
    4. Model evaluation
    5. Model export
    6. Report generation
    
    Features:
    - Automated pipeline execution
    - Comprehensive logging and monitoring
    - Reproducible training with metadata tracking
    - Configurable pipeline stages
    - Error handling and recovery
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the training pipeline.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config or PipelineConfig()
        self.metadata = TrainingMetadata()
        self.pipeline_start_time = None
        self.current_stage = None
        
        # Pipeline components
        self.dataset_validator = None
        self.augmentation_pipeline = None
        self.trainer = None
        self.evaluator = None
        
        # Setup directories
        self.setup_directories()
        
        # Initialize metadata
        self.initialize_metadata()
        
        logger.info(f"ShrimpTrainingPipeline initialized with configuration: {self.config}")
    
    def setup_directories(self) -> None:
        """Setup required directories for pipeline outputs."""
        # Create output directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(self.config.output_dir) / f"pipeline_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.logs_dir = self.output_dir / "logs"
        self.logs_dir.mkdir(exist_ok=True)
        
        self.reports_dir = self.output_dir / "reports"
        self.reports_dir.mkdir(exist_ok=True)
        
        self.models_dir = self.output_dir / "models"
        self.models_dir.mkdir(exist_ok=True)
        
        self.augmentation_dir = self.output_dir / "augmentation_samples"
        self.augmentation_dir.mkdir(exist_ok=True)
        
        logger.info(f"Pipeline outputs will be saved to: {self.output_dir}")
    
    def initialize_metadata(self) -> None:
        """Initialize training metadata."""
        self.metadata.pipeline_start_time = datetime.now().isoformat()
        self.metadata.pipeline_status = "running"
        self.metadata.model_version = f"shrimp_yolo_v{self.metadata.pipeline_version}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.metadata.dataset_config = self.config.dataset_config
        self.metadata.base_model = self.config.model_path
        self.metadata.image_size = self.config.image_size
        self.metadata.epochs = self.config.epochs
        self.metadata.batch_size = self.config.batch_size
        self.metadata.optimizer = self.config.optimizer
        self.metadata.learning_rate = self.config.learning_rate
        self.metadata.confidence_threshold = self.config.confidence_threshold
        self.metadata.iou_threshold = self.config.iou_threshold
        self.metadata.early_stopping = self.config.early_stopping
        self.metadata.patience = self.config.patience
        self.metadata.augmentation_enabled = self.config.enable_augmentation
        self.metadata.augmentation_config = self.config.augmentation_config
    
    def run_training_pipeline(self) -> Dict[str, Any]:
        """
        Execute the complete training pipeline.
        
        Returns:
            Dictionary containing pipeline results and metadata
        """
        self.pipeline_start_time = time.time()
        logger.info("Starting Shrimp Training Pipeline...")
        logger.info("=" * 60)
        
        try:
            # Stage 1: Dataset Validation
            self._execute_stage(PipelineStage.DATASET_VALIDATION, self._validate_dataset)
            
            # Stage 2: Augmentation Setup
            if self.config.enable_augmentation:
                self._execute_stage(PipelineStage.AUGMENTATION_SETUP, self._setup_augmentation)
            
            # Stage 3: Model Training
            self._execute_stage(PipelineStage.MODEL_TRAINING, self._train_model)
            
            # Stage 4: Model Evaluation
            if self.config.evaluate_model:
                self._execute_stage(PipelineStage.MODEL_EVALUATION, self._evaluate_model)
            
            # Stage 5: Model Export
            if self.config.export_model:
                self._execute_stage(PipelineStage.MODEL_EXPORT, self._export_model)
            
            # Stage 6: Report Generation
            if self.config.generate_report:
                self._execute_stage(PipelineStage.REPORT_GENERATION, self._generate_report)
            
            # Complete pipeline
            self._complete_pipeline(success=True)
            
            logger.info("=" * 60)
            logger.info("Shrimp Training Pipeline completed successfully!")
            logger.info(f"Pipeline duration: {self.metadata.total_pipeline_time:.2f} seconds")
            logger.info(f"Model version: {self.metadata.model_version}")
            logger.info(f"Best model saved to: {self.metadata.model_weights_path}")
            
            return self._get_pipeline_results()
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}")
            self._complete_pipeline(success=False, error=str(e))
            raise
    
    def _execute_stage(self, stage: PipelineStage, stage_function) -> None:
        """Execute a pipeline stage with error handling and logging."""
        self.current_stage = stage
        stage_start_time = time.time()
        
        logger.info(f"Executing stage: {stage.value.upper()}")
        logger.info("-" * 40)
        
        try:
            stage_function()
            stage_duration = time.time() - stage_start_time
            logger.info(f"Stage {stage.value} completed successfully in {stage_duration:.2f} seconds")
            
        except Exception as e:
            logger.error(f"Stage {stage.value} failed: {e}")
            raise
    
    def _validate_dataset(self) -> None:
        """Validate the dataset configuration and structure."""
        logger.info("Validating dataset...")
        
        # Load dataset configuration
        dataset_config_path = Path(self.config.dataset_config)
        if not dataset_config_path.exists():
            raise FileNotFoundError(f"Dataset configuration file not found: {dataset_config_path}")
        
        with open(dataset_config_path, 'r') as f:
            dataset_config = yaml.safe_load(f)
        
        # Validate required fields
        required_fields = ['path', 'train', 'val', 'names']
        for field in required_fields:
            if field not in dataset_config:
                raise ValueError(f"Missing required field '{field}' in dataset configuration")
        
        # Validate dataset structure
        dataset_path = Path(dataset_config['path'])
        train_path = dataset_path / dataset_config['train']
        val_path = dataset_path / dataset_config['val']
        
        if not train_path.exists():
            raise FileNotFoundError(f"Training directory not found: {train_path}")
        if not val_path.exists():
            raise FileNotFoundError(f"Validation directory not found: {val_path}")
        
        # Count images
        train_images = list(train_path.glob("*.jpg")) + list(train_path.glob("*.png"))
        val_images = list(val_path.glob("*.jpg")) + list(val_path.glob("*.png"))
        
        # Count labels if available
        train_labels_path = dataset_path / "labels" / "train"
        val_labels_path = dataset_path / "labels" / "val"
        
        train_labels = []
        val_labels = []
        if train_labels_path.exists():
            train_labels = list(train_labels_path.glob("*.txt"))
        if val_labels_path.exists():
            val_labels = list(val_labels_path.glob("*.txt"))
        
        # Update metadata
        self.metadata.dataset_path = str(dataset_path)
        self.metadata.training_images = len(train_images)
        self.metadata.validation_images = len(val_images)
        self.metadata.total_images = len(train_images) + len(val_images)
        self.metadata.classes = list(dataset_config.get('names', {}).values())
        
        logger.info(f"Dataset validation completed:")
        logger.info(f"  Training images: {len(train_images)}")
        logger.info(f"  Validation images: {len(val_images)}")
        logger.info(f"  Total images: {len(train_images) + len(val_images)}")
        logger.info(f"  Classes: {self.metadata.classes}")
        logger.info(f"  Train labels: {len(train_labels)}")
        logger.info(f"  Validation labels: {len(val_labels)}")
        
        # Validate label-image correspondence
        if len(train_labels) != len(train_images):
            logger.warning(f"Label-image mismatch in training set: {len(train_labels)} labels vs {len(train_images)} images")
        if len(val_labels) != len(val_images):
            logger.warning(f"Label-image mismatch in validation set: {len(val_labels)} labels vs {len(val_images)} images")
    
    def _setup_augmentation(self) -> None:
        """Setup the data augmentation pipeline."""
        logger.info("Setting up augmentation pipeline...")
        
        # Create augmentation configuration
        augmentation_config = ShrimpAugmentationConfig(**self.config.augmentation_config)
        self.augmentation_pipeline = ShrimpAugmentationPipeline(augmentation_config)
        
        # Test augmentation with sample images
        if self.config.save_augmentation_samples:
            self._save_augmentation_samples()
        
        logger.info("Augmentation pipeline setup completed")
        logger.info(f"Augmentation enabled: {self.config.enable_augmentation}")
        logger.info(f"Augmentation configuration: {self.config.augmentation_config}")
    
    def _save_augmentation_samples(self) -> None:
        """Save sample augmented images for inspection."""
        try:
            # Get sample images from training set
            dataset_config_path = Path(self.config.dataset_config)
            with open(dataset_config_path, 'r') as f:
                dataset_config = yaml.safe_load(f)
            
            dataset_path = Path(dataset_config['path'])
            train_path = dataset_path / dataset_config['train']
            sample_images = list(train_path.glob("*.jpg"))[:5]  # Get first 5 images
            
            if not sample_images:
                logger.warning("No sample images found for augmentation testing")
                return
            
            for i, image_path in enumerate(sample_images):
                # Load image
                import cv2
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Apply augmentation
                result = self.augmentation_pipeline.augment(image)
                augmented_image = result['image']
                
                # Save sample
                sample_path = self.augmentation_dir / f"sample_{i+1}_augmented.jpg"
                import matplotlib.pyplot as plt
                plt.figure(figsize=(10, 5))
                plt.subplot(1, 2, 1)
                plt.imshow(image)
                plt.title("Original")
                plt.subplot(1, 2, 2)
                plt.imshow(augmented_image.permute(1, 2, 0).numpy())
                plt.title("Augmented")
                plt.savefig(sample_path, dpi=150, bbox_inches='tight')
                plt.close()
                
            logger.info(f"Saved {len(sample_images)} augmentation samples to {self.augmentation_dir}")
            
        except Exception as e:
            logger.warning(f"Failed to save augmentation samples: {e}")
    
    def _train_model(self) -> None:
        """Train the shrimp detection model."""
        logger.info("Starting model training...")
        training_start_time = time.time()
        
        # Create training configuration
        training_config = {
            'dataset_config': self.config.dataset_config,
            'model_path': self.config.model_path,
            'image_size': self.config.image_size,
            'epochs': self.config.epochs,
            'batch_size': self.config.batch_size,
            'optimizer': self.config.optimizer,
            'learning_rate': self.config.learning_rate,
            'output_dir': str(self.models_dir),
            'early_stopping': self.config.early_stopping,
            'patience': self.config.patience,
            'warmup_epochs': self.config.warmup_epochs,
            'label_smoothing': self.config.label_smoothing
        }
        
        # Initialize trainer
        self.trainer = ShrimpDetectionTrainer(training_config)
        
        # Load model
        if not self.trainer.load_model():
            raise RuntimeError("Failed to load model for training")
        
        # Start training
        results = self.trainer.train()
        
        # Update metadata with training results
        self.metadata.training_time = time.time() - training_start_time
        self.metadata.model_path = results.get('best_model_path', '')
        self.metadata.model_weights_path = results.get('best_model_path', '')
        
        # Extract training metrics if available
        if 'final_metrics' in results:
            self.metadata.evaluation_metrics.update(results['final_metrics'])
        
        logger.info(f"Model training completed in {self.metadata.training_time:.2f} seconds")
        logger.info(f"Best model saved to: {self.metadata.model_weights_path}")
    
    def _evaluate_model(self) -> None:
        """Evaluate the trained model."""
        logger.info("Starting model evaluation...")
        evaluation_start_time = time.time()
        
        # Create evaluation configuration
        evaluation_config = EvaluationConfig(
            model_path=self.metadata.model_weights_path,
            dataset_config=self.config.dataset_config,
            confidence_threshold=self.config.evaluation_confidence_threshold,
            iou_threshold=self.config.evaluation_iou_threshold,
            device=self.config.device,
            output_dir=str(self.output_dir / "evaluation")
        )
        
        # Run evaluation
        results = evaluate_shrimp_model(
            model_path=self.metadata.model_weights_path,
            dataset_config=self.config.dataset_config,
            confidence_threshold=self.config.evaluation_confidence_threshold,
            iou_threshold=self.config.evaluation_iou_threshold,
            device=self.config.device
        )
        
        # Update metadata with evaluation results
        self.metadata.evaluation_time = time.time() - evaluation_start_time
        self.metadata.evaluation_metrics = results.get('detection_metrics', {})
        self.metadata.counting_metrics = results.get('counting_metrics', {})
        
        logger.info(f"Model evaluation completed in {self.metadata.evaluation_time:.2f} seconds")
        logger.info(f"Evaluation results:")
        logger.info(f"  Precision: {self.metadata.evaluation_metrics.get('precision', 0):.4f}")
        logger.info(f"  Recall: {self.metadata.evaluation_metrics.get('recall', 0):.4f}")
        logger.info(f"  mAP@0.5: {self.metadata.evaluation_metrics.get('mAP50', 0):.4f}")
        logger.info(f"  Count Error: {self.metadata.counting_metrics.get('count_error_percent', 0):.2f}%")
    
    def _export_model(self) -> None:
        """Export the trained model to various formats."""
        logger.info("Starting model export...")
        
        if not self.metadata.model_weights_path or not Path(self.metadata.model_weights_path).exists():
            logger.warning("No model weights found for export")
            return
        
        # Load model for export
        model = YOLO(self.metadata.model_weights_path)
        
        # Export to different formats
        for format_type in self.config.export_formats:
            try:
                export_path = self.models_dir / f"model.{format_type}"
                
                if format_type == 'pt':
                    # PyTorch format (already in .pt format)
                    shutil.copy(self.metadata.model_weights_path, export_path)
                    logger.info(f"Model exported to PyTorch format: {export_path}")
                
                elif format_type == 'onnx':
                    # ONNX format
                    model.export(format='onnx', half=self.config.export_fp16, opset=12)
                    onnx_path = Path(self.metadata.model_weights_path).with_suffix('.onnx')
                    if onnx_path.exists():
                        shutil.copy(onnx_path, export_path)
                        self.metadata.model_onnx_path = str(export_path)
                        logger.info(f"Model exported to ONNX format: {export_path}")
                
                elif format_type == 'engine':
                    # TensorRT engine format (requires TensorRT)
                    if self.config.export_int8:
                        model.export(format='engine', half=self.config.export_fp16, int8=True)
                    else:
                        model.export(format='engine', half=self.config.export_fp16)
                    engine_path = Path(self.metadata.model_weights_path).with_suffix('.engine')
                    if engine_path.exists():
                        shutil.copy(engine_path, export_path)
                        self.metadata.model_engine_path = str(export_path)
                        logger.info(f"Model exported to TensorRT engine format: {export_path}")
                
                self.metadata.exported_models.append(str(export_path))
                
            except Exception as e:
                logger.warning(f"Failed to export model to {format_type} format: {e}")
        
        logger.info(f"Model export completed. Exported formats: {self.metadata.exported_models}")
    
    def _generate_report(self) -> None:
        """Generate comprehensive training report."""
        logger.info("Generating training report...")
        
        # Create report data
        report_data = {
            "model_version": self.metadata.model_version,
            "pipeline_metadata": {
                "pipeline_version": self.metadata.pipeline_version,
                "start_time": self.metadata.pipeline_start_time,
                "end_time": self.metadata.pipeline_end_time,
                "duration_seconds": self.metadata.total_pipeline_time,
                "status": self.metadata.pipeline_status
            },
            "dataset_info": {
                "dataset_path": self.metadata.dataset_path,
                "training_images": self.metadata.training_images,
                "validation_images": self.metadata.validation_images,
                "test_images": self.metadata.test_images,
                "total_images": self.metadata.total_images,
                "classes": self.metadata.classes
            },
            "training_config": {
                "base_model": self.metadata.base_model,
                "image_size": self.metadata.image_size,
                "epochs": self.metadata.epochs,
                "batch_size": self.metadata.batch_size,
                "optimizer": self.metadata.optimizer,
                "learning_rate": self.metadata.learning_rate,
                "confidence_threshold": self.metadata.confidence_threshold,
                "iou_threshold": self.metadata.iou_threshold,
                "early_stopping": self.metadata.early_stopping,
                "patience": self.metadata.patience
            },
            "augmentation_config": self.metadata.augmentation_config,
            "training_results": {
                "training_time_seconds": self.metadata.training_time,
                "model_weights_path": self.metadata.model_weights_path,
                "evaluation_metrics": self.metadata.evaluation_metrics,
                "counting_metrics": self.metadata.counting_metrics
            },
            "export_results": {
                "exported_models": self.metadata.exported_models,
                "model_onnx_path": self.metadata.model_onnx_path,
                "model_engine_path": self.metadata.model_engine_path
            },
            "performance_summary": {
                "precision": self.metadata.evaluation_metrics.get('precision', 0),
                "recall": self.metadata.evaluation_metrics.get('recall', 0),
                "f1_score": self.metadata.evaluation_metrics.get('f1_score', 0),
                "mAP50": self.metadata.evaluation_metrics.get('mAP50', 0),
                "mAP50_95": self.metadata.evaluation_metrics.get('mAP50_95', 0),
                "count_error_percent": self.metadata.counting_metrics.get('count_error_percent', 0),
                "mean_absolute_error": self.metadata.counting_metrics.get('mean_absolute_error', 0),
                "counting_accuracy": self.metadata.counting_metrics.get('counting_accuracy', 0)
            }
        }
        
        # Save JSON report
        report_json_path = self.reports_dir / "training_report.json"
        with open(report_json_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        # Save text report
        report_txt_path = self.reports_dir / "training_report.txt"
        with open(report_txt_path, 'w') as f:
            f.write("Shrimp Detection Model Training Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Model Version: {self.metadata.model_version}\n")
            f.write(f"Pipeline Duration: {self.metadata.total_pipeline_time:.2f} seconds\n")
            f.write(f"Training Images: {self.metadata.training_images}\n")
            f.write(f"Validation Images: {self.metadata.validation_images}\n")
            f.write(f"Total Images: {self.metadata.total_images}\n\n")
            f.write("Training Configuration:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Base Model: {self.metadata.base_model}\n")
            f.write(f"Image Size: {self.metadata.image_size}\n")
            f.write(f"Epochs: {self.metadata.epochs}\n")
            f.write(f"Batch Size: {self.metadata.batch_size}\n")
            f.write(f"Optimizer: {self.metadata.optimizer}\n")
            f.write(f"Learning Rate: {self.metadata.learning_rate}\n\n")
            f.write("Performance Results:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Precision: {self.metadata.evaluation_metrics.get('precision', 0):.4f}\n")
            f.write(f"Recall: {self.metadata.evaluation_metrics.get('recall', 0):.4f}\n")
            f.write(f"F1 Score: {self.metadata.evaluation_metrics.get('f1_score', 0):.4f}\n")
            f.write(f"mAP@0.5: {self.metadata.evaluation_metrics.get('mAP50', 0):.4f}\n")
            f.write(f"mAP@0.5:0.95: {self.metadata.evaluation_metrics.get('mAP50_95', 0):.4f}\n")
            f.write(f"Count Error: {self.metadata.counting_metrics.get('count_error_percent', 0):.2f}%\n")
            f.write(f"Counting Accuracy: {self.metadata.counting_metrics.get('counting_accuracy', 0):.2f}%\n\n")
            f.write(f"Model Weights: {self.metadata.model_weights_path}\n")
            f.write(f"Exported Models: {', '.join(self.metadata.exported_models)}\n")
        
        logger.info(f"Training report saved to: {report_json_path}")
        logger.info(f"Text report saved to: {report_txt_path}")
    
    def _complete_pipeline(self, success: bool, error: Optional[str] = None) -> None:
        """Complete the pipeline execution."""
        self.metadata.pipeline_end_time = datetime.now().isoformat()
        self.metadata.total_pipeline_time = time.time() - self.pipeline_start_time
        self.metadata.pipeline_status = "completed" if success else "failed"
        
        # Save metadata
        metadata_path = self.output_dir / "pipeline_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(asdict(self.metadata), f, indent=2, default=str)
        
        if not success:
            logger.error(f"Pipeline failed: {error}")
        else:
            logger.info("Pipeline completed successfully")
    
    def _get_pipeline_results(self) -> Dict[str, Any]:
        """Get complete pipeline results."""
        return {
            "metadata": asdict(self.metadata),
            "output_directory": str(self.output_dir),
            "report_files": {
                "json": str(self.reports_dir / "training_report.json"),
                "text": str(self.reports_dir / "training_report.txt")
            },
            "model_files": {
                "weights": self.metadata.model_weights_path,
                "onnx": self.metadata.model_onnx_path,
                "engine": self.metadata.model_engine_path
            },
            "performance_summary": {
                "model_version": self.metadata.model_version,
                "training_images": self.metadata.training_images,
                "validation_images": self.metadata.validation_images,
                "epochs": self.metadata.epochs,
                "precision": self.metadata.evaluation_metrics.get('precision', 0),
                "recall": self.metadata.evaluation_metrics.get('recall', 0),
                "count_error_percent": self.metadata.counting_metrics.get('count_error_percent', 0)
            }
        }


def run_training_pipeline(config: Optional[PipelineConfig] = None) -> Dict[str, Any]:
    """
    Convenience function to run the complete training pipeline.
    
    Args:
        config: Pipeline configuration
        
    Returns:
        Dictionary containing pipeline results
    """
    pipeline = ShrimpTrainingPipeline(config)
    return pipeline.run_training_pipeline()


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run shrimp detection model training pipeline')
    parser.add_argument('--config', type=str, help='Path to pipeline configuration file')
    parser.add_argument('--dataset-config', type=str, default='dataset.yaml', help='Dataset configuration file')
    parser.add_argument('--model-path', type=str, default='yolov8n.pt', help='Base model path')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Training batch size')
    parser.add_argument('--image-size', type=int, default=1280, help='Input image size')
    parser.add_argument('--output-dir', type=str, default='training_pipeline', help='Output directory')
    parser.add_argument('--disable-augmentation', action='store_true', help='Disable data augmentation')
    parser.add_argument('--disable-evaluation', action='store_true', help='Disable model evaluation')
    parser.add_argument('--disable-export', action='store_true', help='Disable model export')
    parser.add_argument('--export-formats', type=str, nargs='+', default=['pt', 'onnx'], help='Export formats')
    
    args = parser.parse_args()
    
    try:
        # Create pipeline configuration
        config = PipelineConfig(
            dataset_config=args.dataset_config,
            model_path=args.model_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            output_dir=args.output_dir,
            enable_augmentation=not args.disable_augmentation,
            evaluate_model=not args.disable_evaluation,
            export_model=not args.disable_export,
            export_formats=args.export_formats
        )
        
        # Run pipeline
        results = run_training_pipeline(config)
        
        print("\n" + "="*60)
        print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Model Version: {results['performance_summary']['model_version']}")
        print(f"Training Images: {results['performance_summary']['training_images']}")
        print(f"Validation Images: {results['performance_summary']['validation_images']}")
        print(f"Epochs: {results['performance_summary']['epochs']}")
        print(f"Precision: {results['performance_summary']['precision']:.4f}")
        print(f"Recall: {results['performance_summary']['recall']:.4f}")
        print(f"Count Error: {results['performance_summary']['count_error_percent']:.2f}%")
        print(f"Output Directory: {results['output_directory']}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()