"""
Model training pipeline for the shrimp counting system.

This module provides functionality to train YOLOv8 models for shrimp detection
with proper configuration, data loading, and training management.
"""

import os
import yaml
import torch
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from core.logging import get_logger
from core.config import config
from dataset.dataset_loader import DatasetLoader
from dataset.augmentation import AugmentationConfig, ShrimpAugmentation
from model.evaluation import ModelEvaluator

logger = get_logger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    # Model configuration
    model_name: str = "yolov8n.pt"
    num_classes: int = 1
    img_size: int = 640
    pretrained: bool = True
    
    # Training parameters
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.01
    weight_decay: float = 0.0005
    momentum: float = 0.937
    
    # Data configuration
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    
    # Augmentation configuration
    augmentation_enabled: bool = True
    augmentation_config: Optional[AugmentationConfig] = None
    
    # Optimization configuration
    optimizer: str = "SGD"  # SGD, Adam, AdamW
    scheduler: str = "CosineAnnealingLR"  # CosineAnnealingLR, StepLR, ReduceLROnPlateau
    warmup_epochs: int = 3
    
    # Regularization
    label_smoothing: float = 0.0
    dropout_rate: float = 0.0
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 10
    min_delta: float = 0.001
    
    # Checkpointing
    save_best_only: bool = True
    save_frequency: int = 10
    
    # Logging
    log_frequency: int = 10
    wandb_enabled: bool = False
    wandb_project: str = "shrimp-counting"
    
    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    mixed_precision: bool = True


class ShrimpModelTrainer:
    """Trainer for shrimp detection models."""
    
    def __init__(self, config: Optional[TrainingConfig] = None):
        """
        Initialize model trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config or TrainingConfig()
        self.model = None
        self.best_model_path = None
        self.training_history = []
        
        # Setup directories
        self.setup_directories()
        
        # Setup logging
        self.setup_logging()
        
        logger.info(f"Initialized trainer with config: {self.config}")
    
    def setup_directories(self) -> None:
        """Setup required directories for training."""
        self.output_dir = Path(config.storage.results_dir) / "training"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.log_dir = self.output_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)
    
    def setup_logging(self) -> None:
        """Setup training-specific logging."""
        if self.config.wandb_enabled:
            try:
                import wandb
                wandb.init(
                    project=self.config.wandb_project,
                    config=self.config.__dict__,
                    dir=str(self.log_dir)
                )
                logger.info("WandB logging enabled")
            except ImportError:
                logger.warning("WandB not available, disabling wandb logging")
                self.config.wandb_enabled = False
    
    def create_data_config(self, dataset_path: Union[str, Path]) -> Dict[str, Any]:
        """Create YOLOv8 data configuration file."""
        dataset_path = Path(dataset_path)
        
        data_config = {
            'train': str(dataset_path / "images" / "train"),
            'val': str(dataset_path / "images" / "val"),
            'test': str(dataset_path / "images" / "test"),
            'nc': self.config.num_classes,
            'names': ['shrimp']
        }
        
        config_path = self.output_dir / "data.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        logger.info(f"Created data config at {config_path}")
        return data_config
    
    def prepare_dataset(self, dataset_path: Union[str, Path]) -> None:
        """Prepare dataset for training."""
        logger.info(f"Preparing dataset from {dataset_path}")
        
        # Load dataset
        loader = DatasetLoader(
            dataset_path=dataset_path,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers
        )
        loader.load_dataset()
        
        # Split dataset
        train_samples, val_samples, test_samples = loader.split_dataset(
            train_ratio=self.config.train_split,
            val_ratio=self.config.val_split,
            test_ratio=self.config.test_split
        )
        
        # Save splits
        splits = {
            'train': [str(s.image_path) for s in train_samples],
            'val': [str(s.image_path) for s in val_samples],
            'test': [str(s.image_path) for s in test_samples]
        }
        
        splits_path = self.output_dir / "dataset_splits.json"
        with open(splits_path, 'w') as f:
            import json
            json.dump(splits, f, indent=2)
        
        logger.info(f"Dataset prepared with {len(train_samples)} train, {len(val_samples)} val, {len(test_samples)} test samples")
        
        return train_samples, val_samples, test_samples
    
    def load_model(self) -> None:
        """Load or create model for training."""
        if self.config.pretrained and self.config.model_name:
            logger.info(f"Loading pretrained model: {self.config.model_name}")
            self.model = YOLO(self.config.model_name)
        else:
            logger.info("Creating new model")
            self.model = YOLO('yolov8n.yaml')
        
        # Configure model
        self.model.model.nc = self.config.num_classes
        self.model.model.names = ['shrimp']
        
        logger.info(f"Model loaded with {self.config.num_classes} classes")
    
    def train(
        self,
        dataset_path: Union[str, Path],
        resume: bool = False,
        resume_checkpoint: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            dataset_path: Path to dataset
            resume: Whether to resume training
            resume_checkpoint: Path to checkpoint to resume from
            
        Returns:
            Training results
        """
        logger.info("Starting training")
        
        # Prepare dataset
        train_samples, val_samples, test_samples = self.prepare_dataset(dataset_path)
        
        # Create data config
        data_config = self.create_data_config(dataset_path)
        
        # Load model
        if not self.model or resume:
            self.load_model()
        
        # Training arguments
        train_args = {
            'data': str(self.output_dir / "data.yaml"),
            'epochs': self.config.epochs,
            'batch': self.config.batch_size,
            'imgsz': self.config.img_size,
            'device': self.config.device,
            'workers': self.config.num_workers,
            'optimizer': self.config.optimizer,
            'lr0': self.config.learning_rate,
            'momentum': self.config.momentum,
            'weight_decay': self.config.weight_decay,
            'warmup_epochs': self.config.warmup_epochs,
            'label_smoothing': self.config.label_smoothing,
            'dropout': self.config.dropout_rate,
            'patience': self.config.patience if self.config.early_stopping else 0,
            'save_period': self.config.save_frequency,
            'project': str(self.output_dir),
            'name': 'shrimp_detection',
            'exist_ok': True,
            'verbose': True,
            'plots': True
        }
        
        # Resume training if requested
        if resume and resume_checkpoint:
            train_args['resume'] = resume_checkpoint
            logger.info(f"Resuming training from {resume_checkpoint}")
        
        try:
            # Start training
            results = self.model.train(**train_args)
            
            # Save best model
            self.best_model_path = self.output_dir / "shrimp_detection" / "weights" / "best.pt"
            
            # Evaluate on test set
            test_results = self.evaluate_test_set(test_samples)
            
            # Save training history
            self.save_training_history(results, test_results)
            
            logger.info("Training completed successfully")
            
            return {
                'best_model_path': str(self.best_model_path),
                'training_results': results,
                'test_results': test_results,
                'training_history': self.training_history
            }
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def evaluate_test_set(self, test_samples: List) -> Dict[str, Any]:
        """Evaluate model on test set."""
        if not self.model:
            raise ValueError("Model not loaded")
        
        logger.info("Evaluating on test set")
        
        # Create temporary test config
        test_config = {
            'test': [str(s.image_path) for s in test_samples],
            'nc': self.config.num_classes,
            'names': ['shrimp']
        }
        
        test_config_path = self.output_dir / "test_data.yaml"
        with open(test_config_path, 'w') as f:
            yaml.dump(test_config, f)
        
        # Evaluate
        results = self.model.val(
            data=str(test_config_path),
            batch=self.config.batch_size,
            imgsz=self.config.img_size,
            device=self.config.device
        )
        
        return results
    
    def save_training_history(self, results: Any, test_results: Dict[str, Any]) -> None:
        """Save training history and results."""
        history = {
            'config': self.config.__dict__,
            'results': {
                'metrics': results.results_dict,
                'test_metrics': test_results
            },
            'best_model_path': str(self.best_model_path) if self.best_model_path else None
        }
        
        history_path = self.output_dir / "training_history.json"
        with open(history_path, 'w') as f:
            import json
            json.dump(history, f, indent=2, default=str)
        
        logger.info(f"Training history saved to {history_path}")
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get model summary and statistics."""
        if not self.model:
            return {}
        
        # Get model info
        model_info = {
            'model_name': self.config.model_name,
            'num_parameters': sum(p.numel() for p in self.model.model.parameters()),
            'num_trainable_parameters': sum(p.numel() for p in self.model.model.parameters() if p.requires_grad),
            'input_size': self.config.img_size,
            'num_classes': self.config.num_classes,
            'device': self.config.device
        }
        
        return model_info
    
    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.config.wandb_enabled:
            try:
                import wandb
                wandb.finish()
            except ImportError:
                pass
        
        logger.info("Training cleanup completed")


class TrainingPipeline:
    """Complete training pipeline with validation and monitoring."""
    
    def __init__(self, config: Optional[TrainingConfig] = None):
        self.trainer = ShrimpModelTrainer(config)
        self.validator = None
    
    def run_training(
        self,
        dataset_path: Union[str, Path],
        validate_dataset: bool = True,
        resume: bool = False,
        resume_checkpoint: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run complete training pipeline.
        
        Args:
            dataset_path: Path to dataset
            validate_dataset: Whether to validate dataset before training
            resume: Whether to resume training
            resume_checkpoint: Path to checkpoint to resume from
            
        Returns:
            Training results
        """
        logger.info("Starting training pipeline")
        
        try:
            # Validate dataset if requested
            if validate_dataset:
                from dataset.dataset_validator import DatasetValidator
                validator = DatasetValidator()
                validation_result = validator.validate_dataset(dataset_path)
                
                if not validation_result.is_valid:
                    logger.warning(f"Dataset validation failed with {len(validation_result.errors)} errors")
                    for error in validation_result.errors:
                        logger.error(f"Validation error: {error}")
                
                logger.info(f"Dataset validation completed: {len(validation_result.warnings)} warnings")
            
            # Train model
            results = self.trainer.train(dataset_path, resume, resume_checkpoint)
            
            # Save pipeline results
            pipeline_results = {
                'training_results': results,
                'model_summary': self.trainer.get_model_summary(),
                'config': self.trainer.config.__dict__
            }
            
            results_path = self.trainer.output_dir / "pipeline_results.json"
            with open(results_path, 'w') as f:
                import json
                json.dump(pipeline_results, f, indent=2, default=str)
            
            logger.info("Training pipeline completed successfully")
            return pipeline_results
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            raise
        finally:
            self.trainer.cleanup()