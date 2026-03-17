#!/usr/bin/env python3
"""
Shrimp Detection Model Trainer Module.

This module provides a simplified trainer for shrimp detection models
that can be used by the training pipeline.
"""

import os
import sys
import yaml
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, Union
from datetime import datetime

# Import required modules
try:
    from ultralytics import YOLO
except ImportError as e:
    raise ImportError(
        "Ultralytics YOLOv8 is required for model training. "
        "Install it with: pip install ultralytics"
    )

from core.logging import get_logger

logger = get_logger(__name__)


class ShrimpDetectionTrainer:
    """
    Simplified trainer for shrimp detection models.
    
    This is a lightweight version of the full training script,
    designed for integration with the training pipeline.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the trainer with configuration.
        
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.model = None
        self.device = self._detect_device()
        
        # Setup directories
        self.output_dir = Path(self.config.get('output_dir', 'runs/train'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"ShrimpDetectionTrainer initialized with device: {self.device}")
        logger.info(f"Training configuration: {self.config}")
    
    def _detect_device(self) -> str:
        """Detect and configure the best available device for training."""
        if self.config.get('device', 'auto') == 'auto':
            if hasattr(torch, 'cuda') and torch.cuda.is_available():
                device = "cuda"
                logger.info("CUDA GPU detected, using GPU for training")
            else:
                device = "cpu"
                logger.warning("CUDA not available, using CPU for training (slower)")
        else:
            device = self.config.get('device', 'cpu')
        
        return device
    
    def load_model(self) -> bool:
        """
        Load the model for training.
        
        Returns:
            True if model loaded successfully, False otherwise.
        """
        try:
            model_path = self.config.get('model_path', 'yolov8n.pt')
            logger.info(f"Loading model from {model_path}")
            self.model = YOLO(model_path)
            
            # Configure model
            self.model.conf = self.config.get('confidence_threshold', 0.5)
            self.model.iou = self.config.get('iou_threshold', 0.5)
            
            # Move model to device
            if self.device == 'cuda':
                self.model.to('cuda')
                logger.info("Model moved to CUDA device")
            else:
                self.model.to('cpu')
                logger.info("Model using CPU device")
            
            logger.info("Model loaded successfully for training")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def train(self) -> Dict[str, Any]:
        """
        Start the training process.
        
        Returns:
            Training results and metadata
        """
        logger.info("Starting training process...")
        start_time = time.time()
        
        try:
            # Prepare training arguments
            train_args = self._prepare_training_args()
            
            # Start training
            logger.info("Training arguments prepared, starting training...")
            results = self.model.train(**train_args)
            
            # Process results
            training_time = time.time() - start_time
            final_results = self._process_training_results(results, training_time)
            
            logger.info("Training completed successfully!")
            return final_results
            
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            raise
    
    def _prepare_training_args(self) -> Dict[str, Any]:
        """Prepare training arguments for YOLOv8."""
        train_args = {
            'data': self.config['dataset_config'],
            'epochs': self.config['epochs'],
            'batch': self.config['batch_size'],
            'imgsz': self.config['image_size'],
            'device': self.device,
            'optimizer': self.config.get('optimizer', 'AdamW'),
            'lr0': self.config.get('learning_rate', 0.001),
            'warmup_epochs': self.config.get('warmup_epochs', 3),
            'label_smoothing': self.config.get('label_smoothing', 0.0),
            'save_period': self.config.get('save_period', 1),
            'val': True,
            'plots': True,
            'verbose': True,
            'project': str(self.output_dir.parent),
            'name': self.output_dir.name,
            'exist_ok': True
        }
        
        # Add early stopping if enabled
        if self.config.get('early_stopping', True):
            train_args['patience'] = self.config.get('patience', 10)
        
        logger.info("Training arguments prepared")
        return train_args
    
    def _process_training_results(self, results, training_time: float) -> Dict[str, Any]:
        """Process and save training results."""
        logger.info("Processing training results...")
        
        # Get model paths
        best_model_path = self.output_dir / "weights" / "best.pt"
        last_model_path = self.output_dir / "weights" / "last.pt"
        
        # Extract metrics
        metrics = self._extract_training_metrics(results)
        
        # Create training summary
        summary = {
            'training_completed': True,
            'output_directory': str(self.output_dir),
            'best_model_path': str(best_model_path),
            'last_model_path': str(last_model_path),
            'training_time': training_time,
            'final_metrics': metrics,
            'training_config': self.config
        }
        
        logger.info(f"Training completed in {training_time:.2f} seconds")
        logger.info(f"Best model saved to: {best_model_path}")
        logger.info(f"Last model saved to: {last_model_path}")
        
        return summary
    
    def _extract_training_metrics(self, results) -> Dict[str, Any]:
        """Extract and organize training metrics."""
        metrics = {}
        
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
        elif hasattr(results, 'box'):
            metrics['box_loss'] = float(results.box)
        elif hasattr(results, 'fitness'):
            metrics['fitness'] = float(results.fitness)
        
        # Format metrics for logging
        formatted_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                formatted_metrics[key] = round(float(value), 4)
            else:
                formatted_metrics[key] = value
        
        logger.info("Training metrics extracted and formatted")
        return formatted_metrics


def train_shrimp_model(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convenience function for quick model training.
    
    Args:
        config: Training configuration
        
    Returns:
        Dictionary containing training results
    """
    trainer = ShrimpDetectionTrainer(config)
    
    try:
        if not trainer.load_model():
            raise RuntimeError("Failed to load model for training")
        
        results = trainer.train()
        return results
        
    finally:
        # Cleanup
        if hasattr(trainer, 'model') and trainer.model is not None:
            del trainer.model
            trainer.model = None
            if hasattr(torch, 'cuda'):
                torch.cuda.empty_cache()