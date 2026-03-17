#!/usr/bin/env python3
"""
Shrimp Larvae Detection Training Script using YOLOv8.

This script trains a YOLOv8 model for detecting shrimp larvae in tray images.
It includes automatic GPU detection, resume training support, early stopping,
and comprehensive logging of training metrics.
"""

import os
import sys
import yaml
import argparse
import logging
import torch
import time
from pathlib import Path
from typing import Dict, Any, Optional, Union
from datetime import datetime

# Import YOLOv8
try:
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
except ImportError as e:
    print(f"Error importing YOLOv8: {e}")
    print("Please install YOLOv8: pip install ultralytics")
    sys.exit(1)


class ShrimpDetectionTrainer:
    """
    Shrimp larvae detection model trainer using YOLOv8.
    
    Features:
    - Automatic GPU detection and configuration
    - Resume training support
    - Early stopping based on validation loss
    - Comprehensive training metrics logging
    - Configurable training parameters
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the trainer with configuration.
        
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = self._detect_device()
        self.model = None
        self.start_epoch = 0
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        # Setup directories
        self.setup_directories()
        
        # Setup logging
        self.setup_logging()
        
        # Load dataset configuration
        self.dataset_config = self.load_dataset_config()
        
        logger = logging.getLogger(__name__)
        logger.info(f"Initialized trainer with device: {self.device}")
        logger.info(f"Training configuration: {self.config}")
    
    def _detect_device(self) -> str:
        """Detect and configure the best available device for training."""
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            if device_count > 1:
                # Multi-GPU setup
                device = f"cuda:{torch.cuda.current_device()}"
                logger = logging.getLogger(__name__)
                logger.info(f"Detected {device_count} GPUs, using {device}")
            else:
                device = "cuda"
                logger = logging.getLogger(__name__)
                logger.info("Detected CUDA GPU, using GPU for training")
        else:
            device = "cpu"
            logger = logging.getLogger(__name__)
            logger.warning("CUDA not available, using CPU for training (slower)")
        
        return device
    
    def setup_directories(self) -> None:
        """Setup required directories for training outputs."""
        # Create output directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(self.config.get('output_dir', 'runs/train')) / f"shrimp_detection_{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.weights_dir = self.output_dir / "weights"
        self.weights_dir.mkdir(exist_ok=True)
        
        self.logs_dir = self.output_dir / "logs"
        self.logs_dir.mkdir(exist_ok=True)
        
        logger = logging.getLogger(__name__)
        logger.info(f"Training outputs will be saved to: {self.output_dir}")
    
    def setup_logging(self) -> None:
        """Setup comprehensive logging for training."""
        # Configure file logging
        log_file = self.logs_dir / "training.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        # Configure YOLOv8 logging
        LOGGER.setLevel(logging.INFO)
        
        logger = logging.getLogger(__name__)
        logger.info("Logging setup complete")
    
    def load_dataset_config(self) -> Dict[str, Any]:
        """Load and validate dataset configuration from YAML file."""
        dataset_config_path = Path(self.config['dataset_config'])
        
        if not dataset_config_path.exists():
            raise FileNotFoundError(f"Dataset configuration file not found: {dataset_config_path}")
        
        with open(dataset_config_path, 'r') as f:
            dataset_config = yaml.safe_load(f)
        
        # Validate required fields
        required_fields = ['path', 'train', 'val', 'names']
        for field in required_fields:
            if field not in dataset_config:
                raise ValueError(f"Missing required field '{field}' in dataset configuration")
        
        logger = logging.getLogger(__name__)
        logger.info(f"Loaded dataset configuration: {dataset_config_path}")
        logger.info(f"Dataset path: {dataset_config['path']}")
        logger.info(f"Train split: {dataset_config['train']}")
        logger.info(f"Validation split: {dataset_config['val']}")
        logger.info(f"Classes: {dataset_config['names']}")
        
        return dataset_config
    
    def load_model(self) -> None:
        """Load or initialize the YOLOv8 model."""
        model_path = self.config.get('model_path', 'yolov8n.pt')
        resume_path = self.config.get('resume_path', None)
        
        if resume_path and Path(resume_path).exists():
            # Resume training from checkpoint
            logger = logging.getLogger(__name__)
            logger.info(f"Resuming training from checkpoint: {resume_path}")
            self.model = YOLO(resume_path)
            self.start_epoch = self.model.epoch + 1 if hasattr(self.model, 'epoch') else 0
        else:
            # Load pre-trained model or create new one
            logger = logging.getLogger(__name__)
            logger.info(f"Loading model: {model_path}")
            self.model = YOLO(model_path)
        
        # Move model to appropriate device
        self.model.to(self.device)
        logger = logging.getLogger(__name__)
        logger.info(f"Model loaded and moved to device: {self.device}")
    
    def train(self) -> Dict[str, Any]:
        """
        Start the training process.
        
        Returns:
            Training results and metrics
        """
        logger = logging.getLogger(__name__)
        logger.info("Starting training process...")
        
        # Prepare training arguments
        train_args = self._prepare_training_args()
        
        try:
            # Start training
            logger.info("Training arguments prepared, starting training...")
            results = self.model.train(**train_args)
            
            # Save final results
            final_results = self._process_training_results(results)
            
            logger.info("Training completed successfully!")
            return final_results
            
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            raise
    
    def _prepare_training_args(self) -> Dict[str, Any]:
        """Prepare training arguments for YOLOv8."""
        # Basic training arguments
        train_args = {
            'data': str(Path(self.config['dataset_config']).absolute()),
            'epochs': self.config['epochs'],
            'batch': self.config['batch_size'],
            'imgsz': self.config['image_size'],
            'device': self.device,
            'workers': self.config.get('num_workers', 4),
            'optimizer': self.config.get('optimizer', 'AdamW'),
            'lr0': self.config.get('learning_rate', 0.001),
            'momentum': self.config.get('momentum', 0.937),
            'weight_decay': self.config.get('weight_decay', 0.05),
            'warmup_epochs': self.config.get('warmup_epochs', 3),
            'warmup_momentum': self.config.get('warmup_momentum', 0.8),
            'warmup_bias_lr': self.config.get('warmup_bias_lr', 0.1),
            'box': self.config.get('box_loss_weight', 7.5),
            'cls': self.config.get('cls_loss_weight', 0.5),
            'dfl': self.config.get('dfl_loss_weight', 1.5),
            'label_smoothing': self.config.get('label_smoothing', 0.0),
            'close_mosaic': self.config.get('close_mosaic', 10),
            'save_period': self.config.get('save_period', 1),
            'val': True,
            'plots': True,
            'verbose': True,
            'project': str(self.output_dir.parent),
            'name': self.output_dir.name,
            'exist_ok': True
        }
        
        # Add resume argument if resuming
        if self.config.get('resume_path') and Path(self.config['resume_path']).exists():
            train_args['resume'] = True
        
        # Add early stopping if enabled
        if self.config.get('early_stopping', True):
            train_args['patience'] = self.config.get('patience', 10)
        
        logger = logging.getLogger(__name__)
        logger.info("Training arguments prepared")
        return train_args
    
    def _process_training_results(self, results) -> Dict[str, Any]:
        """Process and save training results."""
        logger = logging.getLogger(__name__)
        logger.info("Processing training results...")
        
        # Get model paths
        best_model_path = self.weights_dir / "best.pt"
        last_model_path = self.weights_dir / "last.pt"
        
        # Copy model weights to our organized structure
        if hasattr(self.model, 'best') and self.model.best.exists():
            import shutil
            shutil.copy(self.model.best, best_model_path)
            logger.info(f"Best model saved to: {best_model_path}")
        
        if hasattr(self.model, 'last') and self.model.last.exists():
            import shutil
            shutil.copy(self.model.last, last_model_path)
            logger.info(f"Last model saved to: {last_model_path}")
        
        # Extract metrics
        metrics = self._extract_training_metrics(results)
        
        # Save metrics to file
        metrics_file = self.logs_dir / "training_metrics.json"
        import json
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        logger.info(f"Training metrics saved to: {metrics_file}")
        
        # Create training summary
        summary = {
            'training_completed': True,
            'output_directory': str(self.output_dir),
            'best_model_path': str(best_model_path),
            'last_model_path': str(last_model_path),
            'final_metrics': metrics,
            'training_config': self.config,
            'dataset_config': self.dataset_config
        }
        
        # Save summary
        summary_file = self.output_dir / "training_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info(f"Training summary saved to: {summary_file}")
        
        return summary
    
    def _extract_training_metrics(self, results) -> Dict[str, Any]:
        """Extract and organize training metrics."""
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
        else:
            # Fallback if results_dict is not available
            metrics = {}
        
        # Add additional metrics if available
        if hasattr(results, 'fitness'):
            metrics['fitness'] = float(results.fitness)
        
        # Format metrics for logging
        formatted_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                formatted_metrics[key] = round(float(value), 4)
            else:
                formatted_metrics[key] = value
        
        logger = logging.getLogger(__name__)
        logger.info("Training metrics extracted and formatted")
        return formatted_metrics


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train YOLOv8 model for shrimp larvae detection')
    
    # Required arguments
    parser.add_argument('--dataset-config', type=str, required=True,
                       help='Path to dataset configuration YAML file')
    parser.add_argument('--model-path', type=str, default='yolov8n.pt',
                       help='Path to YOLOv8 model weights (default: yolov8n.pt)')
    parser.add_argument('--resume-path', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    
    # Training parameters
    parser.add_argument('--image-size', type=int, default=1280,
                       help='Input image size (default: 1280)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs (default: 100)')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Training batch size (default: 16)')
    parser.add_argument('--optimizer', type=str, default='AdamW',
                       help='Optimizer type (default: AdamW)')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Initial learning rate (default: 0.001)')
    parser.add_argument('--output-dir', type=str, default='runs/train',
                       help='Output directory for training results (default: runs/train)')
    
    # Advanced options
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers (default: 4)')
    parser.add_argument('--early-stopping', action='store_true', default=True,
                       help='Enable early stopping (default: True)')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience (default: 10)')
    parser.add_argument('--save-period', type=int, default=1,
                       help='Save model every N epochs (default: 1)')
    parser.add_argument('--warmup-epochs', type=int, default=3,
                       help='Number of warmup epochs (default: 3)')
    parser.add_argument('--label-smoothing', type=float, default=0.0,
                       help='Label smoothing factor (default: 0.0)')
    
    # Resume training
    parser.add_argument('--resume', action='store_true', default=False,
                       help='Resume training from latest checkpoint')
    
    return parser.parse_args()


def main():
    """Main training function."""
    # Parse arguments
    args = parse_arguments()
    
    # Create training configuration
    config = {
        'dataset_config': args.dataset_config,
        'model_path': args.model_path,
        'resume_path': args.resume_path,
        'image_size': args.image_size,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'optimizer': args.optimizer,
        'learning_rate': args.learning_rate,
        'output_dir': args.output_dir,
        'num_workers': args.num_workers,
        'early_stopping': args.early_stopping,
        'patience': args.patience,
        'save_period': args.save_period,
        'warmup_epochs': args.warmup_epochs,
        'label_smoothing': args.label_smoothing
    }
    
    # Log configuration
    logger = logging.getLogger(__name__)
    logger.info("Shrimp Larvae Detection Training Started")
    logger.info(f"Configuration: {config}")
    
    try:
        # Initialize trainer
        trainer = ShrimpDetectionTrainer(config)
        
        # Load model
        trainer.load_model()
        
        # Start training
        results = trainer.train()
        
        # Print final results
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        logger.info(f"Output directory: {results['output_directory']}")
        logger.info(f"Best model: {results['best_model_path']}")
        logger.info(f"Last model: {results['last_model_path']}")
        
        if 'final_metrics' in results:
            logger.info("Final Metrics:")
            for key, value in results['final_metrics'].items():
                logger.info(f"  {key}: {value}")
        
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()