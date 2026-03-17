"""
Model loading utilities for the shrimp counting system.

This module provides functionality to load, manage, and cache trained models
for efficient inference and deployment.
"""

import os
import json
import torch
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple
from dataclasses import dataclass
from collections import OrderedDict
import time

from core.logging import get_logger
from core.config import config
from core.constants import JobStatus, DetectionStatus

logger = get_logger(__name__)


@dataclass
class ModelInfo:
    """Information about a loaded model."""
    model_path: str
    model_name: str
    model_version: str
    device: str
    loaded_at: float
    inference_count: int = 0
    last_used: float = 0.0
    model_size_mb: float = 0.0
    parameters_count: int = 0
    trainable_parameters: int = 0


class ModelCache:
    """Cache for managing loaded models with LRU eviction."""
    
    def __init__(self, max_size: int = 5, ttl_hours: float = 24.0):
        """
        Initialize model cache.
        
        Args:
            max_size: Maximum number of models to cache
            ttl_hours: Time to live for cached models in hours
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_hours * 3600
        self.cache: OrderedDict[str, Any] = OrderedDict()
        self.model_info: Dict[str, ModelInfo] = {}
        
        logger.info(f"Initialized model cache with max_size={max_size}, ttl={ttl_hours}h")
    
    def get(self, model_key: str) -> Optional[Any]:
        """Get model from cache."""
        current_time = time.time()
        
        # Check if model exists and is not expired
        if model_key in self.cache:
            model_info = self.model_info[model_key]
            
            # Check TTL
            if current_time - model_info.loaded_at > self.ttl_seconds:
                logger.info(f"Model {model_key} expired, removing from cache")
                self._remove(model_key)
                return None
            
            # Update last used time
            model_info.last_used = current_time
            self.cache.move_to_end(model_key)
            
            return self.cache[model_key]
        
        return None
    
    def put(self, model_key: str, model: Any, model_info: ModelInfo) -> None:
        """Add model to cache."""
        # Evict oldest if at capacity
        if len(self.cache) >= self.max_size:
            self._evict_lru()
        
        # Add to cache
        self.cache[model_key] = model
        self.model_info[model_key] = model_info
        
        # Move to end (most recently used)
        self.cache.move_to_end(model_key)
        
        logger.info(f"Added model {model_key} to cache")
    
    def _remove(self, model_key: str) -> None:
        """Remove model from cache."""
        if model_key in self.cache:
            del self.cache[model_key]
            del self.model_info[model_key]
            logger.info(f"Removed model {model_key} from cache")
    
    def _evict_lru(self) -> None:
        """Evict least recently used model."""
        if self.cache:
            lru_key = next(iter(self.cache))
            self._remove(lru_key)
            logger.info(f"Evicted LRU model: {lru_key}")
    
    def cleanup_expired(self) -> None:
        """Remove all expired models from cache."""
        current_time = time.time()
        expired_keys = []
        
        for model_key, model_info in self.model_info.items():
            if current_time - model_info.loaded_at > self.ttl_seconds:
                expired_keys.append(model_key)
        
        for key in expired_keys:
            self._remove(key)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            'cache_size': len(self.cache),
            'max_size': self.max_size,
            'ttl_hours': self.ttl_seconds / 3600,
            'models': list(self.model_info.keys()),
            'model_details': {k: {
                'model_name': v.model_name,
                'device': v.device,
                'loaded_at': v.loaded_at,
                'inference_count': v.inference_count,
                'last_used': v.last_used,
                'model_size_mb': v.model_size_mb
            } for k, v in self.model_info.items()}
        }
    
    def clear(self) -> None:
        """Clear all models from cache."""
        self.cache.clear()
        self.model_info.clear()
        logger.info("Cleared all models from cache")


class ModelLoader:
    """Loader for managing model loading and caching."""
    
    def __init__(self, cache_size: int = 5, cache_ttl_hours: float = 24.0):
        """
        Initialize model loader.
        
        Args:
            cache_size: Maximum number of models to cache
            cache_ttl_hours: Time to live for cached models in hours
        """
        self.cache = ModelCache(cache_size, cache_ttl_hours)
        self.model_registry: Dict[str, str] = {}  # model_name -> model_path
        
        # Setup directories
        self.models_dir = Path(config.storage.results_dir) / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized model loader with cache_size={cache_size}")
    
    def register_model(self, model_name: str, model_path: Union[str, Path]) -> None:
        """
        Register a model for loading.
        
        Args:
            model_name: Name to identify the model
            model_path: Path to the model file
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model_registry[model_name] = str(model_path)
        logger.info(f"Registered model {model_name} at {model_path}")
    
    def load_model(
        self,
        model_name: str,
        device: Optional[str] = None,
        force_reload: bool = False
    ) -> Any:
        """
        Load a model by name.
        
        Args:
            model_name: Name of the model to load
            device: Device to load model on (cuda/cpu)
            force_reload: Whether to force reloading from disk
            
        Returns:
            Loaded model
        """
        device = device or config.model.device
        
        # Create model key
        model_key = f"{model_name}_{device}"
        
        # Check cache first
        if not force_reload:
            cached_model = self.cache.get(model_key)
            if cached_model is not None:
                self.cache.model_info[model_key].inference_count += 1
                logger.info(f"Loaded model {model_name} from cache")
                return cached_model
        
        # Load from disk
        if model_name not in self.model_registry:
            raise ValueError(f"Model {model_name} not registered")
        
        model_path = self.model_registry[model_name]
        logger.info(f"Loading model {model_name} from {model_path} on {device}")
        
        try:
            # Load model using ultralytics
            from ultralytics import YOLO
            model = YOLO(model_path)
            
            # Configure model
            model.device = device
            model.conf = config.model.confidence_threshold
            model.iou = config.model.iou_threshold
            
            # Get model info
            model_info = self._get_model_info(model, model_name, model_path, device)
            
            # Cache model
            self.cache.put(model_key, model, model_info)
            
            logger.info(f"Successfully loaded model {model_name}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
    
    def _get_model_info(
        self,
        model: Any,
        model_name: str,
        model_path: Union[str, Path],
        device: str
    ) -> ModelInfo:
        """Get information about a loaded model."""
        model_path = Path(model_path)
        
        # Get file size
        model_size_mb = model_path.stat().st_size / (1024 * 1024)
        
        # Get parameter counts
        total_params = sum(p.numel() for p in model.model.parameters())
        trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
        
        # Get version info
        model_version = getattr(model, 'version', 'unknown')
        
        return ModelInfo(
            model_path=str(model_path),
            model_name=model_name,
            model_version=model_version,
            device=device,
            loaded_at=time.time(),
            model_size_mb=model_size_mb,
            parameters_count=total_params,
            trainable_parameters=trainable_params
        )
    
    def list_available_models(self) -> List[Dict[str, Any]]:
        """List all available models."""
        models = []
        
        for model_name, model_path in self.model_registry.items():
            model_path = Path(model_path)
            if model_path.exists():
                model_info = {
                    'name': model_name,
                    'path': str(model_path),
                    'size_mb': model_path.stat().st_size / (1024 * 1024),
                    'exists': True
                }
            else:
                model_info = {
                    'name': model_name,
                    'path': str(model_path),
                    'size_mb': 0,
                    'exists': False
                }
            models.append(model_info)
        
        return models
    
    def get_model_info(self, model_name: str) -> Optional[ModelInfo]:
        """Get information about a specific model."""
        # Check cache first
        for model_key, info in self.cache.model_info.items():
            if info.model_name == model_name:
                return info
        
        # Check registry
        if model_name in self.model_registry:
            model_path = self.model_registry[model_name]
            try:
                from ultralytics import YOLO
                model = YOLO(model_path)
                return self._get_model_info(model, model_name, model_path, config.model.device)
            except Exception as e:
                logger.error(f"Failed to get info for model {model_name}: {e}")
        
        return None
    
    def save_model_info(self, model_name: str, output_path: Optional[Union[str, Path]] = None) -> None:
        """Save model information to file."""
        model_info = self.get_model_info(model_name)
        if model_info is None:
            raise ValueError(f"Model {model_name} not found")
        
        if output_path is None:
            output_path = self.models_dir / f"{model_name}_info.json"
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to dict
        info_dict = {
            'model_name': model_info.model_name,
            'model_path': model_info.model_path,
            'model_version': model_info.model_version,
            'device': model_info.device,
            'loaded_at': model_info.loaded_at,
            'inference_count': model_info.inference_count,
            'last_used': model_info.last_used,
            'model_size_mb': model_info.model_size_mb,
            'parameters_count': model_info.parameters_count,
            'trainable_parameters': model_info.trainable_parameters,
            'timestamp': time.time()
        }
        
        # Save to file
        with open(output_path, 'w') as f:
            json.dump(info_dict, f, indent=2)
        
        logger.info(f"Model info saved to {output_path}")
    
    def cleanup(self) -> None:
        """Cleanup resources."""
        self.cache.clear()
        logger.info("Model loader cleanup completed")


class ModelManager:
    """High-level model manager for the shrimp counting system."""
    
    def __init__(self):
        self.loader = ModelLoader()
        self.active_models: Dict[str, Any] = {}
        
        # Auto-register default models
        self._register_default_models()
    
    def _register_default_models(self) -> None:
        """Register default models."""
        # Register YOLOv8 models
        default_models = {
            'yolov8n': config.model.yolov8_model_path,
            'yolov8s': 'yolov8s.pt',
            'yolov8m': 'yolov8m.pt',
            'yolov8l': 'yolov8l.pt',
            'yolov8x': 'yolov8x.pt'
        }
        
        for name, path in default_models.items():
            try:
                self.loader.register_model(name, path)
            except Exception as e:
                logger.warning(f"Failed to register default model {name}: {e}")
    
    def load_shrimp_model(
        self,
        model_name: str = 'yolov8n',
        device: Optional[str] = None,
        force_reload: bool = False
    ) -> Any:
        """
        Load shrimp detection model.
        
        Args:
            model_name: Name of the model to load
            device: Device to load model on
            force_reload: Whether to force reloading
            
        Returns:
            Loaded model
        """
        model_key = f"{model_name}_{device or config.model.device}"
        
        # Check if already loaded
        if model_key in self.active_models and not force_reload:
            logger.info(f"Using already loaded model: {model_key}")
            return self.active_models[model_key]
        
        # Load model
        model = self.loader.load_model(model_name, device, force_reload)
        self.active_models[model_key] = model
        
        logger.info(f"Loaded shrimp model: {model_key}")
        return model
    
    def unload_model(self, model_key: str) -> None:
        """Unload a specific model."""
        if model_key in self.active_models:
            del self.active_models[model_key]
            logger.info(f"Unloaded model: {model_key}")
    
    def unload_all_models(self) -> None:
        """Unload all active models."""
        self.active_models.clear()
        self.loader.cache.clear()
        logger.info("Unloaded all models")
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics about loaded models."""
        return {
            'active_models': list(self.active_models.keys()),
            'cache_stats': self.loader.cache.get_stats(),
            'available_models': self.loader.list_available_models()
        }
    
    def optimize_models(self) -> None:
        """Optimize loaded models for inference."""
        for model_key, model in self.active_models.items():
            try:
                # Enable half precision if supported
                if config.model.device != 'cpu':
                    model.model.half()
                    logger.info(f"Enabled half precision for model: {model_key}")
                
                # Set inference mode
                model.model.eval()
                
            except Exception as e:
                logger.warning(f"Failed to optimize model {model_key}: {e}")
    
    def cleanup(self) -> None:
        """Cleanup all resources."""
        self.unload_all_models()
        self.loader.cleanup()
        logger.info("Model manager cleanup completed")


# Global model manager instance
model_manager = ModelManager()