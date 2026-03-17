#!/usr/bin/env python3
"""
Versioned Model Loader for Shrimp Detection Models.

This module provides intelligent model loading capabilities with version control,
automatic fallback mechanisms, and comprehensive logging for shrimp detection models.
"""

import logging
import os
import time
from pathlib import Path
from typing import Optional, Dict, Any, Union, Callable, List
from datetime import datetime, timezone

import torch
import numpy as np

from core.logging import get_logger
from .model_registry import ModelRegistry, ModelRegistryDB

logger = get_logger(__name__)


class VersionedModelLoader:
    """
    Intelligent model loader with version control and fallback mechanisms.
    
    Features:
    - Load specific model versions by version string or latest active
    - Automatic fallback to previous working versions
    - Model validation and integrity checking
    - Performance monitoring and logging
    - Backward compatibility support
    - Graceful error handling and recovery
    """
    
    def __init__(self, registry: ModelRegistry, default_device: str = 'cpu'):
        """
        Initialize the versioned model loader.
        
        Args:
            registry: Model registry instance for version management
            default_device: Default device for model loading ('cpu', 'cuda', 'auto')
        """
        self.registry = registry
        self.default_device = default_device
        self.loaded_models = {}  # Cache for loaded models
        self.load_history = []   # History of model loads
        
        logger.info(f"Versioned model loader initialized with device: {default_device}")
    
    def load_model(self, model_version: Optional[str] = None, 
                   model_type: str = "shrimp_detection",
                   force_reload: bool = False,
                   fallback_strategy: str = "latest_active") -> Optional[Any]:
        """
        Load a shrimp detection model with version control and fallback.
        
        Args:
            model_version: Specific version to load (None for latest active)
            model_type: Type of model to load
            force_reload: Force reload even if already cached
            fallback_strategy: Strategy for fallback ("latest_active", "previous_version", "oldest_working")
            
        Returns:
            Loaded model instance or None if loading failed
        """
        start_time = time.time()
        load_info = {
            'model_version': model_version,
            'model_type': model_type,
            'timestamp': datetime.now(timezone.utc),
            'success': False,
            'error': None,
            'fallback_used': False,
            'load_time': 0.0
        }
        
        try:
            # Determine which model version to load
            target_version = self._determine_target_version(model_version, model_type, fallback_strategy)
            if not target_version:
                load_info['error'] = "No suitable model version found"
                logger.error(load_info['error'])
                self._log_load_attempt(load_info)
                return None
            
            # Check cache first (unless force reload)
            if not force_reload and target_version in self.loaded_models:
                logger.info(f"Using cached model: {target_version}")
                load_info['success'] = True
                load_info['load_time'] = time.time() - start_time
                self._log_load_attempt(load_info)
                return self.loaded_models[target_version]
            
            # Load model from file
            model = self._load_model_from_file(target_version, model_type)
            if model is None:
                load_info['error'] = f"Failed to load model from file: {target_version}"
                logger.error(load_info['error'])
                self._log_load_attempt(load_info)
                return None
            
            # Validate model integrity
            if not self._validate_model_integrity(target_version):
                load_info['error'] = f"Model integrity check failed: {target_version}"
                logger.error(load_info['error'])
                self._log_load_attempt(load_info)
                return None
            
            # Cache the loaded model
            self.loaded_models[target_version] = model
            
            # Update load info
            load_info['success'] = True
            load_info['load_time'] = time.time() - start_time
            load_info['model_version'] = target_version
            
            # Log successful load
            self._log_load_attempt(load_info)
            logger.info(f"Model loaded successfully: {target_version} in {load_info['load_time']:.3f}s")
            
            return model
            
        except Exception as e:
            load_info['error'] = str(e)
            load_info['load_time'] = time.time() - start_time
            self._log_load_attempt(load_info)
            logger.error(f"Model loading failed: {e}")
            return None
    
    def load_latest_model(self, model_type: str = "shrimp_detection") -> Optional[Any]:
        """Load the latest active model of specified type."""
        return self.load_model(model_version=None, model_type=model_type)
    
    def load_specific_version(self, model_version: str, model_type: str = "shrimp_detection") -> Optional[Any]:
        """Load a specific model version."""
        return self.load_model(model_version=model_version, model_type=model_type)
    
    def get_loaded_model_info(self, model_version: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get information about currently loaded model."""
        if model_version is None:
            # Return info for latest loaded model
            if self.load_history:
                latest_load = self.load_history[-1]
                if latest_load['success']:
                    return self.registry.get_model_by_version(latest_load['model_version'])
            return None
        else:
            # Return info for specific version
            return self.registry.get_model_by_version(model_version)
    
    def get_model_versions(self, model_type: str = "shrimp_detection") -> List[Dict[str, Any]]:
        """Get all available model versions for specified type."""
        return self.registry.get_all_models(model_type)
    
    def get_active_model_version(self, model_type: str = "shrimp_detection") -> Optional[str]:
        """Get the currently active model version."""
        active_models = self.registry.get_active_models()
        for model in active_models:
            if model['model_type'] == model_type:
                return model['model_version']
        return None
    
    def switch_model(self, model_version: str, model_type: str = "shrimp_detection") -> bool:
        """
        Switch to a different model version with validation.
        
        Args:
            model_version: Version to switch to
            model_type: Type of model
            
        Returns:
            True if switch successful, False otherwise
        """
        logger.info(f"Switching model to version: {model_version}")
        
        # Load the new model first to validate it works
        new_model = self.load_model(model_version, model_type, force_reload=True)
        if new_model is None:
            logger.error(f"Failed to load new model version: {model_version}")
            return False
        
        # Set the new model as active in registry
        if not self.registry.set_model_active(model_version):
            logger.error(f"Failed to set model as active: {model_version}")
            return False
        
        logger.info(f"Model switch successful: {model_version}")
        return True
    
    def rollback_model(self, target_version: Optional[str] = None, reason: str = "") -> bool:
        """
        Rollback to a previous model version.
        
        Args:
            target_version: Specific version to rollback to (None for previous active)
            reason: Reason for rollback
            
        Returns:
            True if rollback successful, False otherwise
        """
        logger.info(f"Rolling back model. Target: {target_version}, Reason: {reason}")
        
        # Get current active model
        current_active = self.registry.get_latest_model()
        if not current_active:
            logger.error("No active model found for rollback")
            return False
        
        if target_version is None:
            # Find previous working version
            all_models = self.registry.get_all_models(current_active['model_type'])
            previous_models = [m for m in all_models 
                             if m['model_version'] != current_active['model_version'] 
                             and m['deployment_status'] in ['active', 'inactive']]
            if not previous_models:
                logger.error("No previous model versions found for rollback")
                return False
            target_version = previous_models[0]['model_version']
        
        # Perform rollback
        if not self.registry.rollback_model(target_version, reason):
            logger.error(f"Failed to rollback model to version: {target_version}")
            return False
        
        # Load the rolled back model
        rolled_back_model = self.load_model(target_version, current_active['model_type'], force_reload=True)
        if rolled_back_model is None:
            logger.error(f"Failed to load rolled back model: {target_version}")
            return False
        
        logger.info(f"Model rollback successful: {target_version}")
        return True
    
    def validate_model(self, model_version: str) -> Dict[str, Any]:
        """
        Validate a model version without loading it.
        
        Args:
            model_version: Version to validate
            
        Returns:
            Validation result with status and details
        """
        validation_result = {
            'model_version': model_version,
            'file_exists': False,
            'file_integrity': False,
            'registry_entry': False,
            'loadable': False,
            'performance_metrics': {},
            'validation_time': None
        }
        
        start_time = time.time()
        
        try:
            # Check registry entry
            model_info = self.registry.get_model_by_version(model_version)
            if model_info:
                validation_result['registry_entry'] = True
                validation_result['performance_metrics'] = model_info.get('performance_metrics', {})
            else:
                logger.warning(f"No registry entry found for model: {model_version}")
                return validation_result
            
            # Check file exists
            model_path = Path(model_info['model_path'])
            validation_result['file_exists'] = model_path.exists()
            if not validation_result['file_exists']:
                logger.warning(f"Model file not found: {model_path}")
                return validation_result
            
            # Check file integrity
            validation_result['file_integrity'] = self.registry.validate_model_integrity(model_version)
            
            # Try to load model (without caching)
            try:
                test_model = self._load_model_from_file(model_version, model_type, validate_only=True)
                validation_result['loadable'] = test_model is not None
            except Exception as e:
                logger.warning(f"Model load validation failed: {e}")
                validation_result['loadable'] = False
            
            validation_result['validation_time'] = time.time() - start_time
            
            logger.info(f"Model validation completed: {model_version}, "
                       f"Integrity: {validation_result['file_integrity']}, "
                       f"Loadable: {validation_result['loadable']}")
            
            return validation_result
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            validation_result['validation_time'] = time.time() - start_time
            return validation_result
    
    def get_load_history(self) -> List[Dict[str, Any]]:
        """Get history of model loading attempts."""
        return self.load_history.copy()
    
    def clear_cache(self):
        """Clear loaded model cache."""
        self.loaded_models.clear()
        logger.info("Model cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about cached models."""
        return {
            'cached_models': list(self.loaded_models.keys()),
            'cache_size': len(self.loaded_models),
            'load_history_count': len(self.load_history)
        }
    
    def _determine_target_version(self, model_version: Optional[str], model_type: str, 
                                fallback_strategy: str) -> Optional[str]:
        """Determine which model version to load based on strategy."""
        if model_version:
            # Specific version requested
            model_info = self.registry.get_model_by_version(model_version)
            if model_info and model_info['deployment_status'] != 'deleted':
                return model_version
            else:
                logger.warning(f"Requested model version not found or deleted: {model_version}")
        
        # Get latest active model
        latest_active = self.registry.get_latest_model(model_type)
        if latest_active:
            return latest_active['model_version']
        
        # Try fallback strategies
        if fallback_strategy == "latest_active":
            # Already tried, no active models
            pass
        elif fallback_strategy == "previous_version":
            # Get all models and find the most recent non-active one
            all_models = self.registry.get_all_models(model_type)
            non_active = [m for m in all_models if not m['is_active'] and m['deployment_status'] != 'deleted']
            if non_active:
                return non_active[0]['model_version']
        elif fallback_strategy == "oldest_working":
            # Get oldest working model
            all_models = self.registry.get_all_models(model_type)
            working_models = [m for m in all_models if m['deployment_status'] in ['active', 'inactive'] and m['deployment_status'] != 'deleted']
            if working_models:
                return working_models[-1]['model_version']
        
        logger.error(f"No suitable model version found for type: {model_type}")
        return None
    
    def _load_model_from_file(self, model_version: str, model_type: str, validate_only: bool = False) -> Optional[Any]:
        """Load model from file with device handling and PyTorch security considerations."""
        model_info = self.registry.get_model_by_version(model_version)
        if not model_info:
            logger.error(f"Model info not found for version: {model_version}")
            return None
        
        model_path = Path(model_info['model_path'])
        if not model_path.exists():
            logger.error(f"Model file not found: {model_path}")
            return None
        
        try:
            # Determine device
            device = self._get_device_for_model(model_info)
            
            # Load model with PyTorch security considerations
            try:
                # Try loading with weights_only=True first for security
                model = torch.load(model_path, map_location=device, weights_only=True)
                logger.info(f"Model loaded successfully from {model_path} with weights_only=True")
            except Exception as e:
                logger.warning(f"Failed to load model with weights_only=True: {e}")
                logger.info("Falling back to weights_only=False (less secure)")
                # Fall back to weights_only=False for compatibility
                model = torch.load(model_path, map_location=device, weights_only=False)
                logger.info(f"Model loaded successfully from {model_path} with weights_only=False")
            
            if validate_only:
                # For validation, just check if file can be loaded
                return model  # Return temporarily for validation
            
            # Set model to evaluation mode
            model.eval()
            
            logger.info(f"Model loaded from: {model_path}, device: {device}")
            return model
                
        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {e}")
            return None
    
    def _validate_model_integrity(self, model_version: str) -> bool:
        """Validate model file integrity."""
        return self.registry.validate_model_integrity(model_version)
    
    def _get_device_for_model(self, model_info: Dict[str, Any]) -> str:
        """Determine appropriate device for model based on system capabilities."""
        if self.default_device == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            else:
                return 'cpu'
        elif self.default_device == 'cuda' and torch.cuda.is_available():
            return 'cuda'
        else:
            return 'cpu'
    
    def _log_load_attempt(self, load_info: Dict[str, Any]):
        """Log model loading attempt."""
        self.load_history.append(load_info.copy())
        
        # Keep only last 100 entries
        if len(self.load_history) > 100:
            self.load_history.pop(0)
        
        # Log to logger
        if load_info['success']:
            logger.info(f"Model load successful: {load_info['model_version']} "
                       f"in {load_info['load_time']:.3f}s")
        else:
            logger.error(f"Model load failed: {load_info['model_version']} "
                        f"Error: {load_info['error']}")


class BackwardCompatibleModelLoader(VersionedModelLoader):
    """
    Backward compatible model loader that supports loading older model formats.
    
    Features:
    - Automatic format detection and conversion
    - Legacy model support
    - Migration capabilities
    - Compatibility layer for older models
    """
    
    def __init__(self, registry: ModelRegistry, default_device: str = 'cpu'):
        super().__init__(registry, default_device)
        self.compatibility_map = {
            'v1.0': self._load_v1_model,
            'v2.0': self._load_v2_model,
            # Add more version mappings as needed
        }
    
    def _load_model_from_file(self, model_version: str, model_type: str, validate_only: bool = False) -> Optional[Any]:
        """Enhanced model loading with backward compatibility."""
        model_info = self.registry.get_model_by_version(model_version)
        if not model_info:
            return None
        
        model_path = Path(model_info['model_path'])
        
        try:
            # Try standard loading first
            model = super()._load_model_from_file(model_version, model_type, validate_only)
            if model is not None:
                return model
            
            # If standard loading fails, try compatibility loading
            model_format = self._detect_model_format(model_path)
            if model_format in self.compatibility_map:
                logger.info(f"Using compatibility loader for format: {model_format}")
                return self.compatibility_map[model_format](model_path, validate_only)
            
            logger.error(f"No compatible loader found for model: {model_version}")
            return None
            
        except Exception as e:
            logger.error(f"Backward compatible loading failed: {e}")
            return None
    
    def _detect_model_format(self, model_path: Path) -> str:
        """Detect model format for compatibility loading."""
        try:
            # Try to load metadata to determine format
            with open(model_path, 'rb') as f:
                # Read first few bytes to detect format
                header = f.read(1024)
                
            # Simple format detection based on file content
            if b'pytorch' in header or b'pickle' in header:
                return 'v1.0'
            elif b'module' in header:
                return 'v2.0'
            else:
                return 'unknown'
                
        except Exception:
            return 'unknown'
    
    def _load_v1_model(self, model_path: Path, validate_only: bool) -> Optional[Any]:
        """Load v1.0 format models."""
        try:
            device = self._get_device_for_model({})
            model = torch.load(model_path, map_location=device)
            
            # Apply v1.0 compatibility transformations
            if hasattr(model, 'state_dict'):
                # Convert to current format if needed
                pass
            
            if not validate_only:
                model.eval()
            
            return model
        except Exception as e:
            logger.error(f"Failed to load v1.0 model: {e}")
            return None
    
    def _load_v2_model(self, model_path: Path, validate_only: bool) -> Optional[Any]:
        """Load v2.0 format models."""
        try:
            device = self._get_device_for_model({})
            model = torch.load(model_path, map_location=device)
            
            # Apply v2.0 compatibility transformations
            if hasattr(model, 'model'):
                model = model.model  # Extract actual model from wrapper
            
            if not validate_only:
                model.eval()
            
            return model
        except Exception as e:
            logger.error(f"Failed to load v2.0 model: {e}")
            return None


if __name__ == "__main__":
    # Example usage
    registry = ModelRegistry()
    loader = VersionedModelLoader(registry)
    
    # Load latest model
    model = loader.load_latest_model()
    print(f"Latest model loaded: {model is not None}")
    
    # Load specific version
    model = loader.load_specific_version("v1.0.0")
    print(f"Specific version loaded: {model is not None}")
    
    # Get model info
    info = loader.get_loaded_model_info()
    print(f"Model info: {info}")
    
    # Close registry
    registry.close()