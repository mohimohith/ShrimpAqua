"""
Data validation tools for the shrimp counting system.

This module provides tools for validating datasets, configurations,
and system components to ensure data quality and system integrity.
"""

import os
import json
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any, Union
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from core.logging import get_logger
from core.config import config
from core.constants import JobStatus, DetectionStatus
from dataset.dataset_validator import DatasetValidator
from dataset.dataset_loader import DatasetLoader

logger = get_logger(__name__)


class DataValidator:
    """Tool for validating data quality and integrity."""
    
    def __init__(self):
        self.dataset_validator = DatasetValidator()
        
        logger.info("Initialized data validator")
    
    def validate_dataset(self, dataset_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validate a dataset for quality and completeness.
        
        Args:
            dataset_path: Path to dataset directory
            
        Returns:
            Validation results
        """
        try:
            dataset_path = Path(dataset_path)
            
            if not dataset_path.exists():
                return {
                    'is_valid': False,
                    'errors': [f"Dataset path does not exist: {dataset_path}"],
                    'warnings': [],
                    'statistics': {}
                }
            
            # Validate dataset structure
            validation_result = self.dataset_validator.validate_dataset_structure(dataset_path)
            
            if not validation_result['is_valid']:
                return validation_result
            
            # Validate dataset content
            content_result = self._validate_dataset_content(dataset_path)
            
            # Combine results
            result = {
                'is_valid': validation_result['is_valid'] and content_result['is_valid'],
                'errors': validation_result['errors'] + content_result['errors'],
                'warnings': validation_result['warnings'] + content_result['warnings'],
                'statistics': {
                    'structure': validation_result['statistics'],
                    'content': content_result['statistics']
                }
            }
            
            logger.info(f"Dataset validation completed: {result['is_valid']}")
            return result
            
        except Exception as e:
            logger.error(f"Dataset validation failed: {e}")
            return {
                'is_valid': False,
                'errors': [f"Validation failed: {str(e)}"],
                'warnings': [],
                'statistics': {}
            }
    
    def _validate_dataset_content(self, dataset_path: Path) -> Dict[str, Any]:
        """Validate dataset content quality."""
        result = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'statistics': {}
        }
        
        try:
            # Load dataset
            dataset_loader = DatasetLoader()
            dataset_info = dataset_loader.load_dataset_info(dataset_path)
            
            if not dataset_info:
                result['is_valid'] = False
                result['errors'].append("Failed to load dataset information")
                return result
            
            # Validate images
            image_stats = self._validate_images(dataset_path / "images")
            
            # Validate annotations
            annotation_stats = self._validate_annotations(dataset_path / "annotations")
            
            # Validate labels
            label_stats = self._validate_labels(dataset_path / "labels.txt")
            
            # Combine statistics
            result['statistics'] = {
                'images': image_stats,
                'annotations': annotation_stats,
                'labels': label_stats
            }
            
            # Check for issues
            if image_stats['invalid_count'] > 0:
                result['warnings'].append(f"Found {image_stats['invalid_count']} invalid images")
            
            if annotation_stats['invalid_count'] > 0:
                result['warnings'].append(f"Found {annotation_stats['invalid_count']} invalid annotations")
            
            if label_stats['invalid_count'] > 0:
                result['warnings'].append(f"Found {label_stats['invalid_count']} invalid labels")
            
            # Overall validation
            total_issues = (
                image_stats['invalid_count'] +
                annotation_stats['invalid_count'] +
                label_stats['invalid_count']
            )
            
            if total_issues > 0:
                result['is_valid'] = False
                result['errors'].append(f"Dataset contains {total_issues} validation issues")
            
        except Exception as e:
            result['is_valid'] = False
            result['errors'].append(f"Content validation failed: {str(e)}")
        
        return result
    
    def _validate_images(self, images_dir: Path) -> Dict[str, Any]:
        """Validate image files."""
        stats = {
            'total_count': 0,
            'valid_count': 0,
            'invalid_count': 0,
            'errors': [],
            'warnings': []
        }
        
        if not images_dir.exists():
            stats['errors'].append(f"Images directory not found: {images_dir}")
            return stats
        
        try:
            for image_file in images_dir.iterdir():
                if image_file.is_file():
                    stats['total_count'] += 1
                    
                    try:
                        # Try to open image
                        with Image.open(image_file) as img:
                            img.verify()
                        
                        # Check image properties
                        with Image.open(image_file) as img:
                            width, height = img.size
                            
                            if width <= 0 or height <= 0:
                                stats['invalid_count'] += 1
                                stats['errors'].append(f"Invalid dimensions for {image_file}")
                            elif width < 32 or height < 32:
                                stats['warnings'].append(f"Small image detected: {image_file}")
                            else:
                                stats['valid_count'] += 1
                                
                    except Exception as e:
                        stats['invalid_count'] += 1
                        stats['errors'].append(f"Failed to validate {image_file}: {str(e)}")
        
        except Exception as e:
            stats['errors'].append(f"Failed to validate images directory: {str(e)}")
        
        return stats
    
    def _validate_annotations(self, annotations_dir: Path) -> Dict[str, Any]:
        """Validate annotation files."""
        stats = {
            'total_count': 0,
            'valid_count': 0,
            'invalid_count': 0,
            'errors': [],
            'warnings': []
        }
        
        if not annotations_dir.exists():
            stats['errors'].append(f"Annotations directory not found: {annotations_dir}")
            return stats
        
        try:
            for annotation_file in annotations_dir.iterdir():
                if annotation_file.is_file() and annotation_file.suffix == '.json':
                    stats['total_count'] += 1
                    
                    try:
                        # Validate JSON format
                        with open(annotation_file, 'r') as f:
                            annotation_data = json.load(f)
                        
                        # Validate annotation structure
                        if not self._validate_annotation_structure(annotation_data):
                            stats['invalid_count'] += 1
                            stats['errors'].append(f"Invalid structure in {annotation_file}")
                        else:
                            stats['valid_count'] += 1
                            
                    except json.JSONDecodeError as e:
                        stats['invalid_count'] += 1
                        stats['errors'].append(f"Invalid JSON in {annotation_file}: {str(e)}")
                    except Exception as e:
                        stats['invalid_count'] += 1
                        stats['errors'].append(f"Failed to validate {annotation_file}: {str(e)}")
        
        except Exception as e:
            stats['errors'].append(f"Failed to validate annotations directory: {str(e)}")
        
        return stats
    
    def _validate_annotation_structure(self, annotation_data: Dict[str, Any]) -> bool:
        """Validate annotation data structure."""
        try:
            # Check required fields
            required_fields = ['image_id', 'width', 'height', 'objects']
            for field in required_fields:
                if field not in annotation_data:
                    return False
            
            # Validate objects
            objects = annotation_data.get('objects', [])
            for obj in objects:
                required_obj_fields = ['id', 'class_id', 'class_name', 'bbox']
                for field in required_obj_fields:
                    if field not in obj:
                        return False
                
                # Validate bbox
                bbox = obj.get('bbox', [])
                if len(bbox) != 4:
                    return False
                
                x, y, w, h = bbox
                if x < 0 or y < 0 or w <= 0 or h <= 0:
                    return False
            
            return True
            
        except Exception:
            return False
    
    def _validate_labels(self, labels_file: Path) -> Dict[str, Any]:
        """Validate labels file."""
        stats = {
            'total_count': 0,
            'valid_count': 0,
            'invalid_count': 0,
            'errors': [],
            'warnings': []
        }
        
        if not labels_file.exists():
            stats['errors'].append(f"Labels file not found: {labels_file}")
            return stats
        
        try:
            with open(labels_file, 'r') as f:
                lines = f.readlines()
            
            stats['total_count'] = len(lines)
            
            for i, line in enumerate(lines):
                line = line.strip()
                if line:  # Skip empty lines
                    stats['valid_count'] += 1
                else:
                    stats['invalid_count'] += 1
                    stats['warnings'].append(f"Empty line at line {i+1}")
        
        except Exception as e:
            stats['errors'].append(f"Failed to validate labels file: {str(e)}")
        
        return stats
    
    def validate_configuration(self, config_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validate configuration file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Validation results
        """
        try:
            config_path = Path(config_path)
            
            if not config_path.exists():
                return {
                    'is_valid': False,
                    'errors': [f"Configuration file not found: {config_path}"],
                    'warnings': [],
                    'statistics': {}
                }
            
            # Load and validate configuration
            with open(config_path, 'r') as f:
                config_data = json.load(f)
            
            validation_result = self._validate_config_structure(config_data)
            
            logger.info(f"Configuration validation completed: {validation_result['is_valid']}")
            return validation_result
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            return {
                'is_valid': False,
                'errors': [f"Validation failed: {str(e)}"],
                'warnings': [],
                'statistics': {}
            }
    
    def _validate_config_structure(self, config_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate configuration structure."""
        result = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'statistics': {}
        }
        
        try:
            # Check required sections
            required_sections = ['database', 'storage', 'video', 'model', 'api']
            for section in required_sections:
                if section not in config_data:
                    result['is_valid'] = False
                    result['errors'].append(f"Missing required section: {section}")
            
            # Validate database section
            if 'database' in config_data:
                db_config = config_data['database']
                if 'path' not in db_config:
                    result['errors'].append("Database path not specified")
            
            # Validate storage section
            if 'storage' in config_data:
                storage_config = config_data['storage']
                required_storage_fields = ['base_path', 'upload_dir', 'results_dir', 'temp_dir']
                for field in required_storage_fields:
                    if field not in storage_config:
                        result['errors'].append(f"Missing storage field: {field}")
            
            # Validate video section
            if 'video' in config_data:
                video_config = config_data['video']
                if 'supported_formats' not in video_config:
                    result['errors'].append("Video supported formats not specified")
            
            # Validate model section
            if 'model' in config_data:
                model_config = config_data['model']
                if 'weights_path' not in model_config:
                    result['errors'].append("Model weights path not specified")
            
            # Validate API section
            if 'api' in config_data:
                api_config = config_data['api']
                if 'host' not in api_config or 'port' not in api_config:
                    result['errors'].append("API host and port not specified")
            
            # Count sections
            result['statistics'] = {
                'total_sections': len(config_data),
                'required_sections': len(required_sections),
                'optional_sections': len(config_data) - len(required_sections)
            }
            
        except Exception as e:
            result['is_valid'] = False
            result['errors'].append(f"Configuration validation failed: {str(e)}")
        
        return result
    
    def validate_system_health(self) -> Dict[str, Any]:
        """
        Validate system health and dependencies.
        
        Returns:
            Health check results
        """
        try:
            health_result = {
                'is_healthy': True,
                'errors': [],
                'warnings': [],
                'statistics': {}
            }
            
            # Check required directories
            required_dirs = [
                config.storage.base_path,
                config.storage.upload_dir,
                config.storage.results_dir,
                config.storage.temp_dir
            ]
            
            for dir_path in required_dirs:
                if not Path(dir_path).exists():
                    health_result['is_healthy'] = False
                    health_result['errors'].append(f"Required directory missing: {dir_path}")
            
            # Check database
            db_path = Path(config.database.path)
            if not db_path.parent.exists():
                health_result['is_healthy'] = False
                health_result['errors'].append(f"Database directory missing: {db_path.parent}")
            
            # Check model files
            model_path = Path(config.model.weights_path)
            if not model_path.exists():
                health_result['warnings'].append(f"Model file not found: {model_path}")
            
            # Check dependencies
            dependency_checks = self._check_dependencies()
            health_result['statistics']['dependencies'] = dependency_checks
            
            if not dependency_checks['all_available']:
                health_result['warnings'].append("Some optional dependencies are missing")
            
            logger.info(f"System health check completed: {health_result['is_healthy']}")
            return health_result
            
        except Exception as e:
            logger.error(f"System health check failed: {e}")
            return {
                'is_healthy': False,
                'errors': [f"Health check failed: {str(e)}"],
                'warnings': [],
                'statistics': {}
            }
    
    def _check_dependencies(self) -> Dict[str, Any]:
        """Check system dependencies."""
        checks = {
            'opencv': False,
            'numpy': False,
            'torch': False,
            'pillow': False,
            'flask': False,
            'all_available': False
        }
        
        try:
            import cv2
            checks['opencv'] = True
        except ImportError:
            pass
        
        try:
            import numpy
            checks['numpy'] = True
        except ImportError:
            pass
        
        try:
            import torch
            checks['torch'] = True
        except ImportError:
            pass
        
        try:
            from PIL import Image
            checks['pillow'] = True
        except ImportError:
            pass
        
        try:
            import flask
            checks['flask'] = True
        except ImportError:
            pass
        
        checks['all_available'] = all(checks.values())
        
        return checks
    
    def generate_validation_report(
        self,
        dataset_path: Optional[Union[str, Path]] = None,
        config_path: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive validation report.
        
        Args:
            dataset_path: Optional dataset path to validate
            config_path: Optional configuration path to validate
            
        Returns:
            Comprehensive validation report
        """
        try:
            report = {
                'timestamp': datetime.utcnow().isoformat(),
                'system_health': self.validate_system_health(),
                'validation_results': {}
            }
            
            if dataset_path:
                report['validation_results']['dataset'] = self.validate_dataset(dataset_path)
            
            if config_path:
                report['validation_results']['configuration'] = self.validate_configuration(config_path)
            
            logger.info("Generated validation report")
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate validation report: {e}")
            return {
                'timestamp': datetime.utcnow().isoformat(),
                'error': f"Report generation failed: {str(e)}",
                'validation_results': {}
            }
    
    def cleanup(self) -> None:
        """Cleanup validator resources."""
        logger.info("Data validator cleanup completed")


class DataValidatorManager:
    """High-level data validator manager."""
    
    def __init__(self):
        self.data_validator = DataValidator()
        
        logger.info("Initialized data validator manager")
    
    def validate_all(self, base_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validate all components in a base path.
        
        Args:
            base_path: Base path containing dataset and configuration
            
        Returns:
            Comprehensive validation report
        """
        base_path = Path(base_path)
        
        # Find dataset and configuration files
        dataset_path = base_path / "dataset"
        config_path = base_path / "config.json"
        
        return self.data_validator.generate_validation_report(
            dataset_path if dataset_path.exists() else None,
            config_path if config_path.exists() else None
        )
    
    def cleanup(self) -> None:
        """Cleanup manager resources."""
        self.data_validator.cleanup()
        logger.info("Data validator manager cleanup completed")


def create_data_validator() -> DataValidator:
    """Factory function to create a data validator."""
    return DataValidator()


def create_data_validator_manager() -> DataValidatorManager:
    """Factory function to create a data validator manager."""
    return DataValidatorManager()