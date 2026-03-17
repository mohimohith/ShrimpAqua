#!/usr/bin/env python3
"""
Model Registry for Shrimp Detection Models.

This module provides a comprehensive model registry system for tracking,
managing, and versioning shrimp detection models with database storage.
"""

import logging
import json
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from core.logging import get_logger

logger = get_logger(__name__)

Base = declarative_base()


@dataclass
class ModelMetadata:
    """Model metadata structure for shrimp detection models."""
    model_version: str
    training_date: datetime
    dataset_version: str
    model_path: str
    model_type: str = "shrimp_detection"
    framework: str = "pytorch"
    input_shape: List[int] = None
    num_classes: int = 1
    model_size_mb: float = 0.0
    training_duration_hours: float = 0.0
    model_hash: str = ""


@dataclass
class ModelVersion:
    """Model version information with metrics."""
    version: str
    accuracy_metrics: Dict[str, float]
    performance_metrics: Dict[str, float]
    deployment_status: str = "pending"  # pending, active, inactive, failed
    is_active: bool = False
    created_at: datetime = None
    updated_at: datetime = None
    deployed_at: Optional[datetime] = None
    rollback_reason: Optional[str] = None


class ModelRegistryDB(Base):
    """Database model for model registry."""
    __tablename__ = 'model_registry'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_version = Column(String(50), unique=True, nullable=False, index=True)
    model_type = Column(String(50), default="shrimp_detection")
    framework = Column(String(50), default="pytorch")
    model_path = Column(String(500), nullable=False)
    model_hash = Column(String(64), nullable=False)
    model_size_mb = Column(Float, default=0.0)
    training_date = Column(DateTime, nullable=False)
    dataset_version = Column(String(100), nullable=False)
    dataset_hash = Column(String(64), nullable=True)
    input_shape = Column(JSON, nullable=True)  # Store as JSON array
    num_classes = Column(Integer, default=1)
    training_duration_hours = Column(Float, default=0.0)
    accuracy_metrics = Column(JSON, nullable=True)  # Store as JSON object
    performance_metrics = Column(JSON, nullable=True)  # Store as JSON object
    deployment_status = Column(String(20), default="pending")
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
    deployed_at = Column(DateTime, nullable=True)
    rollback_reason = Column(Text, nullable=True)
    metadata_extra = Column(JSON, nullable=True)  # For additional metadata


class ModelRegistry:
    """
    Model registry for shrimp detection models with database storage.
    
    Features:
    - Model registration with metadata tracking
    - Version management and rollback capabilities
    - Database-backed storage with SQLAlchemy
    - Model validation and integrity checking
    - Comprehensive logging and audit trails
    """
    
    def __init__(self, db_url: str = "sqlite:///models.db", models_dir: str = "models/"):
        """
        Initialize the model registry.
        
        Args:
            db_url: Database connection URL
            models_dir: Directory to store model files
        """
        self.db_url = db_url
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self.engine = create_engine(db_url, echo=False)
        Base.metadata.create_all(self.engine)
        Session = sessionmaker(bind=self.engine)
        self.session = Session()
        
        logger.info(f"Model registry initialized with database: {db_url}")
        logger.info(f"Models directory: {self.models_dir}")
    
    def register_model(self, metadata: ModelMetadata, version_info: ModelVersion) -> bool:
        """
        Register a new model version in the registry.
        
        Args:
            metadata: Model metadata
            version_info: Model version information
            
        Returns:
            True if registration successful, False otherwise
        """
        try:
            # Validate model file exists
            model_path = Path(metadata.model_path)
            if not model_path.exists():
                logger.error(f"Model file does not exist: {metadata.model_path}")
                return False
            
            # Calculate model hash for integrity checking
            model_hash = self._calculate_file_hash(metadata.model_path)
            metadata.model_hash = model_hash
            metadata.model_size_mb = model_path.stat().st_size / (1024 * 1024)
            
            # Create database record
            db_record = ModelRegistryDB(
                model_version=metadata.model_version,
                model_type=metadata.model_type,
                framework=metadata.framework,
                model_path=str(model_path),
                model_hash=model_hash,
                model_size_mb=metadata.model_size_mb,
                training_date=metadata.training_date,
                dataset_version=metadata.dataset_version,
                input_shape=metadata.input_shape,
                num_classes=metadata.num_classes,
                training_duration_hours=metadata.training_duration_hours,
                accuracy_metrics=version_info.accuracy_metrics,
                performance_metrics=version_info.performance_metrics,
                deployment_status=version_info.deployment_status,
                is_active=version_info.is_active,
                deployed_at=version_info.deployed_at,
                rollback_reason=version_info.rollback_reason,
                metadata_extra={}
            )
            
            # Add to database
            self.session.add(db_record)
            self.session.commit()
            
            logger.info(f"Model registered successfully: {metadata.model_version}")
            logger.info(f"Model hash: {model_hash}")
            logger.info(f"Model size: {metadata.model_size_mb:.2f} MB")
            logger.info(f"Accuracy metrics: {version_info.accuracy_metrics}")
            
            return True
            
        except IntegrityError:
            self.session.rollback()
            logger.error(f"Model version {metadata.model_version} already exists")
            return False
        except Exception as e:
            self.session.rollback()
            logger.error(f"Failed to register model: {e}")
            return False
    
    def get_latest_model(self, model_type: str = "shrimp_detection") -> Optional[Dict[str, Any]]:
        """
        Get the latest active model for the specified type.
        
        Args:
            model_type: Type of model to retrieve
            
        Returns:
            Model information dictionary or None if not found
        """
        try:
            record = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_type == model_type,
                ModelRegistryDB.is_active == True
            ).order_by(ModelRegistryDB.created_at.desc()).first()
            
            if record:
                return self._record_to_dict(record)
            else:
                logger.warning(f"No active model found for type: {model_type}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to get latest model: {e}")
            return None
    
    def get_model_by_version(self, model_version: str) -> Optional[Dict[str, Any]]:
        """
        Get model information by version.
        
        Args:
            model_version: Version of the model to retrieve
            
        Returns:
            Model information dictionary or None if not found
        """
        try:
            record = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_version == model_version
            ).first()
            
            if record:
                return self._record_to_dict(record)
            else:
                logger.warning(f"Model version not found: {model_version}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to get model by version {model_version}: {e}")
            return None
    
    def get_all_models(self, model_type: str = "shrimp_detection") -> List[Dict[str, Any]]:
        """
        Get all models of specified type.
        
        Args:
            model_type: Type of models to retrieve
            
        Returns:
            List of model information dictionaries
        """
        try:
            records = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_type == model_type
            ).order_by(ModelRegistryDB.created_at.desc()).all()
            
            return [self._record_to_dict(record) for record in records]
            
        except Exception as e:
            logger.error(f"Failed to get all models: {e}")
            return []
    
    def get_active_models(self) -> List[Dict[str, Any]]:
        """Get all currently active models."""
        try:
            records = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.is_active == True
            ).all()
            
            return [self._record_to_dict(record) for record in records]
            
        except Exception as e:
            logger.error(f"Failed to get active models: {e}")
            return []
    
    def set_model_active(self, model_version: str, deployment_status: str = "active") -> bool:
        """
        Set a model version as active and deactivate others of the same type.
        
        Args:
            model_version: Version to activate
            deployment_status: Deployment status
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get the model record
            record = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_version == model_version
            ).first()
            
            if not record:
                logger.error(f"Model version not found: {model_version}")
                return False
            
            # Deactivate all models of the same type
            self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_type == record.model_type
            ).update({"is_active": False, "deployment_status": "inactive"})
            
            # Activate the specified model
            record.is_active = True
            record.deployment_status = deployment_status
            record.deployed_at = datetime.now(timezone.utc)
            record.updated_at = datetime.now(timezone.utc)
            
            self.session.commit()
            
            logger.info(f"Model activated: {model_version}")
            logger.info(f"Deployment status: {deployment_status}")
            
            return True
            
        except Exception as e:
            self.session.rollback()
            logger.error(f"Failed to set model active: {e}")
            return False
    
    def rollback_model(self, model_version: str, reason: str = "") -> bool:
        """
        Rollback to a previous model version.
        
        Args:
            model_version: Version to rollback to
            reason: Reason for rollback
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get the model record
            record = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_version == model_version
            ).first()
            
            if not record:
                logger.error(f"Model version not found for rollback: {model_version}")
                return False
            
            # Get current active model
            current_active = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_type == record.model_type,
                ModelRegistryDB.is_active == True
            ).first()
            
            if current_active:
                # Mark current model as rolled back
                current_active.deployment_status = "rolled_back"
                current_active.rollback_reason = reason
                current_active.is_active = False
                current_active.updated_at = datetime.now(timezone.utc)
            
            # Activate the rollback model
            record.is_active = True
            record.deployment_status = "active"
            record.deployed_at = datetime.now(timezone.utc)
            record.updated_at = datetime.now(timezone.utc)
            
            self.session.commit()
            
            logger.info(f"Model rolled back to: {model_version}")
            logger.info(f"Rollback reason: {reason}")
            
            return True
            
        except Exception as e:
            self.session.rollback()
            logger.error(f"Failed to rollback model: {e}")
            return False
    
    def validate_model_integrity(self, model_version: str) -> bool:
        """
        Validate model file integrity using hash comparison.
        
        Args:
            model_version: Version of model to validate
            
        Returns:
            True if model integrity is valid, False otherwise
        """
        try:
            record = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_version == model_version
            ).first()
            
            if not record:
                logger.error(f"Model version not found: {model_version}")
                return False
            
            # Calculate current hash
            current_hash = self._calculate_file_hash(record.model_path)
            
            # Compare with stored hash
            if current_hash == record.model_hash:
                logger.info(f"Model integrity validated: {model_version}")
                return True
            else:
                logger.error(f"Model integrity check failed: {model_version}")
                logger.error(f"Expected hash: {record.model_hash}")
                logger.error(f"Current hash: {current_hash}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to validate model integrity: {e}")
            return False
    
    def update_model_metrics(self, model_version: str, accuracy_metrics: Dict[str, float], 
                           performance_metrics: Dict[str, float]) -> bool:
        """
        Update model metrics for a specific version.
        
        Args:
            model_version: Version to update
            accuracy_metrics: New accuracy metrics
            performance_metrics: New performance metrics
            
        Returns:
            True if successful, False otherwise
        """
        try:
            record = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_version == model_version
            ).first()
            
            if not record:
                logger.error(f"Model version not found: {model_version}")
                return False
            
            record.accuracy_metrics = accuracy_metrics
            record.performance_metrics = performance_metrics
            record.updated_at = datetime.now(timezone.utc)
            
            self.session.commit()
            
            logger.info(f"Model metrics updated: {model_version}")
            logger.info(f"Accuracy metrics: {accuracy_metrics}")
            logger.info(f"Performance metrics: {performance_metrics}")
            
            return True
            
        except Exception as e:
            self.session.rollback()
            logger.error(f"Failed to update model metrics: {e}")
            return False
    
    def delete_model(self, model_version: str) -> bool:
        """
        Delete a model from the registry (soft delete by marking as inactive).
        
        Args:
            model_version: Version to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            record = self.session.query(ModelRegistryDB).filter(
                ModelRegistryDB.model_version == model_version
            ).first()
            
            if not record:
                logger.error(f"Model version not found: {model_version}")
                return False
            
            # Mark as deleted (soft delete)
            record.deployment_status = "deleted"
            record.is_active = False
            record.updated_at = datetime.now(timezone.utc)
            
            self.session.commit()
            
            logger.info(f"Model marked as deleted: {model_version}")
            
            return True
            
        except Exception as e:
            self.session.rollback()
            logger.error(f"Failed to delete model: {e}")
            return False
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA256 hash of a file."""
        hash_sha256 = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
            return hash_sha256.hexdigest()
        except Exception as e:
            logger.error(f"Failed to calculate file hash: {e}")
            return ""
    
    def _record_to_dict(self, record: ModelRegistryDB) -> Dict[str, Any]:
        """Convert database record to dictionary."""
        return {
            'id': record.id,
            'model_version': record.model_version,
            'model_type': record.model_type,
            'framework': record.framework,
            'model_path': record.model_path,
            'model_hash': record.model_hash,
            'model_size_mb': record.model_size_mb,
            'training_date': record.training_date.isoformat() if record.training_date else None,
            'dataset_version': record.dataset_version,
            'input_shape': record.input_shape,
            'num_classes': record.num_classes,
            'training_duration_hours': record.training_duration_hours,
            'accuracy_metrics': record.accuracy_metrics or {},
            'performance_metrics': record.performance_metrics or {},
            'deployment_status': record.deployment_status,
            'is_active': record.is_active,
            'created_at': record.created_at.isoformat() if record.created_at else None,
            'updated_at': record.updated_at.isoformat() if record.updated_at else None,
            'deployed_at': record.deployed_at.isoformat() if record.deployed_at else None,
            'rollback_reason': record.rollback_reason,
            'metadata_extra': record.metadata_extra or {}
        }
    
    def close(self):
        """Close database session."""
        self.session.close()
        logger.info("Model registry database session closed")


def create_model_metadata(model_version: str, model_path: str, dataset_version: str,
                         accuracy_metrics: Dict[str, float], performance_metrics: Dict[str, float],
                         input_shape: List[int] = None, num_classes: int = 1) -> tuple:
    """Create model metadata and version info for registration."""
    metadata = ModelMetadata(
        model_version=model_version,
        training_date=datetime.now(timezone.utc),
        dataset_version=dataset_version,
        model_path=model_path,
        input_shape=input_shape or [3, 640, 640],
        num_classes=num_classes
    )
    
    version_info = ModelVersion(
        version=model_version,
        accuracy_metrics=accuracy_metrics,
        performance_metrics=performance_metrics,
        deployment_status="pending",
        is_active=False
    )
    
    return metadata, version_info


if __name__ == "__main__":
    # Example usage
    registry = ModelRegistry()
    
    # Create sample metadata
    metadata, version_info = create_model_metadata(
        model_version="v1.0.0",
        model_path="models/shrimp_detector_v1.0.0.pt",
        dataset_version="dataset_v1.2",
        accuracy_metrics={"mAP": 0.85, "precision": 0.92, "recall": 0.88},
        performance_metrics={"inference_time_ms": 25.5, "fps": 39.2, "memory_mb": 150.0}
    )
    
    # Register model
    success = registry.register_model(metadata, version_info)
    print(f"Model registration: {'Success' if success else 'Failed'}")
    
    # Get latest model
    latest = registry.get_latest_model()
    print(f"Latest model: {latest}")
    
    # Close registry
    registry.close()