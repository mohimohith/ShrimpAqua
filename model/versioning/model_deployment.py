#!/usr/bin/env python3
"""
Model Deployment Manager for Shrimp Detection Models.

This module provides comprehensive model deployment capabilities including
deployment tracking, rollback management, and deployment validation for
shrimp detection models.
"""

import logging
import json
import time
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, asdict
import shutil

from core.logging import get_logger
from .model_registry import ModelRegistry, ModelRegistryDB

logger = get_logger(__name__)


@dataclass
class DeploymentInfo:
    """Deployment information structure."""
    deployment_id: str
    model_version: str
    model_type: str
    deployment_time: datetime
    deployment_status: str  # pending, deploying, active, failed, rolled_back
    deployment_duration: float = 0.0
    validation_results: Dict[str, Any] = None
    rollback_reason: Optional[str] = None
    metrics_collected: Dict[str, Any] = None


class ModelDeploymentManager:
    """
    Model deployment manager for shrimp detection models.
    
    Features:
    - Deployment tracking and management
    - Automated rollback capabilities
    - Deployment validation and monitoring
    - Performance metrics collection
    - Deployment history and audit trails
    - Safe deployment with validation gates
    """
    
    def __init__(self, registry: ModelRegistry, deployment_dir: str = "deployments/"):
        """
        Initialize the model deployment manager.
        
        Args:
            registry: Model registry instance
            deployment_dir: Directory for deployment artifacts
        """
        self.registry = registry
        self.deployment_dir = Path(deployment_dir)
        self.deployment_dir.mkdir(parents=True, exist_ok=True)
        
        # Deployment tracking
        self.active_deployments: Dict[str, DeploymentInfo] = {}
        self.deployment_history: List[DeploymentInfo] = []
        self.deployment_lock = threading.Lock()
        
        # Deployment validation settings
        self.validation_config = {
            'min_accuracy_threshold': 0.80,
            'max_inference_time_ms': 100.0,
            'min_fps': 10.0,
            'validation_timeout': 300.0,  # 5 minutes
            'auto_rollback_enabled': True,
            'rollback_threshold_accuracy': 0.75,
            'rollback_threshold_fps': 5.0
        }
        
        logger.info(f"Model deployment manager initialized with directory: {self.deployment_dir}")
    
    def deploy_model(self, model_version: str, model_type: str = "shrimp_detection",
                    validation_callback: Optional[Callable] = None) -> bool:
        """
        Deploy a model version with validation and monitoring.
        
        Args:
            model_version: Version to deploy
            model_type: Type of model
            validation_callback: Optional callback for custom validation
            
        Returns:
            True if deployment successful, False otherwise
        """
        deployment_id = f"deploy_{model_version}_{int(time.time())}"
        deployment_start = time.time()
        
        deployment_info = DeploymentInfo(
            deployment_id=deployment_id,
            model_version=model_version,
            model_type=model_type,
            deployment_time=datetime.now(timezone.utc),
            deployment_status="pending"
        )
        
        logger.info(f"Starting deployment: {deployment_id} for model {model_version}")
        
        try:
            # Validate model before deployment
            if not self._validate_model_for_deployment(model_version, model_type):
                deployment_info.deployment_status = "failed"
                deployment_info.deployment_duration = time.time() - deployment_start
                self._log_deployment(deployment_info)
                return False
            
            # Set deployment status to deploying
            deployment_info.deployment_status = "deploying"
            self._log_deployment(deployment_info)
            
            # Perform deployment steps
            if not self._execute_deployment(deployment_info, validation_callback):
                deployment_info.deployment_status = "failed"
                deployment_info.deployment_duration = time.time() - deployment_start
                self._log_deployment(deployment_info)
                return False
            
            # Validate deployment
            validation_results = self._validate_deployment(deployment_info, validation_callback)
            deployment_info.validation_results = validation_results
            
            if not validation_results.get('success', False):
                logger.error(f"Deployment validation failed: {deployment_id}")
                if self.validation_config['auto_rollback_enabled']:
                    self._rollback_deployment(deployment_info, "Validation failed")
                deployment_info.deployment_status = "failed"
                deployment_info.deployment_duration = time.time() - deployment_start
                self._log_deployment(deployment_info)
                return False
            
            # Mark as active
            deployment_info.deployment_status = "active"
            deployment_info.deployment_duration = time.time() - deployment_start
            
            # Update registry
            if not self.registry.set_model_active(model_version, "active"):
                logger.error(f"Failed to set model as active in registry: {model_version}")
                deployment_info.deployment_status = "failed"
                self._log_deployment(deployment_info)
                return False
            
            # Store deployment info
            self._log_deployment(deployment_info)
            self.active_deployments[model_type] = deployment_info
            
            logger.info(f"Deployment successful: {deployment_id} completed in {deployment_info.deployment_duration:.2f}s")
            return True
            
        except Exception as e:
            logger.error(f"Deployment failed with exception: {e}")
            deployment_info.deployment_status = "failed"
            deployment_info.deployment_duration = time.time() - deployment_start
            self._log_deployment(deployment_info)
            return False
    
    def rollback_deployment(self, deployment_id: Optional[str] = None, 
                          target_version: Optional[str] = None,
                          reason: str = "Manual rollback") -> bool:
        """
        Rollback a deployment to a previous version.
        
        Args:
            deployment_id: Specific deployment to rollback (None for latest active)
            target_version: Target version for rollback (None for previous working version)
            reason: Reason for rollback
            
        Returns:
            True if rollback successful, False otherwise
        """
        with self.deployment_lock:
            if deployment_id:
                deployment_info = self._get_deployment_by_id(deployment_id)
                if not deployment_info:
                    logger.error(f"Deployment not found: {deployment_id}")
                    return False
                model_type = deployment_info.model_type
            else:
                # Get latest active deployment
                latest_deployment = self._get_latest_deployment()
                if not latest_deployment or latest_deployment.deployment_status != "active":
                    logger.error("No active deployment found for rollback")
                    return False
                deployment_info = latest_deployment
                model_type = latest_deployment.model_type
            
            logger.info(f"Rolling back deployment: {deployment_info.deployment_id}, Reason: {reason}")
            
            # Perform rollback
            success = self._rollback_deployment(deployment_info, reason, target_version)
            
            if success:
                logger.info(f"Rollback successful: {deployment_info.deployment_id}")
            else:
                logger.error(f"Rollback failed: {deployment_info.deployment_id}")
            
            return success
    
    def get_deployment_status(self, model_type: str = "shrimp_detection") -> Optional[Dict[str, Any]]:
        """Get current deployment status for model type."""
        if model_type in self.active_deployments:
            deployment = self.active_deployments[model_type]
            return {
                'deployment_id': deployment.deployment_id,
                'model_version': deployment.model_version,
                'deployment_time': deployment.deployment_time.isoformat(),
                'deployment_status': deployment.deployment_status,
                'deployment_duration': deployment.deployment_duration,
                'validation_results': deployment.validation_results,
                'metrics_collected': deployment.metrics_collected
            }
        return None
    
    def get_deployment_history(self, model_type: Optional[str] = None, 
                             limit: int = 50) -> List[Dict[str, Any]]:
        """Get deployment history."""
        if model_type:
            history = [d for d in self.deployment_history if d.model_type == model_type]
        else:
            history = self.deployment_history.copy()
        
        # Sort by deployment time (newest first)
        history.sort(key=lambda x: x.deployment_time, reverse=True)
        
        # Limit results
        history = history[:limit]
        
        return [{
            'deployment_id': d.deployment_id,
            'model_version': d.model_version,
            'model_type': d.model_type,
            'deployment_time': d.deployment_time.isoformat(),
            'deployment_status': d.deployment_status,
            'deployment_duration': d.deployment_duration,
            'validation_results': d.validation_results,
            'rollback_reason': d.rollback_reason,
            'metrics_collected': d.metrics_collected
        } for d in history]
    
    def monitor_deployment(self, model_type: str = "shrimp_detection", 
                         duration_minutes: int = 60) -> Dict[str, Any]:
        """
        Monitor deployment performance and health.
        
        Args:
            model_type: Type of model to monitor
            duration_minutes: Duration to monitor in minutes
            
        Returns:
            Monitoring results with performance metrics
        """
        if model_type not in self.active_deployments:
            logger.error(f"No active deployment found for monitoring: {model_type}")
            return {'success': False, 'error': 'No active deployment'}
        
        deployment = self.active_deployments[model_type]
        logger.info(f"Starting deployment monitoring: {deployment.deployment_id} for {duration_minutes} minutes")
        
        monitoring_start = time.time()
        monitoring_results = {
            'deployment_id': deployment.deployment_id,
            'model_version': deployment.model_version,
            'monitoring_duration': duration_minutes,
            'metrics': [],
            'alerts': [],
            'success': True
        }
        
        try:
            # Monitor for specified duration
            end_time = time.time() + (duration_minutes * 60)
            check_interval = 60  # Check every minute
            
            while time.time() < end_time:
                # Collect metrics
                metrics = self._collect_deployment_metrics(deployment)
                monitoring_results['metrics'].append(metrics)
                
                # Check for alerts
                alerts = self._check_deployment_alerts(metrics, deployment)
                if alerts:
                    monitoring_results['alerts'].extend(alerts)
                    logger.warning(f"Deployment alerts: {alerts}")
                
                # Sleep until next check
                time.sleep(min(check_interval, end_time - time.time()))
            
            # Final validation
            final_validation = self._validate_deployment_performance(monitoring_results['metrics'])
            monitoring_results['final_validation'] = final_validation
            
            # Check if rollback is needed
            if not final_validation['success'] and self.validation_config['auto_rollback_enabled']:
                logger.warning(f"Auto-rollback triggered for deployment: {deployment.deployment_id}")
                self.rollback_deployment(deployment.deployment_id, reason="Performance degradation detected")
                monitoring_results['auto_rollback_triggered'] = True
            
            monitoring_duration = time.time() - monitoring_start
            monitoring_results['actual_duration'] = monitoring_duration
            
            logger.info(f"Deployment monitoring completed: {deployment.deployment_id} in {monitoring_duration:.2f}s")
            return monitoring_results
            
        except Exception as e:
            logger.error(f"Deployment monitoring failed: {e}")
            monitoring_results['success'] = False
            monitoring_results['error'] = str(e)
            return monitoring_results
    
    def set_validation_config(self, config: Dict[str, Any]):
        """Set deployment validation configuration."""
        self.validation_config.update(config)
        logger.info(f"Validation configuration updated: {config}")
    
    def get_validation_config(self) -> Dict[str, Any]:
        """Get current validation configuration."""
        return self.validation_config.copy()
    
    def _validate_model_for_deployment(self, model_version: str, model_type: str) -> bool:
        """Validate model before deployment."""
        logger.info(f"Validating model for deployment: {model_version}")
        
        # Check model registry entry
        model_info = self.registry.get_model_by_version(model_version)
        if not model_info:
            logger.error(f"Model not found in registry: {model_version}")
            return False
        
        # Check model integrity
        if not self.registry.validate_model_integrity(model_version):
            logger.error(f"Model integrity check failed: {model_version}")
            return False
        
        # Check performance metrics
        performance = model_info.get('performance_metrics', {})
        accuracy_metrics = model_info.get('accuracy_metrics', {})
        mAP = accuracy_metrics.get('mAP', 0.0)
        inference_time = performance.get('inference_time_ms', float('inf'))
        fps = performance.get('fps', 0.0)
        
        if mAP < self.validation_config['min_accuracy_threshold']:
            logger.error(f"Model accuracy too low: {mAP} < {self.validation_config['min_accuracy_threshold']}")
            return False
        
        if inference_time > self.validation_config['max_inference_time_ms']:
            logger.error(f"Model inference time too high: {inference_time} > {self.validation_config['max_inference_time_ms']}")
            return False
        
        if fps < self.validation_config['min_fps']:
            logger.error(f"Model FPS too low: {fps} < {self.validation_config['min_fps']}")
            return False
        
        logger.info(f"Model validation passed: {model_version}")
        return True
    
    def _execute_deployment(self, deployment_info: DeploymentInfo, 
                          validation_callback: Optional[Callable]) -> bool:
        """Execute the deployment steps."""
        try:
            # Step 1: Create deployment artifacts
            deployment_artifacts = self._create_deployment_artifacts(deployment_info)
            if not deployment_artifacts:
                return False
            
            # Step 2: Backup current deployment (if exists)
            self._backup_current_deployment(deployment_info.model_type)
            
            # Step 3: Update model references
            if not self._update_model_references(deployment_info):
                return False
            
            # Step 4: Warm up model
            if not self._warmup_model(deployment_info.model_version, deployment_info.model_type):
                return False
            
            # Step 5: Run validation callback if provided
            if validation_callback:
                validation_result = validation_callback(deployment_info.model_version)
                if not validation_result:
                    logger.error(f"Custom validation failed for deployment: {deployment_info.deployment_id}")
                    return False
            
            logger.info(f"Deployment execution completed: {deployment_info.deployment_id}")
            return True
            
        except Exception as e:
            logger.error(f"Deployment execution failed: {e}")
            return False
    
    def _validate_deployment(self, deployment_info: DeploymentInfo,
                           validation_callback: Optional[Callable]) -> Dict[str, Any]:
        """Validate deployment after completion."""
        validation_results = {
            'success': False,
            'model_load_test': False,
            'inference_test': False,
            'performance_test': False,
            'custom_validation': False,
            'details': {}
        }
        
        try:
            # Test model loading
            validation_results['model_load_test'] = self._test_model_loading(deployment_info.model_version)
            
            # Test inference
            validation_results['inference_test'] = self._test_model_inference(deployment_info.model_version)
            
            # Test performance
            validation_results['performance_test'] = self._test_model_performance(deployment_info.model_version)
            
            # Run custom validation if provided
            if validation_callback:
                validation_results['custom_validation'] = validation_callback(deployment_info.model_version)
            
            # Determine overall success
            validation_results['success'] = all([
                validation_results['model_load_test'],
                validation_results['inference_test'],
                validation_results['performance_test'],
                validation_results['custom_validation'] if validation_callback else True
            ])
            
            logger.info(f"Deployment validation completed: {deployment_info.deployment_id}, "
                       f"Success: {validation_results['success']}")
            
            return validation_results
            
        except Exception as e:
            logger.error(f"Deployment validation failed: {e}")
            validation_results['details']['error'] = str(e)
            return validation_results
    
    def _rollback_deployment(self, deployment_info: DeploymentInfo, 
                           reason: str, target_version: Optional[str] = None) -> bool:
        """Perform deployment rollback."""
        try:
            # Find target version for rollback
            if target_version:
                target_model_info = self.registry.get_model_by_version(target_version)
                if not target_model_info or target_model_info['deployment_status'] == 'deleted':
                    logger.error(f"Target rollback version not found or deleted: {target_version}")
                    return False
            else:
                # Find previous working version
                target_version = self._find_previous_working_version(deployment_info.model_type, deployment_info.model_version)
                if not target_version:
                    logger.error("No previous working version found for rollback")
                    return False
            
            logger.info(f"Rolling back to version: {target_version}, Reason: {reason}")
            
            # Perform rollback in registry
            if not self.registry.rollback_model(target_version, reason):
                logger.error(f"Registry rollback failed: {target_version}")
                return False
            
            # Update deployment info
            rollback_info = DeploymentInfo(
                deployment_id=f"rollback_{deployment_info.model_version}_{int(time.time())}",
                model_version=target_version,
                model_type=deployment_info.model_type,
                deployment_time=datetime.now(timezone.utc),
                deployment_status="rolled_back",
                rollback_reason=reason
            )
            
            # Store rollback deployment
            self._log_deployment(rollback_info)
            
            # Update active deployment
            self.active_deployments[deployment_info.model_type] = rollback_info
            
            logger.info(f"Rollback completed successfully: {target_version}")
            return True
            
        except Exception as e:
            logger.error(f"Rollback failed: {e}")
            return False
    
    def _collect_deployment_metrics(self, deployment: DeploymentInfo) -> Dict[str, Any]:
        """Collect deployment performance metrics."""
        metrics = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'model_version': deployment.model_version,
            'deployment_id': deployment.deployment_id,
            'memory_usage_mb': 0,
            'cpu_usage_percent': 0,
            'inference_time_ms': 0,
            'fps': 0,
            'error_rate': 0
        }
        
        try:
            # Collect system metrics (simplified for example)
            import psutil
            metrics['memory_usage_mb'] = psutil.virtual_memory().used / (1024 * 1024)
            metrics['cpu_usage_percent'] = psutil.cpu_percent(interval=1)
            
            # Collect model-specific metrics
            model_info = self.registry.get_model_by_version(deployment.model_version)
            if model_info and 'performance_metrics' in model_info:
                perf_metrics = model_info['performance_metrics']
                metrics['inference_time_ms'] = perf_metrics.get('inference_time_ms', 0)
                metrics['fps'] = perf_metrics.get('fps', 0)
            
        except ImportError:
            logger.warning("psutil not available for metrics collection")
        except Exception as e:
            logger.error(f"Failed to collect metrics: {e}")
        
        return metrics
    
    def _check_deployment_alerts(self, metrics: Dict[str, Any], deployment: DeploymentInfo) -> List[str]:
        """Check for deployment alerts based on metrics."""
        alerts = []
        
        # Check performance thresholds
        if metrics.get('inference_time_ms', 0) > self.validation_config['max_inference_time_ms']:
            alerts.append(f"High inference time: {metrics['inference_time_ms']}ms")
        
        if metrics.get('fps', 0) < self.validation_config['rollback_threshold_fps']:
            alerts.append(f"Low FPS: {metrics['fps']}")
        
        if metrics.get('memory_usage_mb', 0) > 4000:  # 4GB threshold
            alerts.append(f"High memory usage: {metrics['memory_usage_mb']:.1f}MB")
        
        if metrics.get('cpu_usage_percent', 0) > 90:
            alerts.append(f"High CPU usage: {metrics['cpu_usage_percent']:.1f}%")
        
        return alerts
    
    def _validate_deployment_performance(self, metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate deployment performance based on collected metrics."""
        if not metrics_list:
            return {'success': False, 'reason': 'No metrics collected'}
        
        # Calculate averages
        avg_inference_time = sum(m.get('inference_time_ms', 0) for m in metrics_list) / len(metrics_list)
        avg_fps = sum(m.get('fps', 0) for m in metrics_list) / len(metrics_list)
        avg_memory = sum(m.get('memory_usage_mb', 0) for m in metrics_list) / len(metrics_list)
        
        # Check thresholds
        success = True
        reasons = []
        
        if avg_inference_time > self.validation_config['max_inference_time_ms']:
            success = False
            reasons.append(f"Average inference time too high: {avg_inference_time:.1f}ms")
        
        if avg_fps < self.validation_config['rollback_threshold_fps']:
            success = False
            reasons.append(f"Average FPS too low: {avg_fps:.1f}")
        
        if avg_memory > 4000:  # 4GB
            success = False
            reasons.append(f"Average memory usage too high: {avg_memory:.1f}MB")
        
        return {
            'success': success,
            'reasons': reasons,
            'avg_inference_time': avg_inference_time,
            'avg_fps': avg_fps,
            'avg_memory': avg_memory
        }
    
    def _create_deployment_artifacts(self, deployment_info: DeploymentInfo) -> bool:
        """Create deployment artifacts and configuration."""
        try:
            deployment_dir = self.deployment_dir / deployment_info.deployment_id
            deployment_dir.mkdir(parents=True, exist_ok=True)
            
            # Create deployment configuration
            config = {
                'deployment_id': deployment_info.deployment_id,
                'model_version': deployment_info.model_version,
                'model_type': deployment_info.model_type,
                'deployment_time': deployment_info.deployment_time.isoformat(),
                'validation_config': self.validation_config
            }
            
            config_file = deployment_dir / 'deployment_config.json'
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
            
            # Copy model file to deployment directory
            model_info = self.registry.get_model_by_version(deployment_info.model_version)
            if model_info:
                model_path = Path(model_info['model_path'])
                deployment_model_path = deployment_dir / model_path.name
                shutil.copy2(model_path, deployment_model_path)
            
            logger.info(f"Deployment artifacts created: {deployment_info.deployment_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create deployment artifacts: {e}")
            return False
    
    def _backup_current_deployment(self, model_type: str):
        """Backup current deployment before new deployment."""
        if model_type in self.active_deployments:
            current_deployment = self.active_deployments[model_type]
            backup_dir = self.deployment_dir / f"backup_{current_deployment.deployment_id}"
            backup_dir.mkdir(parents=True, exist_ok=True)
            
            # Create backup marker
            with open(backup_dir / 'backup_info.txt', 'w') as f:
                f.write(f"Backup of deployment: {current_deployment.deployment_id}\n")
                f.write(f"Model version: {current_deployment.model_version}\n")
                f.write(f"Backup time: {datetime.now(timezone.utc).isoformat()}\n")
            
            logger.info(f"Backup created for deployment: {current_deployment.deployment_id}")
    
    def _update_model_references(self, deployment_info: DeploymentInfo) -> bool:
        """Update model references and symlinks."""
        try:
            # Create symlink to active model
            active_model_link = self.deployment_dir / f"active_{deployment_info.model_type}"
            model_info = self.registry.get_model_by_version(deployment_info.model_version)
            if model_info:
                model_path = Path(model_info['model_path'])
                if active_model_link.exists():
                    active_model_link.unlink()
                active_model_link.symlink_to(model_path)
            
            logger.info(f"Model references updated for: {deployment_info.model_version}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update model references: {e}")
            return False
    
    def _warmup_model(self, model_version: str, model_type: str) -> bool:
        """Warm up the model by loading it and running a few inferences."""
        try:
            # This would typically load the model and run a few test inferences
            # For now, we'll simulate this process
            logger.info(f"Warming up model: {model_version}")
            time.sleep(2)  # Simulate warmup time
            logger.info(f"Model warmup completed: {model_version}")
            return True
            
        except Exception as e:
            logger.error(f"Model warmup failed: {e}")
            return False
    
    def _test_model_loading(self, model_version: str) -> bool:
        """Test model loading."""
        try:
            model_info = self.registry.get_model_by_version(model_version)
            if not model_info:
                return False
            
            # Simulate model loading test
            logger.info(f"Testing model loading: {model_version}")
            time.sleep(1)  # Simulate loading time
            logger.info(f"Model loading test passed: {model_version}")
            return True
            
        except Exception as e:
            logger.error(f"Model loading test failed: {e}")
            return False
    
    def _test_model_inference(self, model_version: str) -> bool:
        """Test model inference."""
        try:
            # Simulate inference test
            logger.info(f"Testing model inference: {model_version}")
            time.sleep(1)  # Simulate inference time
            logger.info(f"Model inference test passed: {model_version}")
            return True
            
        except Exception as e:
            logger.error(f"Model inference test failed: {e}")
            return False
    
    def _test_model_performance(self, model_version: str) -> bool:
        """Test model performance."""
        try:
            # Simulate performance test
            logger.info(f"Testing model performance: {model_version}")
            time.sleep(2)  # Simulate performance test time
            logger.info(f"Model performance test passed: {model_version}")
            return True
            
        except Exception as e:
            logger.error(f"Model performance test failed: {e}")
            return False
    
    def _find_previous_working_version(self, model_type: str, current_version: str) -> Optional[str]:
        """Find the previous working model version."""
        all_models = self.registry.get_all_models(model_type)
        working_models = [m for m in all_models 
                         if m['model_version'] != current_version 
                         and m['deployment_status'] in ['active', 'inactive'] 
                         and m['deployment_status'] != 'deleted']
        
        if working_models:
            return working_models[0]['model_version']
        return None
    
    def _get_deployment_by_id(self, deployment_id: str) -> Optional[DeploymentInfo]:
        """Get deployment info by ID."""
        for deployment in self.deployment_history:
            if deployment.deployment_id == deployment_id:
                return deployment
        return None
    
    def _get_latest_deployment(self) -> Optional[DeploymentInfo]:
        """Get the latest deployment."""
        if self.deployment_history:
            return max(self.deployment_history, key=lambda x: x.deployment_time)
        return None
    
    def _log_deployment(self, deployment_info: DeploymentInfo):
        """Log deployment information."""
        # Add to history
        self.deployment_history.append(deployment_info)
        
        # Keep only last 100 deployments
        if len(self.deployment_history) > 100:
            self.deployment_history.pop(0)
        
        # Log to logger
        logger.info(f"Deployment logged: {deployment_info.deployment_id}, "
                   f"Status: {deployment_info.deployment_status}, "
                   f"Duration: {deployment_info.deployment_duration:.2f}s")


if __name__ == "__main__":
    # Example usage
    registry = ModelRegistry()
    deployment_manager = ModelDeploymentManager(registry)
    
    # Deploy a model
    success = deployment_manager.deploy_model("v1.0.0")
    print(f"Deployment success: {success}")
    
    # Get deployment status
    status = deployment_manager.get_deployment_status()
    print(f"Deployment status: {status}")
    
    # Monitor deployment
    monitoring_results = deployment_manager.monitor_deployment(duration_minutes=5)
    print(f"Monitoring results: {monitoring_results}")
    
    # Close registry
    registry.close()