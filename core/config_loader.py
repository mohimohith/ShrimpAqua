"""
Centralized configuration loader for the Shrimp Counting System.

This module provides a robust configuration system using YAML files with
environment variable overrides, validation, and global access patterns.
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union, List, Tuple
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
import warnings

logger = logging.getLogger(__name__)


class DeviceType(str, Enum):
    """Supported device types for model inference."""
    CPU = "cpu"
    CUDA = "cuda"


class FrameSamplingMethod(str, Enum):
    """Supported frame sampling methods."""
    UNIFORM = "uniform"
    TEMPORAL = "temporal"
    KEYFRAMES = "keyframes"


class TrackerType(str, Enum):
    """Supported object tracking algorithms."""
    BYTE_TRACK = "bytetrack"
    SORT = "sort"
    DEEP_SORT = "deepsort"


@dataclass
class CameraConfig:
    """Camera configuration settings."""
    fps: int = 30
    resolution_width: int = 1920
    resolution_height: int = 1080
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate camera configuration."""
        if self.fps <= 0:
            raise ValueError(f"FPS must be positive, got {self.fps}")
        if self.fps > 120:
            warnings.warn(f"High FPS value ({self.fps}) may impact performance")
        
        if self.resolution_width <= 0 or self.resolution_height <= 0:
            raise ValueError("Resolution dimensions must be positive")
        
        if self.resolution_width > 4096 or self.resolution_height > 2160:
            warnings.warn("High resolution may impact processing performance")


@dataclass
class VideoProcessingConfig:
    """Video processing configuration settings."""
    frames_to_extract: int = 1000
    frame_sampling_method: FrameSamplingMethod = FrameSamplingMethod.UNIFORM
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate video processing configuration."""
        if self.frames_to_extract <= 0:
            raise ValueError(f"frames_to_extract must be positive, got {self.frames_to_extract}")
        
        if self.frame_sampling_method not in FrameSamplingMethod:
            raise ValueError(f"Invalid frame_sampling_method: {self.frame_sampling_method}")


@dataclass
class ModelConfig:
    """Model configuration settings."""
    weights_path: str = "models/yolov8n-shrimp.pt"
    input_image_size: List[int] = field(default_factory=lambda: [640, 640])
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.45
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate model configuration."""
        if not self.weights_path:
            raise ValueError("weights_path cannot be empty")
        
        if len(self.input_image_size) != 2:
            raise ValueError(f"input_image_size must have 2 dimensions, got {len(self.input_image_size)}")
        
        width, height = self.input_image_size
        if width <= 0 or height <= 0:
            raise ValueError("Image dimensions must be positive")
        
        if not (0.0 <= self.confidence_threshold <= 1.0):
            raise ValueError(f"confidence_threshold must be between 0 and 1, got {self.confidence_threshold}")
        
        if not (0.0 <= self.nms_threshold <= 1.0):
            raise ValueError(f"nms_threshold must be between 0 and 1, got {self.nms_threshold}")


@dataclass
class TrackingConfig:
    """Object tracking configuration settings."""
    tracker_type: TrackerType = TrackerType.BYTE_TRACK
    iou_threshold: float = 0.5
    min_track_length: int = 10
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate tracking configuration."""
        if self.tracker_type not in TrackerType:
            raise ValueError(f"Invalid tracker_type: {self.tracker_type}")
        
        if not (0.0 <= self.iou_threshold <= 1.0):
            raise ValueError(f"iou_threshold must be between 0 and 1, got {self.iou_threshold}")
        
        if self.min_track_length <= 0:
            raise ValueError(f"min_track_length must be positive, got {self.min_track_length}")


@dataclass
class CountingConfig:
    """Counting configuration settings."""
    temporal_average_window: int = 20
    duplicate_distance_threshold: float = 50.0
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate counting configuration."""
        if self.temporal_average_window <= 0:
            raise ValueError(f"temporal_average_window must be positive, got {self.temporal_average_window}")
        
        if self.duplicate_distance_threshold <= 0:
            raise ValueError(f"duplicate_distance_threshold must be positive, got {self.duplicate_distance_threshold}")


@dataclass
class SystemConfig:
    """System configuration settings."""
    device: DeviceType = DeviceType.CUDA
    batch_size: int = 4
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate system configuration."""
        if self.device not in DeviceType:
            raise ValueError(f"Invalid device: {self.device}")
        
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        
        if self.batch_size > 32:
            warnings.warn(f"Large batch size ({self.batch_size}) may cause memory issues")


@dataclass
class StorageConfig:
    """Storage configuration settings."""
    video_storage_path: str = "./data/videos"
    result_storage_path: str = "./data/results"
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate storage configuration."""
        if not self.video_storage_path:
            raise ValueError("video_storage_path cannot be empty")
        
        if not self.result_storage_path:
            raise ValueError("result_storage_path cannot be empty")


@dataclass
class ApiConfig:
    """API configuration settings."""
    host: str = "0.0.0.0"
    port: int = 5000
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate API configuration."""
        if not self.host:
            raise ValueError("host cannot be empty")
        
        if not (1 <= self.port <= 65535):
            raise ValueError(f"port must be between 1 and 65535, got {self.port}")


@dataclass
class LoggingConfig:
    """Logging configuration settings."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: str = "./logs/shrimp_counting.log"
    max_file_size_mb: int = 100
    backup_count: int = 5
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate logging configuration."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.level not in valid_levels:
            raise ValueError(f"Invalid log level: {self.level}")
        
        if self.max_file_size_mb <= 0:
            raise ValueError(f"max_file_size_mb must be positive, got {self.max_file_size_mb}")
        
        if self.backup_count < 0:
            raise ValueError(f"backup_count must be non-negative, got {self.backup_count}")


@dataclass
class PerformanceConfig:
    """Performance configuration settings."""
    enable_caching: bool = True
    cache_timeout_seconds: int = 300
    max_memory_usage_mb: int = 2048
    enable_compression: bool = True
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate performance configuration."""
        if self.cache_timeout_seconds <= 0:
            raise ValueError(f"cache_timeout_seconds must be positive, got {self.cache_timeout_seconds}")
        
        if self.max_memory_usage_mb <= 0:
            raise ValueError(f"max_memory_usage_mb must be positive, got {self.max_memory_usage_mb}")


@dataclass
class SecurityConfig:
    """Security configuration settings."""
    enable_rate_limiting: bool = True
    rate_limit_requests_per_minute: int = 60
    enable_authentication: bool = False
    jwt_secret: str = "your-jwt-secret-key"
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate security configuration."""
        if self.rate_limit_requests_per_minute <= 0:
            raise ValueError(f"rate_limit_requests_per_minute must be positive, got {self.rate_limit_requests_per_minute}")
        
        if self.enable_authentication and not self.jwt_secret:
            raise ValueError("jwt_secret is required when authentication is enabled")


@dataclass
class MonitoringConfig:
    """Monitoring configuration settings."""
    enable_metrics: bool = True
    metrics_interval_seconds: int = 30
    cpu_threshold_percent: float = 80.0
    memory_threshold_percent: float = 80.0
    disk_threshold_percent: float = 90.0
    
    def __post_init__(self):
        self._validate()
    
    def _validate(self):
        """Validate monitoring configuration."""
        if self.metrics_interval_seconds <= 0:
            raise ValueError(f"metrics_interval_seconds must be positive, got {self.metrics_interval_seconds}")
        
        for threshold, name in [
            (self.cpu_threshold_percent, "cpu_threshold_percent"),
            (self.memory_threshold_percent, "memory_threshold_percent"),
            (self.disk_threshold_percent, "disk_threshold_percent")
        ]:
            if not (0.0 <= threshold <= 100.0):
                raise ValueError(f"{name} must be between 0 and 100, got {threshold}")


@dataclass
class AdvancedConfig:
    """Advanced configuration settings."""
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)


@dataclass
class ShrimpCountingConfig:
    """Main configuration class for the Shrimp Counting System."""
    
    camera: CameraConfig = field(default_factory=CameraConfig)
    video_processing: VideoProcessingConfig = field(default_factory=VideoProcessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    counting: CountingConfig = field(default_factory=CountingConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    advanced: AdvancedConfig = field(default_factory=AdvancedConfig)
    
    def __post_init__(self):
        """Validate the complete configuration."""
        self._validate()
    
    def _validate(self):
        """Validate all configuration sections."""
        # Validate storage paths exist or can be created
        try:
            Path(self.storage.video_storage_path).mkdir(parents=True, exist_ok=True)
            Path(self.storage.result_storage_path).mkdir(parents=True, exist_ok=True)
            Path(self.advanced.logging.file_path).parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise ValueError(f"Failed to create storage directories: {e}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'camera': {
                'fps': self.camera.fps,
                'resolution_width': self.camera.resolution_width,
                'resolution_height': self.camera.resolution_height
            },
            'video_processing': {
                'frames_to_extract': self.video_processing.frames_to_extract,
                'frame_sampling_method': self.video_processing.frame_sampling_method.value
            },
            'model': {
                'weights_path': self.model.weights_path,
                'input_image_size': self.model.input_image_size,
                'confidence_threshold': self.model.confidence_threshold,
                'nms_threshold': self.model.nms_threshold
            },
            'tracking': {
                'tracker_type': self.tracking.tracker_type.value,
                'iou_threshold': self.tracking.iou_threshold,
                'min_track_length': self.tracking.min_track_length
            },
            'counting': {
                'temporal_average_window': self.counting.temporal_average_window,
                'duplicate_distance_threshold': self.counting.duplicate_distance_threshold
            },
            'system': {
                'device': self.system.device.value,
                'batch_size': self.system.batch_size
            },
            'storage': {
                'video_storage_path': self.storage.video_storage_path,
                'result_storage_path': self.storage.result_storage_path
            },
            'api': {
                'host': self.api.host,
                'port': self.api.port
            },
            'advanced': {
                'logging': {
                    'level': self.advanced.logging.level,
                    'format': self.advanced.logging.format,
                    'file_path': self.advanced.logging.file_path,
                    'max_file_size_mb': self.advanced.logging.max_file_size_mb,
                    'backup_count': self.advanced.logging.backup_count
                },
                'performance': {
                    'enable_caching': self.advanced.performance.enable_caching,
                    'cache_timeout_seconds': self.advanced.performance.cache_timeout_seconds,
                    'max_memory_usage_mb': self.advanced.performance.max_memory_usage_mb,
                    'enable_compression': self.advanced.performance.enable_compression
                },
                'security': {
                    'enable_rate_limiting': self.advanced.security.enable_rate_limiting,
                    'rate_limit_requests_per_minute': self.advanced.security.rate_limit_requests_per_minute,
                    'enable_authentication': self.advanced.security.enable_authentication,
                    'jwt_secret': self.advanced.security.jwt_secret
                },
                'monitoring': {
                    'enable_metrics': self.advanced.monitoring.enable_metrics,
                    'metrics_interval_seconds': self.advanced.monitoring.metrics_interval_seconds,
                    'cpu_threshold_percent': self.advanced.monitoring.cpu_threshold_percent,
                    'memory_threshold_percent': self.advanced.monitoring.memory_threshold_percent,
                    'disk_threshold_percent': self.advanced.monitoring.disk_threshold_percent
                }
            }
        }


class ConfigLoader:
    """Centralized configuration loader with validation and environment overrides."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the configuration loader.
        
        Args:
            config_path: Path to YAML configuration file. If None, uses default paths.
        """
        self.config_path = self._find_config_file(config_path)
        self._config: Optional[ShrimpCountingConfig] = None
        logger.info(f"Configuration loader initialized with config file: {self.config_path}")
    
    def _find_config_file(self, config_path: Optional[str]) -> Path:
        """
        Find the configuration file using multiple search paths.
        
        Args:
            config_path: Explicit path to config file, or None to search defaults.
            
        Returns:
            Path to configuration file.
        """
        if config_path:
            return Path(config_path)
        
        # Search paths in order of preference
        search_paths = [
            Path("config.yaml"),
            Path("config.yml"),
            Path("configs/config.yaml"),
            Path("configs/config.yml"),
            Path.home() / ".shrimp_counting" / "config.yaml",
        ]
        
        for path in search_paths:
            if path.exists():
                return path
        
        # Return default path (will be created if needed)
        return Path("config.yaml")
    
    def load_config(self, validate: bool = True) -> ShrimpCountingConfig:
        """
        Load configuration from YAML file with environment variable overrides.
        
        Args:
            validate: Whether to validate the configuration after loading.
            
        Returns:
            Loaded and validated configuration.
            
        Raises:
            FileNotFoundError: If config file doesn't exist and no defaults are available.
            ValueError: If configuration validation fails.
            yaml.YAMLError: If YAML parsing fails.
        """
        try:
            # Load YAML configuration
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as file:
                    yaml_config = yaml.safe_load(file) or {}
                logger.info(f"Loaded configuration from {self.config_path}")
            else:
                logger.warning(f"Configuration file {self.config_path} not found, using defaults")
                yaml_config = {}
            
            # Apply environment variable overrides
            env_config = self._apply_environment_overrides(yaml_config)
            
            # Create configuration object
            self._config = self._create_config_from_dict(env_config)
            
            if validate:
                self._config._validate()
                logger.info("Configuration validation successful")
            
            return self._config
            
        except yaml.YAMLError as e:
            logger.error(f"Failed to parse YAML configuration: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise
    
    def _apply_environment_overrides(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply environment variable overrides to configuration.
        
        Environment variables should be in format: SECTION__KEY__SUBKEY
        Example: CAMERA__FPS=60
        
        Args:
            config: Base configuration dictionary.
            
        Returns:
            Configuration with environment overrides applied.
        """
        env_config = config.copy()
        
        for env_key, env_value in os.environ.items():
            if not env_key.startswith('SHRIMP_'):
                continue
            
            # Remove prefix and convert to lowercase
            config_key = env_key[7:].lower()  # Remove 'SHRIMP_' prefix
            
            if '__' in config_key:
                # Parse nested key
                keys = config_key.split('__')
                current_dict = env_config
                
                # Navigate to the correct nested dictionary
                for key in keys[:-1]:
                    if key not in current_dict:
                        current_dict[key] = {}
                    current_dict = current_dict[key]
                
                # Set the final value with type conversion
                final_key = keys[-1]
                current_dict[final_key] = self._convert_env_value(env_value)
        
        return env_config
    
    def _convert_env_value(self, value: str) -> Any:
        """
        Convert environment variable string to appropriate Python type.
        
        Args:
            value: Environment variable value as string.
            
        Returns:
            Converted value with appropriate type.
        """
        # Boolean conversion
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        
        # Integer conversion
        if value.isdigit():
            return int(value)
        
        # Float conversion
        try:
            return float(value)
        except ValueError:
            pass
        
        # List conversion (comma-separated)
        if ',' in value:
            return [item.strip() for item in value.split(',')]
        
        # String (default)
        return value
    
    def _create_config_from_dict(self, config_dict: Dict[str, Any]) -> ShrimpCountingConfig:
        """Create configuration object from dictionary."""
        try:
            # Create nested configuration objects
            camera_config = CameraConfig(**config_dict.get('camera', {}))
            video_config = VideoProcessingConfig(**config_dict.get('video_processing', {}))
            model_config = ModelConfig(**config_dict.get('model', {}))
            tracking_config = TrackingConfig(**config_dict.get('tracking', {}))
            counting_config = CountingConfig(**config_dict.get('counting', {}))
            system_config = SystemConfig(**config_dict.get('system', {}))
            storage_config = StorageConfig(**config_dict.get('storage', {}))
            api_config = ApiConfig(**config_dict.get('api', {}))
            
            # Create advanced configuration
            advanced_dict = config_dict.get('advanced', {})
            logging_config = LoggingConfig(**advanced_dict.get('logging', {}))
            performance_config = PerformanceConfig(**advanced_dict.get('performance', {}))
            security_config = SecurityConfig(**advanced_dict.get('security', {}))
            monitoring_config = MonitoringConfig(**advanced_dict.get('monitoring', {}))
            
            advanced_config = AdvancedConfig(
                logging=logging_config,
                performance=performance_config,
                security=security_config,
                monitoring=monitoring_config
            )
            
            return ShrimpCountingConfig(
                camera=camera_config,
                video_processing=video_config,
                model=model_config,
                tracking=tracking_config,
                counting=counting_config,
                system=system_config,
                storage=storage_config,
                api=api_config,
                advanced=advanced_config
            )
            
        except Exception as e:
            logger.error(f"Failed to create configuration from dictionary: {e}")
            raise ValueError(f"Invalid configuration structure: {e}")
    
    def save_config(self, config: Optional[ShrimpCountingConfig] = None) -> None:
        """
        Save current configuration to YAML file.
        
        Args:
            config: Configuration to save. If None, saves current configuration.
        """
        if config is None:
            config = self._config
        
        if config is None:
            raise ValueError("No configuration to save")
        
        # Ensure directory exists
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to dictionary and save
        config_dict = config.to_dict()
        
        with open(self.config_path, 'w', encoding='utf-8') as file:
            yaml.dump(config_dict, file, default_flow_style=False, indent=2)
        
        logger.info(f"Configuration saved to {self.config_path}")
    
    def reload_config(self) -> ShrimpCountingConfig:
        """
        Reload configuration from file.
        
        Returns:
            Reloaded configuration.
        """
        return self.load_config()
    
    def get_config(self) -> ShrimpCountingConfig:
        """
        Get current configuration, loading if necessary.
        
        Returns:
            Current configuration.
        """
        if self._config is None:
            self._config = self.load_config()
        return self._config


# Global configuration instance
_config_loader: Optional[ConfigLoader] = None


def get_config_loader() -> ConfigLoader:
    """
    Get the global configuration loader instance.
    
    Returns:
        Global configuration loader instance.
    """
    global _config_loader
    if _config_loader is None:
        _config_loader = ConfigLoader()
    return _config_loader


def get_config() -> ShrimpCountingConfig:
    """
    Get the current configuration.
    
    Returns:
        Current configuration instance.
    """
    return get_config_loader().get_config()


def load_config(config_path: Optional[str] = None) -> ShrimpCountingConfig:
    """
    Load configuration from specified path.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Loaded configuration.
    """
    loader = ConfigLoader(config_path)
    return loader.load_config()


def save_config(config: Optional[ShrimpCountingConfig] = None, config_path: Optional[str] = None) -> None:
    """
    Save configuration to file.
    
    Args:
        config: Configuration to save. If None, saves current configuration.
        config_path: Path to save configuration file. If None, uses current path.
    """
    if config_path:
        loader = ConfigLoader(config_path)
    else:
        loader = get_config_loader()
    
    loader.save_config(config)


# Convenience functions for direct access to configuration sections
def get_camera_config() -> CameraConfig:
    """Get camera configuration."""
    return get_config().camera


def get_model_config() -> ModelConfig:
    """Get model configuration."""
    return get_config().model


def get_tracking_config() -> TrackingConfig:
    """Get tracking configuration."""
    return get_config().tracking


def get_system_config() -> SystemConfig:
    """Get system configuration."""
    return get_config().system


def get_storage_config() -> StorageConfig:
    """Get storage configuration."""
    return get_config().storage


def get_api_config() -> ApiConfig:
    """Get API configuration."""
    return get_config().api


def get_advanced_config() -> AdvancedConfig:
    """Get advanced configuration."""
    return get_config().advanced