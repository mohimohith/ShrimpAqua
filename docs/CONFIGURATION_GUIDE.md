# Shrimp Counting System - Configuration Guide

This guide provides comprehensive documentation for the centralized YAML configuration system used in the Shrimp Counting System.

## Overview

The configuration system provides a robust, type-safe way to manage all application settings through YAML files with environment variable overrides, validation, and global access patterns.

## Table of Contents

1. [Configuration File Structure](#configuration-file-structure)
2. [Configuration Sections](#configuration-sections)
3. [Environment Variable Overrides](#environment-variable-overrides)
4. [Usage Examples](#usage-examples)
5. [Validation and Error Handling](#validation-and-error-handling)
6. [Best Practices](#best-practices)
7. [API Reference](#api-reference)

## Configuration File Structure

The main configuration file is `config.yaml` and contains the following top-level sections:

```yaml
# Camera configuration
camera:
  fps: 30
  resolution_width: 1920
  resolution_height: 1080

# Video processing configuration
video_processing:
  frames_to_extract: 1000
  frame_sampling_method: "uniform"

# Model configuration
model:
  weights_path: "models/yolov8n-shrimp.pt"
  input_image_size: [640, 640]
  confidence_threshold: 0.5
  nms_threshold: 0.45

# Object tracking configuration
tracking:
  tracker_type: "bytetrack"
  iou_threshold: 0.5
  min_track_length: 10

# Counting configuration
counting:
  temporal_average_window: 20
  duplicate_distance_threshold: 50.0

# System configuration
system:
  device: "cuda"
  batch_size: 4

# Storage configuration
storage:
  video_storage_path: "./data/videos"
  result_storage_path: "./data/results"

# API configuration
api:
  host: "0.0.0.0"
  port: 5000

# Advanced configuration
advanced:
  logging:
    level: "INFO"
    format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: "./logs/shrimp_counting.log"
    max_file_size_mb: 100
    backup_count: 5
  
  performance:
    enable_caching: true
    cache_timeout_seconds: 300
    max_memory_usage_mb: 2048
    enable_compression: true
  
  security:
    enable_rate_limiting: true
    rate_limit_requests_per_minute: 60
    enable_authentication: false
    jwt_secret: "your-jwt-secret-key"
  
  monitoring:
    enable_metrics: true
    metrics_interval_seconds: 30
    cpu_threshold_percent: 80.0
    memory_threshold_percent: 80.0
    disk_threshold_percent: 90.0
```

## Configuration Sections

### Camera Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fps` | int | 30 | Frames per second for video processing |
| `resolution_width` | int | 1920 | Video resolution width in pixels |
| `resolution_height` | int | 1080 | Video resolution height in pixels |

**Validation Rules:**
- FPS must be positive and ≤ 120
- Resolution dimensions must be positive
- High resolutions (> 4K) will trigger warnings

### Video Processing Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `frames_to_extract` | int | 1000 | Number of frames to extract from video |
| `frame_sampling_method` | string | "uniform" | Frame sampling strategy |

**Valid Sampling Methods:**
- `uniform`: Extract frames at regular intervals
- `temporal`: Sample based on time intervals
- `keyframes`: Extract only keyframes

### Model Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `weights_path` | string | "models/yolov8n-shrimp.pt" | Path to model weights file |
| `input_image_size` | list[int] | [640, 640] | Model input image size [width, height] |
| `confidence_threshold` | float | 0.5 | Minimum confidence for detection |
| `nms_threshold` | float | 0.45 | Non-maximum suppression threshold |

**Validation Rules:**
- Weights path cannot be empty
- Image size must be 2D
- Thresholds must be between 0.0 and 1.0

### Tracking Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tracker_type` | string | "bytetrack" | Object tracking algorithm |
| `iou_threshold` | float | 0.5 | Intersection over Union threshold |
| `min_track_length` | int | 10 | Minimum track length in frames |

**Valid Tracker Types:**
- `bytetrack`: ByteTrack algorithm
- `sort`: SORT algorithm
- `deepsort`: DeepSORT algorithm

### Counting Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `temporal_average_window` | int | 20 | Window size for temporal averaging |
| `duplicate_distance_threshold` | float | 50.0 | Distance threshold for duplicate removal |

### System Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `device` | string | "cuda" | Computation device |
| `batch_size` | int | 4 | Batch size for model inference |

**Valid Devices:**
- `cpu`: CPU computation
- `cuda`: GPU computation

### Storage Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `video_storage_path` | string | "./data/videos" | Directory for video storage |
| `result_storage_path` | string | "./data/results" | Directory for result storage |

### API Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `host` | string | "0.0.0.0" | API server host |
| `port` | int | 5000 | API server port |

**Validation Rules:**
- Port must be between 1 and 65535

### Advanced Configuration

#### Logging Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `level` | string | "INFO" | Logging level |
| `format` | string | Standard format | Log message format |
| `file_path` | string | "./logs/shrimp_counting.log" | Log file path |
| `max_file_size_mb` | int | 100 | Maximum log file size |
| `backup_count` | int | 5 | Number of backup log files |

**Valid Log Levels:**
- `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`

#### Performance Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable_caching` | bool | true | Enable result caching |
| `cache_timeout_seconds` | int | 300 | Cache timeout duration |
| `max_memory_usage_mb` | int | 2048 | Maximum memory usage |
| `enable_compression` | bool | true | Enable data compression |

#### Security Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable_rate_limiting` | bool | true | Enable API rate limiting |
| `rate_limit_requests_per_minute` | int | 60 | Maximum requests per minute |
| `enable_authentication` | bool | false | Enable API authentication |
| `jwt_secret` | string | "secret" | JWT secret key |

**Note:** JWT secret is required when authentication is enabled.

#### Monitoring Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable_metrics` | bool | true | Enable performance metrics |
| `metrics_interval_seconds` | int | 30 | Metrics collection interval |
| `cpu_threshold_percent` | float | 80.0 | CPU usage alert threshold |
| `memory_threshold_percent` | float | 80.0 | Memory usage alert threshold |
| `disk_threshold_percent` | float | 90.0 | Disk usage alert threshold |

## Environment Variable Overrides

The configuration system supports environment variable overrides using the format:

```
SHRIMP_SECTION__KEY__SUBKEY=value
```

### Examples

```bash
# Override camera FPS
export SHRIMP_CAMERA__FPS=60

# Override model confidence threshold
export SHRIMP_MODEL__CONFIDENCE_THRESHOLD=0.7

# Override system device
export SHRIMP_SYSTEM__DEVICE=cpu

# Override API port
export SHRIMP_API__PORT=8080

# Override storage paths
export SHRIMP_STORAGE__VIDEO_STORAGE_PATH=/tmp/videos
export SHRIMP_STORAGE__RESULT_STORAGE_PATH=/tmp/results

# Override advanced settings
export SHRIMP_ADVANCED__LOGGING__LEVEL=DEBUG
export SHRIMP_ADVANCED__PERFORMANCE__ENABLE_CACHING=false
```

### Type Conversion

Environment variables are automatically converted to appropriate types:

- **Boolean**: `true`/`false` (case-insensitive)
- **Integer**: Numeric strings (e.g., `"42"`)
- **Float**: Decimal strings (e.g., `"3.14"`)
- **List**: Comma-separated values (e.g., `"item1,item2,item3"`)
- **String**: Default type for other values

## Usage Examples

### Basic Usage

```python
from core.config_loader import get_config

# Load configuration
config = get_config()

# Access configuration values
print(f"Camera FPS: {config.camera.fps}")
print(f"Model weights: {config.model.weights_path}")
print(f"System device: {config.system.device}")
```

### Using Convenience Functions

```python
from core.config_loader import (
    get_camera_config, get_model_config, 
    get_system_config, get_storage_config
)

camera = get_camera_config()
model = get_model_config()
system = get_system_config()
storage = get_storage_config()

print(f"Camera resolution: {camera.resolution_width}x{camera.resolution_height}")
print(f"Model input size: {model.input_image_size}")
print(f"System batch size: {system.batch_size}")
print(f"Storage paths: {storage.video_storage_path}, {storage.result_storage_path}")
```

### Loading Specific Configuration File

```python
from core.config_loader import load_config

# Load from specific file
config = load_config("production_config.yaml")
```

### Saving Configuration

```python
from core.config_loader import save_config, get_config

# Get current configuration
config = get_config()

# Modify configuration
from dataclasses import replace
from core.config_loader import CameraConfig

new_camera = replace(config.camera, fps=45)
new_config = replace(config, camera=new_camera)

# Save to file
save_config(new_config, "custom_config.yaml")
```

### Reloading Configuration

```python
from core.config_loader import get_config_loader

# Get loader and reload
loader = get_config_loader()
config = loader.reload_config()
```

## Validation and Error Handling

### Configuration Validation

The system performs comprehensive validation on configuration loading:

```python
from core.config_loader import get_config

try:
    config = get_config()
    print("Configuration loaded successfully")
except ValueError as e:
    print(f"Configuration validation failed: {e}")
except yaml.YAMLError as e:
    print(f"YAML parsing failed: {e}")
```

### Validation Examples

```python
from core.config_loader import CameraConfig, SystemConfig

# Valid configuration
try:
    camera = CameraConfig(fps=30, resolution_width=1920, resolution_height=1080)
    print("✓ Valid camera configuration")
except ValueError as e:
    print(f"✗ Invalid camera: {e}")

# Invalid configuration
try:
    invalid_camera = CameraConfig(fps=-1, resolution_width=0, resolution_height=0)
    print("✗ This should not succeed")
except ValueError as e:
    print(f"✓ Invalid camera correctly rejected: {e}")
```

### Error Handling Best Practices

```python
from core.config_loader import get_config

def process_video():
    try:
        config = get_config()
        
        # Use configuration
        device = config.system.device
        batch_size = config.system.batch_size
        
        # Process video...
        
    except ValueError as e:
        print(f"Configuration error: {e}")
        return False
    except Exception as e:
        print(f"Processing error: {e}")
        return False
    
    return True
```

## Best Practices

### 1. Configuration File Management

- **Version Control**: Include `config.yaml` in version control for development
- **Environment-Specific**: Use different config files for different environments
- **Secrets Management**: Store sensitive data (like JWT secrets) in environment variables

### 2. Environment Variables

- **Prefix**: Always use `SHRIMP_` prefix for environment variables
- **Naming**: Use double underscores (`__`) for nested configuration
- **Type Safety**: Ensure environment variables can be properly converted

### 3. Configuration Access

- **Global Access**: Use `get_config()` for most cases
- **Convenience Functions**: Use specific functions for frequently accessed config
- **Caching**: Configuration is cached after first load for performance

### 4. Error Handling

- **Validation**: Always handle configuration validation errors
- **Fallbacks**: Provide reasonable defaults for optional configuration
- **Logging**: Log configuration loading and validation issues

### 5. Performance

- **Lazy Loading**: Configuration is loaded only when first accessed
- **Caching**: Configuration is cached to avoid repeated file I/O
- **Validation**: Validation runs only once per configuration load

## API Reference

### Main Classes

#### `ShrimpCountingConfig`

Main configuration class containing all configuration sections.

**Properties:**
- `camera`: CameraConfig
- `video_processing`: VideoProcessingConfig
- `model`: ModelConfig
- `tracking`: TrackingConfig
- `counting`: CountingConfig
- `system`: SystemConfig
- `storage`: StorageConfig
- `api`: ApiConfig
- `advanced`: AdvancedConfig

**Methods:**
- `to_dict()`: Convert configuration to dictionary

#### `ConfigLoader`

Centralized configuration loader with validation and environment overrides.

**Methods:**
- `__init__(config_path=None)`: Initialize loader
- `load_config(validate=True)`: Load configuration from file
- `save_config(config=None)`: Save configuration to file
- `reload_config()`: Reload configuration from file
- `get_config()`: Get current configuration

#### Configuration Data Classes

Each configuration section has its own data class with validation:

- `CameraConfig`: Camera settings
- `VideoProcessingConfig`: Video processing settings
- `ModelConfig`: Model settings
- `TrackingConfig`: Tracking settings
- `CountingConfig`: Counting settings
- `SystemConfig`: System settings
- `StorageConfig`: Storage settings
- `ApiConfig`: API settings
- `AdvancedConfig`: Advanced settings container

### Global Functions

#### Configuration Access

- `get_config()`: Get current configuration
- `get_config_loader()`: Get configuration loader instance
- `load_config(config_path=None)`: Load configuration from specific file
- `save_config(config=None, config_path=None)`: Save configuration

#### Convenience Functions

- `get_camera_config()`: Get camera configuration
- `get_model_config()`: Get model configuration
- `get_tracking_config()`: Get tracking configuration
- `get_system_config()`: Get system configuration
- `get_storage_config()`: Get storage configuration
- `get_api_config()`: Get API configuration
- `get_advanced_config()`: Get advanced configuration

### Enums

#### `DeviceType`
- `CPU`: CPU computation
- `CUDA`: GPU computation

#### `FrameSamplingMethod`
- `UNIFORM`: Uniform frame sampling
- `TEMPORAL`: Temporal frame sampling
- `KEYFRAMES`: Keyframe extraction

#### `TrackerType`
- `BYTE_TRACK`: ByteTrack algorithm
- `SORT`: SORT algorithm
- `DEEP_SORT`: DeepSORT algorithm

## Troubleshooting

### Common Issues

#### 1. Configuration File Not Found

```python
# Problem: Configuration file not found
# Solution: Check file path and permissions
from core.config_loader import ConfigLoader

loader = ConfigLoader("path/to/config.yaml")
config = loader.load_config()
```

#### 2. Environment Variable Not Applied

```bash
# Problem: Environment variable not working
# Solution: Check format and prefix
export SHRIMP_CAMERA__FPS=60  # Correct format
export CAMERA__FPS=60         # Wrong - missing SHRIMP_ prefix
```

#### 3. Type Conversion Error

```bash
# Problem: Invalid type conversion
# Solution: Ensure proper value format
export SHRIMP_CAMERA__FPS=60      # Correct - integer
export SHRIMP_CAMERA__FPS=sixty   # Wrong - not a number
```

#### 4. Validation Error

```python
# Problem: Configuration validation fails
# Solution: Check validation rules
from core.config_loader import CameraConfig

# This will fail validation
camera = CameraConfig(fps=-1, resolution_width=0, resolution_height=0)

# This will pass
camera = CameraConfig(fps=30, resolution_width=1920, resolution_height=1080)
```

### Debug Configuration Loading

```python
import logging
logging.basicConfig(level=logging.DEBUG)

from core.config_loader import get_config_loader

loader = get_config_loader()
config = loader.load_config()
```

This will show detailed logging of the configuration loading process.

## Conclusion

The centralized configuration system provides a robust, type-safe, and flexible way to manage all application settings. It supports YAML configuration files, environment variable overrides, comprehensive validation, and global access patterns suitable for production use.

For more examples, see the `examples/config_usage_example.py` file in the project repository.