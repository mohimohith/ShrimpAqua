# Video Counting Service - Documentation

This guide provides comprehensive documentation for the VideoCountingService, which serves as a high-level orchestrator for the shrimp counting system. It provides a clean interface that accepts video files and returns structured shrimp count results by internally calling the ShrimpCountingPipeline.

## Overview

The VideoCountingService is the main entry point for the shrimp counting system, designed to provide a simple, production-ready interface for processing video files and obtaining accurate shrimp counts. It handles all the complexity of video validation, pipeline management, error handling, and result formatting.

## Table of Contents

1. [Service Architecture](#service-architecture)
2. [Basic Usage](#basic-usage)
3. [Configuration Options](#configuration-options)
4. [Error Handling](#error-handling)
5. [Performance Monitoring](#performance-monitoring)
6. [Integration Examples](#integration-examples)
7. API Reference
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

## Service Architecture

### High-Level Architecture

```
Video File Input
    ↓
VideoCountingService
    ↓
Video Input Validation
    ↓
Pipeline Initialization
    ↓
ShrimpCountingPipeline
    ↓
Structured Result Output
```

### Service Components

1. **Video Input Validation**: Comprehensive validation of video files including format, size, and readability
2. **Pipeline Management**: Automatic initialization and management of the ShrimpCountingPipeline
3. **Error Handling**: Comprehensive error handling for all failure scenarios
4. **Performance Monitoring**: Built-in performance tracking and statistics
5. **Result Formatting**: Structured output with detailed information

### Key Features

- **Production Ready**: Robust error handling and resource management
- **High Performance**: Optimized for <2 second processing on GPU
- **Easy Integration**: Simple API with comprehensive functionality
- **Flexible Configuration**: Adaptable to different scenarios and requirements
- **Comprehensive Monitoring**: Detailed performance metrics and statistics

## Basic Usage

### Simple Video Processing

```python
from services.video_service import VideoCountingService

# Create service with default configuration
service = VideoCountingService()

# Process video
result = service.process_video("path/to/video.mp4")

# Get results
print(f"Shrimp count: {result.shrimp_count}")
print(f"Processing time: {result.processing_time:.3f}s")
print(f"Success: {result.success}")
```

### Quick Counting Function

```python
from services.video_service import count_shrimp_from_video

# Quick counting with default settings
result = count_shrimp_from_video("path/to/video.mp4", model_path="yolov8_shrimp.pt")

print(f"Shrimp count: {result['shrimp_count']}")
print(f"Success: {result['success']}")
print(f"Processing time: {result['processing_time']:.3f}s")
```

### Context Manager Usage

```python
from services.video_service import VideoCountingService

# Automatic cleanup with context manager
with VideoCountingService() as service:
    result = service.process_video("path/to/video.mp4")
    print(f"Shrimp count: {result.shrimp_count}")

# Resources automatically cleaned up
```

## Configuration Options

### VideoCountingConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `target_frames` | int | 10 | Number of frames to extract from video |
| `model_path` | str | "yolov8_shrimp.pt" | Path to detection model |
| `confidence_threshold` | float | 0.5 | Minimum confidence for detection |
| `max_processing_time_seconds` | float | 2.0 | Maximum allowed processing time |
| `allowed_video_formats` | tuple | ('.mp4', '.avi', '.mov', '.mkv', '.wmv') | Supported video formats |
| `max_video_size_mb` | int | 500 | Maximum video file size in MB |
| `enable_detailed_output` | bool | True | Enable detailed output |
| `enable_performance_monitoring` | bool | True | Enable performance monitoring |
| `cleanup_temp_files` | bool | True | Clean up temporary files |
| `model_version` | str | "shrimp_yolov8_v1" | Model version identifier |

### Custom Configuration

```python
from services.video_service import VideoCountingService, VideoCountingConfig

# High-performance configuration
config = VideoCountingConfig(
    target_frames=15,                    # More frames for accuracy
    model_path="yolov8_shrimp.pt",       # Custom model path
    confidence_threshold=0.6,            # Higher confidence
    max_processing_time_seconds=2.0,     # Performance requirement
    allowed_video_formats=('.mp4', '.avi', '.mov'),
    max_video_size_mb=1000,              # Larger video support
    enable_detailed_output=True,         # Full statistics
    enable_performance_monitoring=True,  # Performance tracking
    model_version="shrimp_yolov8_v2"     # Custom model version
)

service = VideoCountingService(config)
```

### Real-Time Processing Configuration

```python
config = VideoCountingConfig(
    target_frames=5,                     # Fewer frames for speed
    confidence_threshold=0.4,            # Lower threshold for sensitivity
    max_processing_time_seconds=1.0,     # Faster processing
    enable_detailed_output=False,        # Reduce output overhead
    max_video_size_mb=200                # Smaller video limit
)

service = VideoCountingService(config)
```

### High-Precision Configuration

```python
config = VideoCountingConfig(
    target_frames=20,                    # More frames for precision
    confidence_threshold=0.7,            # Higher confidence
    max_processing_time_seconds=3.0,     # Allow more time
    enable_detailed_output=True,         # Full statistics
    enable_performance_monitoring=True,  # Detailed monitoring
    model_version="shrimp_yolov8_v1"     # Standard model
)

service = VideoCountingService(config)
```

## Error Handling

### Comprehensive Error Types

The service handles various error scenarios:

#### 1. Video Input Validation Errors

```python
from services.video_service import VideoCountingService

service = VideoCountingService()

# Test various error scenarios
test_cases = [
    "non_existent_video.mp4",           # File doesn't exist
    "invalid_format.txt",               # Wrong file format
    "too_large_video.mp4",              # File too large
    "unreadable_video.mp4",             # File not readable
]

for video_path in test_cases:
    result = service.process_video(video_path)
    
    print(f"Video: {video_path}")
    print(f"  Success: {result.success}")
    if not result.success:
        print(f"  Error: {result.error_message}")
```

#### 2. Pipeline Initialization Errors

```python
# Model file not found
config = VideoCountingConfig(
    model_path="non_existent_model.pt"
)

service = VideoCountingService(config)
result = service.process_video("valid_video.mp4")

print(f"Success: {result.success}")
print(f"Error: {result.error_message}")
```

#### 3. Processing Errors

```python
# Handle processing errors
try:
    result = service.process_video("problematic_video.mp4")
    
    if result.success:
        print(f"Shrimp count: {result.shrimp_count}")
    else:
        print(f"Processing failed: {result.error_message}")
        
except Exception as e:
    print(f"Unexpected error: {e}")
```

### Error Recovery Strategies

#### 1. Retry Logic

```python
def robust_video_processing(video_path, max_retries=3):
    """Process video with retry logic."""
    
    service = VideoCountingService()
    
    for attempt in range(max_retries):
        try:
            result = service.process_video(video_path)
            
            if result.success and result.processing_time <= 2.0:
                return result
            
            print(f"Attempt {attempt + 1} failed or too slow")
            
        except Exception as e:
            print(f"Attempt {attempt + 1} error: {e}")
    
    # Return error result if all attempts failed
    return VideoProcessingResult(
        video_name=Path(video_path).name,
        shrimp_count=0,
        frames_processed=0,
        processing_time=0.0,
        model_version=service.config.model_version,
        success=False,
        error_message=f'Failed after {max_retries} attempts'
    )
```

#### 2. Graceful Degradation

```python
def adaptive_video_processing(video_path):
    """Adapt configuration based on video characteristics."""
    
    # Check video size
    video_size_mb = Path(video_path).stat().st_size / (1024 * 1024)
    
    if video_size_mb > 500:
        # Use optimized configuration for large videos
        config = VideoCountingConfig(
            target_frames=5,                     # Fewer frames
            confidence_threshold=0.4,            # Lower threshold
            max_processing_time_seconds=1.5,     # Faster processing
            enable_detailed_output=False         # Less output
        )
    else:
        # Use standard configuration
        config = VideoCountingConfig()
    
    service = VideoCountingService(config)
    return service.process_video(video_path)
```

## Performance Monitoring

### Service Statistics

```python
from services.video_service import VideoCountingService

service = VideoCountingService()

# Process some videos
results = service.batch_process_videos([
    "video1.mp4",
    "video2.mp4", 
    "video3.mp4"
])

# Get service status
status = service.get_service_status()

print("Service Statistics:")
print(f"  Total videos processed: {status['service_stats']['total_videos_processed']}")
print(f"  Successful processes: {status['service_stats']['successful_processes']}")
print(f"  Failed processes: {status['service_stats']['failed_processes']}")
print(f"  Average processing time: {status['service_stats']['average_processing_time']:.3f}s")
print(f"  Last processing time: {status['service_stats']['last_processing_time']:.3f}s")
```

### Performance Metrics

```python
# Get detailed performance metrics
result = service.process_video("video.mp4")

if result.success:
    print(f"Video: {result.video_name}")
    print(f"  Shrimp count: {result.shrimp_count}")
    print(f"  Processing time: {result.processing_time:.3f}s")
    print(f"  Frames processed: {result.frames_processed}")
    
    # Performance metrics
    if result.performance_metrics:
        perf = result.performance_metrics
        print(f"  Frames per second: {perf.get('frames_per_second', 0):.2f}")
        print(f"  Time per frame: {perf.get('time_per_frame', 0):.3f}s")
        print(f"  Performance requirement met: {perf.get('performance_requirement_met', False)}")
    
    # Pipeline statistics
    if result.pipeline_stats:
        stats = result.pipeline_stats
        print(f"  Total detections: {stats.get('total_detections', 'N/A')}")
        print(f"  Unique shrimp count: {stats.get('unique_shrimp_count', 'N/A')}")
```

### Performance Profiling

```python
import time
from services.video_service import VideoCountingService

def profile_service_performance(video_paths):
    """Profile service performance across multiple videos."""
    
    service = VideoCountingService()
    
    performance_data = {
        'total_videos': 0,
        'successful_videos': 0,
        'total_processing_time': 0.0,
        'average_processing_time': 0.0,
        'performance_requirement_met': 0,
        'component_times': {}
    }
    
    for video_path in video_paths:
        start_time = time.time()
        
        try:
            result = service.process_video(video_path)
            processing_time = time.time() - start_time
            
            performance_data['total_videos'] += 1
            
            if result.success:
                performance_data['successful_videos'] += 1
                performance_data['total_processing_time'] += processing_time
                
                if processing_time <= 2.0:
                    performance_data['performance_requirement_met'] += 1
                
                # Aggregate component times
                if result.pipeline_stats and 'component_times' in result.pipeline_stats:
                    for component, time_taken in result.pipeline_stats['component_times'].items():
                        if component not in performance_data['component_times']:
                            performance_data['component_times'][component] = []
                        performance_data['component_times'][component].append(time_taken)
        
        except Exception as e:
            print(f"Failed to process {video_path}: {e}")
    
    # Calculate averages
    if performance_data['successful_videos'] > 0:
        performance_data['average_processing_time'] = (
            performance_data['total_processing_time'] / 
            performance_data['successful_videos']
        )
    
    # Calculate average component times
    for component in performance_data['component_times']:
        times = performance_data['component_times'][component]
        performance_data['component_times'][component] = sum(times) / len(times)
    
    return performance_data
```

## Integration Examples

### Web API Integration

```python
from flask import Flask, request, jsonify
from services.video_service import VideoCountingService
import tempfile
import os

app = Flask(__name__)

# Initialize service once
service = VideoCountingService()

@app.route('/count-shrimp', methods=['POST'])
def count_shrimp():
    """API endpoint for shrimp counting."""
    
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    video_file = request.files['video']
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
        video_file.save(temp_file.name)
        temp_path = temp_file.name
    
    try:
        # Process video
        result = service.process_video(temp_path)
        
        # Return results
        return jsonify({
            'video_name': result.video_name,
            'shrimp_count': result.shrimp_count,
            'frames_processed': result.frames_processed,
            'processing_time': result.processing_time,
            'model_version': result.model_version,
            'success': result.success,
            'error_message': result.error_message
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
    finally:
        # Clean up temporary file
        if os.path.exists(temp_path):
            os.unlink(temp_path)

if __name__ == '__main__':
    app.run(debug=True)
```

### Batch Processing

```python
from pathlib import Path
from services.video_service import VideoCountingService
import csv

def batch_process_videos(video_directory, output_file="results.csv"):
    """Process multiple videos and save results."""
    
    # Get all video files
    video_dir = Path(video_directory)
    video_files = [
        f for f in video_dir.glob("*") 
        if f.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.wmv']
    ]
    
    # Initialize service
    service = VideoCountingService()
    
    results = []
    
    print(f"Processing {len(video_files)} videos...")
    
    for video_path in video_files:
        try:
            result = service.process_video(video_path)
            
            results.append({
                'video_file': video_path.name,
                'shrimp_count': result.shrimp_count,
                'frames_processed': result.frames_processed,
                'processing_time': result.processing_time,
                'model_version': result.model_version,
                'success': result.success,
                'error_message': result.error_message or ''
            })
            
            print(f"Processed {video_path.name}: {result.shrimp_count} shrimp")
            
        except Exception as e:
            print(f"Failed to process {video_path.name}: {e}")
            results.append({
                'video_file': video_path.name,
                'shrimp_count': 0,
                'frames_processed': 0,
                'processing_time': 0.0,
                'model_version': service.config.model_version,
                'success': False,
                'error_message': str(e)
            })
    
    # Save results to CSV
    with open(output_file, 'w', newline='') as csvfile:
        fieldnames = [
            'video_file', 'shrimp_count', 'frames_processed', 
            'processing_time', 'model_version', 'success', 'error_message'
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Results saved to {output_file}")
    return results
```

### Real-Time Processing

```python
import cv2
from services.video_service import VideoCountingService
import tempfile
import os

def real_time_shrimp_counting(camera_index=0):
    """Process live camera feed for real-time shrimp counting."""
    
    # Initialize service with real-time configuration
    config = VideoCountingConfig(
        target_frames=5,                   # Fast processing
        confidence_threshold=0.5,
        max_processing_time_seconds=1.0,
        enable_detailed_output=False
    )
    
    service = VideoCountingService(config)
    
    # Initialize camera
    cap = cv2.VideoCapture(camera_index)
    
    frame_buffer = []
    frame_count = 0
    current_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_buffer.append(frame)
        frame_count += 1
        
        # Process every N frames
        if len(frame_buffer) >= 10:
            # Save buffer to temporary video file
            temp_video_path = tempfile.mktemp(suffix='.mp4')
            
            try:
                # Write frames to temporary video
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                height, width = frame.shape[:2]
                out = cv2.VideoWriter(temp_video_path, fourcc, 30.0, (width, height))
                
                for f in frame_buffer:
                    out.write(f)
                
                out.release()
                
                # Process video
                result = service.process_video(temp_video_path)
                
                if result.success:
                    current_count = result.shrimp_count
                    print(f"Current count: {current_count}")
                
            except Exception as e:
                print(f"Processing error: {e}")
            
            finally:
                # Clean up temporary file
                if os.path.exists(temp_video_path):
                    os.unlink(temp_video_path)
            
            frame_buffer = []  # Clear buffer
        
        # Display current count on frame
        cv2.putText(frame, f"Shrimp: {current_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Real-time Shrimp Counting', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    service.cleanup()
```

### Configuration System Integration

```python
from services.video_service import create_video_counting_service_from_config
from core.config_loader import get_config

def create_service_from_system_config():
    """Create service using system configuration."""
    
    # Load system configuration
    config = get_config()
    
    # Create service from configuration
    service = create_video_counting_service_from_config(config)
    
    print("Service created from system configuration:")
    print(f"  Target frames: {service.config.target_frames}")
    print(f"  Model path: {service.config.model_path}")
    print(f"  Confidence threshold: {service.config.confidence_threshold}")
    print(f"  Max processing time: {service.config.max_processing_time_seconds}s")
    
    return service

# Usage
service = create_service_from_system_config()
result = service.process_video("video.mp4")
```

## API Reference

### VideoCountingService Class

#### Constructor

```python
VideoCountingService(config: Optional[VideoCountingConfig] = None)
```

#### Main Methods

##### process_video(video_path) -> VideoProcessingResult
Process a video file and return shrimp count results.

##### batch_process_videos(video_paths) -> List[VideoProcessingResult]
Process multiple videos in batch.

##### get_service_status() -> Dict[str, Any]
Get current service status and statistics.

##### cleanup() -> None
Clean up service resources.

##### reset() -> None
Reset service to initial state.

##### validate_model_availability() -> bool
Check if the detection model is available.

#### Context Manager

```python
with VideoCountingService() as service:
    result = service.process_video("video.mp4")
# Resources automatically cleaned up
```

### VideoProcessingResult Class

#### Properties

| Property | Type | Description |
|----------|------|-------------|
| `video_name` | str | Name of the processed video file |
| `shrimp_count` | int | Final shrimp count |
| `frames_processed` | int | Number of frames processed |
| `processing_time` | float | Total processing time in seconds |
| `model_version` | str | Version of the detection model used |
| `success` | bool | Whether processing succeeded |
| `error_message` | Optional[str] | Error message if processing failed |
| `video_path` | Optional[str] | Full path to the video file |
| `pipeline_stats` | Optional[Dict[str, Any]] | Detailed pipeline statistics |
| `performance_metrics` | Optional[Dict[str, Any]] | Performance metrics |

### Convenience Functions

#### count_shrimp_from_video(video_path, model_path="yolov8_shrimp.pt") -> Dict[str, Any]
Quick shrimp counting with default configuration.

#### create_video_counting_service_from_config(config_dict) -> VideoCountingService
Create service from configuration dictionary.

## Best Practices

### 1. Configuration Selection

```python
def select_service_configuration(scenario):
    """Select appropriate configuration based on scenario."""
    
    if scenario == 'real_time':
        return VideoCountingConfig(
            target_frames=5,
            confidence_threshold=0.4,
            max_processing_time_seconds=1.0,
            enable_detailed_output=False
        )
    
    elif scenario == 'high_precision':
        return VideoCountingConfig(
            target_frames=20,
            confidence_threshold=0.7,
            max_processing_time_seconds=3.0,
            enable_detailed_output=True
        )
    
    elif scenario == 'batch_processing':
        return VideoCountingConfig(
            target_frames=10,
            confidence_threshold=0.5,
            max_processing_time_seconds=2.0,
            enable_detailed_output=False
        )
    
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
```

### 2. Resource Management

```python
def managed_video_processing(video_paths):
    """Process videos with proper resource management."""
    
    # Use context manager for automatic cleanup
    with VideoCountingService() as service:
        results = []
        
        for video_path in video_paths:
            try:
                result = service.process_video(video_path)
                results.append(result)
                
                print(f"Processed {video_path}: {result.shrimp_count} shrimp")
                
            except Exception as e:
                print(f"Failed to process {video_path}: {e}")
                results.append(VideoProcessingResult(
                    video_name=Path(video_path).name,
                    shrimp_count=0,
                    frames_processed=0,
                    processing_time=0.0,
                    model_version=service.config.model_version,
                    success=False,
                    error_message=str(e)
                ))
    
    return results
```

### 3. Error Handling and Logging

```python
import logging
from services.video_service import VideoCountingService

def robust_video_processing(video_path):
    """Process video with comprehensive error handling."""
    
    logger = logging.getLogger(__name__)
    service = VideoCountingService()
    
    try:
        # Validate inputs
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Process video
        result = service.process_video(video_path)
        
        # Log results
        if result.success:
            logger.info(
                f"Successfully processed {result.video_name}: "
                f"{result.shrimp_count} shrimp in {result.processing_time:.3f}s"
            )
        else:
            logger.warning(
                f"Failed to process {result.video_name}: {result.error_message}"
            )
        
        return result
        
    except Exception as e:
        logger.error(f"Unexpected error processing {video_path}: {e}")
        raise
    
    finally:
        service.cleanup()
```

### 4. Performance Optimization

```python
def optimized_batch_processing(video_paths, batch_size=5):
    """Process videos in optimized batches."""
    
    results = []
    
    for i in range(0, len(video_paths), batch_size):
        batch = video_paths[i:i+batch_size]
        
        # Create new service for each batch to manage memory
        with VideoCountingService() as service:
            for video_path in batch:
                try:
                    result = service.process_video(video_path)
                    results.append(result)
                    
                    print(f"Processed {video_path}: {result.shrimp_count} shrimp")
                    
                except Exception as e:
                    print(f"Failed to process {video_path}: {e}")
                    results.append(VideoProcessingResult(
                        video_name=Path(video_path).name,
                        shrimp_count=0,
                        frames_processed=0,
                        processing_time=0.0,
                        model_version=service.config.model_version,
                        success=False,
                        error_message=str(e)
                    ))
    
    return results
```

### 5. Monitoring and Health Checks

```python
def monitor_service_health(service):
    """Monitor service health and performance."""
    
    status = service.get_service_status()
    
    # Check service health
    if not status['initialized']:
        print("⚠ Service not initialized")
        return False
    
    if not status['pipeline_active']:
        print("⚠ Pipeline not active")
        return False
    
    # Check performance metrics
    stats = status['service_stats']
    
    if stats['total_videos_processed'] > 0:
        success_rate = stats['successful_processes'] / stats['total_videos_processed']
        
        if success_rate < 0.8:
            print(f"⚠ Low success rate: {success_rate:.2%}")
        
        if stats['average_processing_time'] > 2.0:
            print(f"⚠ High average processing time: {stats['average_processing_time']:.3f}s")
    
    print("✓ Service health check passed")
    return True
```

## Troubleshooting

### Common Issues

#### 1. Video Processing Time Exceeds 2 Seconds

```python
# Problem: Processing takes too long
config = VideoCountingConfig(
    target_frames=20,  # Too many frames
    enable_detailed_output=True,  # Too much output
    confidence_threshold=0.3  # Too low threshold
)

# Solution: Optimize configuration
config = VideoCountingConfig(
    target_frames=8,  # Fewer frames
    enable_detailed_output=False,  # Less output
    confidence_threshold=0.5,  # Balanced threshold
    max_processing_time_seconds=2.0  # Performance requirement
)
```

#### 2. Model Loading Failures

```python
# Problem: Model file not found
config = VideoCountingConfig(
    model_path="non_existent_model.pt"
)

service = VideoCountingService(config)
result = service.process_video("video.mp4")

# Check model availability
if not service.validate_model_availability():
    print("Model file not found. Please check model_path configuration.")

# Solution: Verify model path
config = VideoCountingConfig(
    model_path="path/to/valid/model.pt"
)
```

#### 3. Video Format Not Supported

```python
# Problem: Unsupported video format
result = service.process_video("video.webm")  # Not in allowed formats

# Check error message
if "Unsupported video format" in result.error_message:
    print("Video format not supported. Use MP4, AVI, MOV, MKV, or WMV.")

# Solution: Convert video or update allowed formats
config = VideoCountingConfig(
    allowed_video_formats=('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.webm')
)
```

#### 4. Memory Issues with Large Videos

```python
# Problem: Video file too large
config = VideoCountingConfig(
    max_video_size_mb=500,  # Default limit
)

# Solution: Increase limit or use smaller videos
config = VideoCountingConfig(
    max_video_size_mb=1000,  # Larger limit
    target_frames=5,         # Fewer frames
    enable_detailed_output=False  # Less memory usage
)
```

#### 5. Service Statistics Not Updating

```python
# Problem: Statistics not being tracked
service = VideoCountingService()
result = service.process_video("video.mp4")

# Check if result was processed correctly
if result.success:
    status = service.get_service_status()
    stats = status['service_stats']
    
    print(f"Videos processed: {stats['total_videos_processed']}")
    print(f"Successful: {stats['successful_processes']}")
    print(f"Average time: {stats['average_processing_time']:.3f}s")
else:
    print(f"Processing failed: {result.error_message}")
```

### Debug Mode

```python
import logging

def enable_debug_mode():
    """Enable debug mode for troubleshooting."""
    
    # Enable debug logging
    logging.basicConfig(level=logging.DEBUG)
    
    # Create service with detailed output
    config = VideoCountingConfig(
        enable_detailed_output=True,
        enable_performance_monitoring=True
    )
    
    service = VideoCountingService(config)
    
    print("Debug mode enabled")
    print("Check logs for detailed processing information")
    
    return service

# Usage
service = enable_debug_mode()
result = service.process_video("video.mp4")
```

### Performance Profiling

```python
import cProfile
import pstats
from services.video_service import VideoCountingService

def profile_service_performance():
    """Profile service performance to identify bottlenecks."""
    
    service = VideoCountingService()
    
    # Profile processing
    profiler = cProfile.Profile()
    profiler.enable()
    
    try:
        result = service.process_video("test_video.mp4")
    finally:
        profiler.disable()
    
    # Analyze results
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Top 10 functions
    
    print(f"Processing result: {result}")
    
    # Identify bottlenecks
    if result.processing_time > 2.0:
        print("⚠ Performance bottleneck detected")
        print("Consider optimizing the slowest components shown above")
```

### Component Isolation Testing

```python
def test_service_components():
    """Test each service component separately."""
    
    service = VideoCountingService()
    
    # Test video validation
    try:
        result = service.process_video("test_video.mp4")
        print(f"✓ Video validation: {result.success}")
    except Exception as e:
        print(f"✗ Video validation failed: {e}")
    
    # Test pipeline initialization
    try:
        if service._initialize_pipeline():
            print("✓ Pipeline initialization: Success")
        else:
            print("✗ Pipeline initialization: Failed")
    except Exception as e:
        print(f"✗ Pipeline initialization error: {e}")
    
    # Test model availability
    try:
        if service.validate_model_availability():
            print("✓ Model availability: Available")
        else:
            print("✗ Model availability: Not available")
    except Exception as e:
        print(f"✗ Model availability check failed: {e}")
    
    # Test service statistics
    try:
        status = service.get_service_status()
        print(f"✓ Service statistics: Available")
        print(f"  Total videos: {status['service_stats']['total_videos_processed']}")
    except Exception as e:
        print(f"✗ Service statistics error: {e}")
```

## Conclusion

The VideoCountingService provides a comprehensive, production-ready interface for shrimp counting that handles all the complexity of video processing, validation, and result formatting. It offers:

**Key Features:**
- **Simple API** for easy integration
- **Comprehensive validation** of video inputs
- **Robust error handling** for all failure scenarios
- **Performance monitoring** with detailed statistics
- **Flexible configuration** for different use cases
- **Resource management** with automatic cleanup
- **Batch processing** capabilities
- **Real-time processing** support

**Performance Characteristics:**
- **Fast processing** with <2 second requirement on GPU
- **Memory efficient** with automatic resource management
- **Scalable** for processing multiple videos
- **Robust** handling of edge cases and errors

**Integration Options:**
- **Web API** for service deployment
- **Batch processing** for large-scale operations
- **Real-time processing** for live applications
- **Configuration system** integration
- **Context manager** for resource management

For more examples and detailed usage, see the `examples/video_counting_service_example.py` file in the project repository.