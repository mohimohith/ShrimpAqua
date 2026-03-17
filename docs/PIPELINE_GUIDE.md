# Shrimp Counting Pipeline - Documentation

This guide provides comprehensive documentation for the ShrimpCountingPipeline, which orchestrates all shrimp counting modules into a unified, production-ready system. The pipeline processes videos through frame extraction, image preprocessing, detection, tracking, duplicate removal, and temporal averaging to provide accurate shrimp counts.

## Overview

The ShrimpCountingPipeline is the main interface for the shrimp counting system, providing a complete end-to-end solution that processes videos and returns accurate shrimp counts. It integrates all previously built modules into a unified pipeline with comprehensive performance monitoring and error handling.

## Table of Contents

1. [Pipeline Architecture](#pipeline-architecture)
2. [Basic Usage](#basic-usage)
3. [Configuration Options](#configuration-options)
4. [Performance Optimization](#performance-optimization)
5. [Error Handling and Monitoring](#error-handling-and-monitoring)
6. [Integration Examples](#integration-examples)
7. [API Reference](#api-reference)
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

## Pipeline Architecture

### Complete Processing Flow

```
Video Input
    ↓
Frame Extraction (FrameExtractor)
    ↓
Image Preprocessing (ImagePreprocessor)
    ↓
YOLO Shrimp Detection (ShrimpDetectionModel)
    ↓
ByteTrack Shrimp Tracking (ShrimpTracker)
    ↓
Duplicate Shrimp Removal (DuplicateRemover)
    ↓
Temporal Averaging (TemporalAverager)
    ↓
Final Shrimp Count
```

### Pipeline Components

1. **FrameExtractor**: Extracts frames from video with configurable sampling
2. **ImagePreprocessor**: Preprocesses frames for optimal detection
3. **ShrimpDetectionModel**: Detects shrimp using YOLOv8 model
4. **ShrimpTracker**: Tracks shrimp across frames using ByteTrack
5. **DuplicateRemover**: Removes duplicate counts using tracking IDs
6. **TemporalAverager**: Stabilizes counts using temporal averaging

### Performance Requirements

- **Processing Time**: < 2 seconds on GPU
- **Accuracy**: High precision through multi-stage processing
- **Robustness**: Handles edge cases and detection inconsistencies
- **Scalability**: Supports batch processing and real-time applications

## Basic Usage

### Simple Pipeline Usage

```python
from counting.counting_pipeline import ShrimpCountingPipeline

# Create pipeline with default configuration
pipeline = ShrimpCountingPipeline()

# Process video
result = pipeline.count_shrimp("path/to/video.mp4")

# Get results
print(f"Shrimp count: {result['shrimp_count']}")
print(f"Processing time: {result['processing_time_seconds']:.3f}s")
print(f"Frames processed: {result['frames_processed']}")
```

### Quick Counting Function

```python
from counting.counting_pipeline import count_shrimp_quick

# Quick counting with default settings
result = count_shrimp_quick("path/to/video.mp4", model_path="yolov8_shrimp.pt")

print(f"Shrimp count: {result['shrimp_count']}")
print(f"Success: {result['success']}")
```

### Context Manager Usage

```python
from counting.counting_pipeline import ShrimpCountingPipeline

# Automatic cleanup with context manager
with ShrimpCountingPipeline() as pipeline:
    result = pipeline.count_shrimp("path/to/video.mp4")
    print(f"Shrimp count: {result['shrimp_count']}")

# Resources automatically cleaned up
```

## Configuration Options

### PipelineConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `target_frames` | int | 10 | Number of frames to extract from video |
| `frame_sampling_strategy` | str | 'uniform' | Frame sampling method |
| `target_size` | tuple | (640, 640) | Target image size for preprocessing |
| `normalize` | bool | True | Whether to normalize pixel values |
| `augment` | bool | False | Whether to apply data augmentation |
| `model_path` | str | "yolov8_shrimp.pt" | Path to detection model |
| `confidence_threshold` | float | 0.5 | Minimum confidence for detection |
| `iou_threshold` | float | 0.5 | IoU threshold for NMS |
| `track_buffer` | int | 30 | Tracking buffer size |
| `match_threshold` | float | 0.8 | Tracking match threshold |
| `minimum_track_length` | int | 3 | Minimum track length for valid shrimp |
| `minimum_average_confidence` | float | 0.5 | Minimum average confidence |
| `max_frame_gap` | int | 5 | Maximum gap in track continuity |
| `averaging_window_size` | int | 10 | Window size for temporal averaging |
| `averaging_method` | str | 'median' | Averaging method: 'average' or 'median' |
| `minimum_frames_for_averaging` | int | 3 | Minimum frames for averaging |
| `enable_performance_monitoring` | bool | True | Enable performance monitoring |
| `max_processing_time_seconds` | float | 2.0 | Maximum allowed processing time |
| `enable_detailed_output` | bool | True | Enable detailed output |
| `enable_frame_by_frame_logging` | bool | False | Enable per-frame logging |

### High-Performance Configuration

```python
from counting.counting_pipeline import PipelineConfig, ShrimpCountingPipeline

config = PipelineConfig(
    target_frames=15,                    # More frames for accuracy
    model_path="yolov8_shrimp.pt",       # Custom model path
    confidence_threshold=0.6,            # Higher confidence threshold
    track_buffer=30,                     # Standard tracking buffer
    minimum_track_length=4,              # Stricter duplicate removal
    averaging_window_size=12,            # Larger averaging window
    averaging_method='median',           # Robust averaging
    max_processing_time_seconds=2.0,     # Performance requirement
    enable_detailed_output=True,         # Full statistics
    enable_frame_by_frame_logging=False  # Reduce logging overhead
)

pipeline = ShrimpCountingPipeline(config)
```

### Real-Time Processing Configuration

```python
config = PipelineConfig(
    target_frames=5,                     # Fewer frames for speed
    model_path="yolov8_shrimp.pt",
    confidence_threshold=0.4,            # Lower threshold for sensitivity
    max_processing_time_seconds=1.0,     # Faster processing
    enable_detailed_output=False,        # Reduce output overhead
    enable_frame_by_frame_logging=False
)

pipeline = ShrimpCountingPipeline(config)
```

### High-Precision Configuration

```python
config = PipelineConfig(
    target_frames=20,                    # More frames for precision
    model_path="yolov8_shrimp.pt",
    confidence_threshold=0.7,            # Higher confidence
    minimum_track_length=5,              # Stricter filtering
    averaging_window_size=15,            # Larger window
    averaging_method='median',           # Robust to outliers
    max_processing_time_seconds=3.0,     # Allow more time
    enable_detailed_output=True,
    enable_frame_by_frame_logging=True
)

pipeline = ShrimpCountingPipeline(config)
```

## Performance Optimization

### Component Timing Analysis

The pipeline provides detailed timing for each component:

```python
result = pipeline.count_shrimp("video.mp4")

if 'component_times' in result:
    component_times = result['component_times']
    
    print("Component timing breakdown:")
    for component, time_taken in component_times.items():
        percentage = (time_taken / result['processing_time_seconds']) * 100
        print(f"  {component}: {time_taken:.3f}s ({percentage:.1f}%)")
```

### Performance Monitoring

```python
result = pipeline.count_shrimp("video.mp4")

if 'performance' in result:
    perf = result['performance']
    
    print(f"Performance metrics:")
    print(f"  Total processing time: {perf['total_processing_time_seconds']:.3f}s")
    print(f"  Frames per second: {perf['frames_per_second']:.2f}")
    print(f"  Time per frame: {perf['time_per_frame']:.3f}s")
    print(f"  Performance requirement met: {perf['performance_requirement_met']}")
```

### Optimization Strategies

#### 1. Frame Sampling Optimization

```python
# For long videos, use sparse sampling
config = PipelineConfig(
    target_frames=8,                     # Fewer frames
    frame_sampling_strategy='sparse'     # Spread frames across video
)
```

#### 2. Detection Optimization

```python
# Lower confidence threshold for faster processing
config = PipelineConfig(
    confidence_threshold=0.3,            # Lower threshold
    iou_threshold=0.7,                   # Higher IoU for faster NMS
)
```

#### 3. Tracking Optimization

```python
# Reduce tracking buffer for speed
config = PipelineConfig(
    track_buffer=15,                     # Smaller buffer
    match_threshold=0.6,                 # Lower match threshold
)
```

#### 4. Memory Optimization

```python
# Disable detailed logging for memory efficiency
config = PipelineConfig(
    enable_detailed_output=False,
    enable_frame_by_frame_logging=False,
    averaging_window_size=5              # Smaller window
)
```

## Error Handling and Monitoring

### Error Handling

```python
from counting.counting_pipeline import ShrimpCountingPipeline

pipeline = ShrimpCountingPipeline()

try:
    result = pipeline.count_shrimp("video.mp4")
    
    if result['success']:
        print(f"Shrimp count: {result['shrimp_count']}")
    else:
        print(f"Processing failed: {result.get('error', 'Unknown error')}")
        
except FileNotFoundError as e:
    print(f"Video file not found: {e}")
except Exception as e:
    print(f"Processing error: {e}")
```

### Pipeline Status Monitoring

```python
# Get current pipeline status
status = pipeline.get_pipeline_status()

print(f"Pipeline status:")
print(f"  Components initialized: {status['components_initialized']}")
print(f"  Frames processed: {status['frames_processed']}")
print(f"  Total detections: {status['total_detections']}")
print(f"  Unique shrimp count: {status['unique_shrimp_count']}")
print(f"  Total processing time: {status['total_processing_time']:.3f}s")
```

### Component Health Monitoring

```python
# Monitor individual component health
if 'statistics' in result:
    stats = result['statistics']
    
    # Check detection statistics
    if 'detection' in stats:
        detection_stats = stats['detection']
        print(f"Detection stats: {detection_stats}")
    
    # Check tracking statistics
    if 'tracking' in stats:
        tracking_stats = stats['tracking']
        print(f"Tracking stats: {tracking_stats}")
    
    # Check duplicate removal statistics
    if 'duplicate_removal' in stats:
        duplicate_stats = stats['duplicate_removal']
        print(f"Duplicate removal stats: {duplicate_stats}")
    
    # Check temporal averaging statistics
    if 'temporal_averaging' in stats:
        temporal_stats = stats['temporal_averaging']
        print(f"Temporal averaging stats: {temporal_stats}")
```

## Integration Examples

### Batch Processing

```python
from counting.counting_pipeline import ShrimpCountingPipeline
from pathlib import Path

def batch_process_videos(video_files, output_file="results.csv"):
    """Process multiple videos and save results."""
    
    config = PipelineConfig(
        target_frames=10,
        max_processing_time_seconds=2.0,
        enable_detailed_output=False
    )
    
    pipeline = ShrimpCountingPipeline(config)
    
    results = []
    
    for video_path in video_files:
        try:
            result = pipeline.count_shrimp(video_path)
            
            results.append({
                'video_file': video_path.name,
                'shrimp_count': result['shrimp_count'],
                'processing_time': result['processing_time_seconds'],
                'frames_processed': result['frames_processed'],
                'success': result['success']
            })
            
            print(f"Processed {video_path.name}: {result['shrimp_count']} shrimp")
            
        except Exception as e:
            print(f"Failed to process {video_path.name}: {e}")
            results.append({
                'video_file': video_path.name,
                'shrimp_count': 0,
                'processing_time': 0.0,
                'frames_processed': 0,
                'success': False,
                'error': str(e)
            })
    
    # Save results
    import csv
    with open(output_file, 'w', newline='') as csvfile:
        fieldnames = ['video_file', 'shrimp_count', 'processing_time', 
                     'frames_processed', 'success', 'error']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    return results
```

### Real-Time Processing

```python
import cv2
from counting.counting_pipeline import ShrimpCountingPipeline

def real_time_shrimp_counting(camera_index=0):
    """Process live camera feed for real-time shrimp counting."""
    
    config = PipelineConfig(
        target_frames=5,                   # Fast processing
        model_path="yolov8_shrimp.pt",
        confidence_threshold=0.5,
        max_processing_time_seconds=1.0,
        enable_detailed_output=False
    )
    
    pipeline = ShrimpCountingPipeline(config)
    
    # Initialize camera
    cap = cv2.VideoCapture(camera_index)
    
    frame_buffer = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_buffer.append(frame)
        frame_count += 1
        
        # Process every N frames
        if len(frame_buffer) >= 10:
            # Process buffer
            try:
                # Note: In real implementation, you'd need to save buffer to temp video
                # or implement direct frame processing
                result = pipeline.count_shrimp("temp_video.mp4")
                
                # Display results
                cv2.putText(frame, f"Shrimp: {result['shrimp_count']}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                print(f"Current count: {result['shrimp_count']}")
                
            except Exception as e:
                print(f"Processing error: {e}")
            
            frame_buffer = []  # Clear buffer
        
        cv2.imshow('Real-time Shrimp Counting', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pipeline.cleanup()
```

### Web API Integration

```python
from flask import Flask, request, jsonify
from counting.counting_pipeline import ShrimpCountingPipeline
import tempfile
import os

app = Flask(__name__)

# Initialize pipeline once
pipeline = ShrimpCountingPipeline()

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
        result = pipeline.count_shrimp(temp_path)
        
        # Return results
        return jsonify({
            'shrimp_count': result['shrimp_count'],
            'processing_time': result['processing_time_seconds'],
            'frames_processed': result['frames_processed'],
            'success': result['success']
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

### Configuration System Integration

```python
from core.config_loader import get_config
from counting.counting_pipeline import create_pipeline_from_config

def create_pipeline_from_system_config():
    """Create pipeline using system configuration."""
    
    # Load system configuration
    config = get_config()
    
    # Create pipeline from configuration
    pipeline = create_pipeline_from_config(config)
    
    print("Pipeline created from system configuration:")
    print(f"  Target frames: {pipeline.config.target_frames}")
    print(f"  Model path: {pipeline.config.model_path}")
    print(f"  Confidence threshold: {pipeline.config.confidence_threshold}")
    
    return pipeline

# Usage
pipeline = create_pipeline_from_system_config()
result = pipeline.count_shrimp("video.mp4")
```

## API Reference

### ShrimpCountingPipeline Class

#### Constructor

```python
ShrimpCountingPipeline(config: Optional[PipelineConfig] = None)
```

#### Main Methods

##### count_shrimp(video_path) -> Dict[str, Any]
Process video and return shrimp count with statistics.

##### initialize_components() -> bool
Initialize all pipeline components.

##### cleanup() -> None
Clean up pipeline resources.

##### reset() -> None
Reset pipeline to initial state.

##### get_pipeline_status() -> Dict[str, Any]
Get current pipeline status.

#### Context Manager

```python
with ShrimpCountingPipeline() as pipeline:
    result = pipeline.count_shrimp("video.mp4")
# Resources automatically cleaned up
```

### Convenience Functions

#### count_shrimp_quick(video_path, model_path="yolov8_shrimp.pt") -> Dict[str, Any]
Quick shrimp counting with default configuration.

#### create_pipeline_from_config(config_dict) -> ShrimpCountingPipeline
Create pipeline from configuration dictionary.

### Result Dictionary Structure

```python
{
    'shrimp_count': int,                    # Final shrimp count
    'frames_processed': int,                # Number of frames processed
    'processing_time_seconds': float,       # Total processing time
    'success': bool,                        # Whether processing succeeded
    'video_path': str,                      # Input video path
    
    # Optional detailed output
    'statistics': {
        'total_detections': int,            # Total detections across all frames
        'unique_shrimp_count': int,         # Unique shrimp count
        'component_times': {                # Time spent in each component
            'frame_extraction': float,
            'preprocessing': float,
            'detection': float,
            'tracking': float,
            'duplicate_removal': float,
            'temporal_averaging': float,
            'component_initialization': float
        }
    },
    
    'performance': {
        'total_processing_time_seconds': float,
        'frames_per_second': float,
        'time_per_frame': float,
        'performance_requirement_met': bool,
        'component_efficiency': {           # Percentage of time per component
            'frame_extraction': float,
            'preprocessing': float,
            'detection': float,
            'tracking': float,
            'duplicate_removal': float,
            'temporal_averaging': float
        }
    }
}
```

## Best Practices

### 1. Configuration Selection

```python
def select_configuration(scenario):
    """Select appropriate configuration based on scenario."""
    
    if scenario == 'real_time':
        return PipelineConfig(
            target_frames=5,
            confidence_threshold=0.4,
            max_processing_time_seconds=1.0,
            enable_detailed_output=False
        )
    
    elif scenario == 'high_precision':
        return PipelineConfig(
            target_frames=20,
            confidence_threshold=0.7,
            minimum_track_length=5,
            averaging_window_size=15,
            max_processing_time_seconds=3.0,
            enable_detailed_output=True
        )
    
    elif scenario == 'balanced':
        return PipelineConfig(
            target_frames=10,
            confidence_threshold=0.5,
            max_processing_time_seconds=2.0,
            enable_detailed_output=True
        )
    
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
```

### 2. Error Handling

```python
def robust_shrimp_counting(video_path, max_retries=3):
    """Robust shrimp counting with retry logic."""
    
    config = PipelineConfig(
        target_frames=10,
        max_processing_time_seconds=2.0
    )
    
    pipeline = ShrimpCountingPipeline(config)
    
    for attempt in range(max_retries):
        try:
            result = pipeline.count_shrimp(video_path)
            
            if result['success'] and result['processing_time_seconds'] <= 2.0:
                return result
            
            print(f"Attempt {attempt + 1} failed or too slow")
            
        except Exception as e:
            print(f"Attempt {attempt + 1} error: {e}")
    
    # Return error result if all attempts failed
    return {
        'shrimp_count': 0,
        'frames_processed': 0,
        'processing_time_seconds': 0.0,
        'success': False,
        'error': f'Failed after {max_retries} attempts'
    }
```

### 3. Performance Monitoring

```python
def monitor_pipeline_performance(video_paths):
    """Monitor pipeline performance across multiple videos."""
    
    config = PipelineConfig(
        target_frames=10,
        max_processing_time_seconds=2.0
    )
    
    pipeline = ShrimpCountingPipeline(config)
    
    performance_metrics = {
        'total_videos': 0,
        'successful_videos': 0,
        'total_processing_time': 0.0,
        'average_processing_time': 0.0,
        'performance_requirement_met': 0,
        'component_times': {}
    }
    
    for video_path in video_paths:
        try:
            result = pipeline.count_shrimp(video_path)
            
            performance_metrics['total_videos'] += 1
            
            if result['success']:
                performance_metrics['successful_videos'] += 1
                performance_metrics['total_processing_time'] += result['processing_time_seconds']
                
                if result['processing_time_seconds'] <= 2.0:
                    performance_metrics['performance_requirement_met'] += 1
                
                # Aggregate component times
                if 'component_times' in result:
                    for component, time_taken in result['component_times'].items():
                        if component not in performance_metrics['component_times']:
                            performance_metrics['component_times'][component] = []
                        performance_metrics['component_times'][component].append(time_taken)
        
        except Exception as e:
            print(f"Failed to process {video_path}: {e}")
    
    # Calculate averages
    if performance_metrics['successful_videos'] > 0:
        performance_metrics['average_processing_time'] = (
            performance_metrics['total_processing_time'] / 
            performance_metrics['successful_videos']
        )
    
    # Calculate average component times
    for component in performance_metrics['component_times']:
        times = performance_metrics['component_times'][component]
        performance_metrics['component_times'][component] = sum(times) / len(times)
    
    return performance_metrics
```

### 4. Memory Management

```python
def memory_efficient_batch_processing(video_paths, batch_size=5):
    """Process videos in batches to manage memory usage."""
    
    config = PipelineConfig(
        target_frames=10,
        max_processing_time_seconds=2.0,
        enable_detailed_output=False
    )
    
    results = []
    
    for i in range(0, len(video_paths), batch_size):
        batch = video_paths[i:i+batch_size]
        
        # Create new pipeline for each batch
        pipeline = ShrimpCountingPipeline(config)
        
        try:
            for video_path in batch:
                result = pipeline.count_shrimp(video_path)
                results.append(result)
                
                print(f"Processed {video_path}: {result['shrimp_count']} shrimp")
        
        finally:
            # Clean up pipeline after each batch
            pipeline.cleanup()
    
    return results
```

### 5. Configuration Validation

```python
def validate_pipeline_configuration(config):
    """Validate pipeline configuration before use."""
    
    errors = []
    
    # Check required parameters
    if config.target_frames < 1:
        errors.append("target_frames must be >= 1")
    
    if not (0.0 <= config.confidence_threshold <= 1.0):
        errors.append("confidence_threshold must be between 0.0 and 1.0")
    
    if config.max_processing_time_seconds <= 0:
        errors.append("max_processing_time_seconds must be > 0")
    
    # Check performance constraints
    if config.target_frames > 50:
        print("Warning: Large target_frames may exceed processing time limit")
    
    if config.confidence_threshold > 0.8:
        print("Warning: High confidence threshold may reduce detection accuracy")
    
    if errors:
        raise ValueError(f"Invalid configuration: {'; '.join(errors)}")
    
    return True
```

## Troubleshooting

### Common Issues

#### 1. Processing Time Exceeds 2 Seconds

```python
# Problem: Processing takes too long
config = PipelineConfig(
    target_frames=20,  # Too many frames
    enable_detailed_output=True,  # Too much output
    enable_frame_by_frame_logging=True  # Too much logging
)

# Solution: Optimize configuration
config = PipelineConfig(
    target_frames=8,  # Fewer frames
    enable_detailed_output=False,  # Less output
    enable_frame_by_frame_logging=False,  # Less logging
    confidence_threshold=0.4  # Faster detection
)
```

#### 2. Low Detection Accuracy

```python
# Problem: Missing shrimp detections
config = PipelineConfig(
    confidence_threshold=0.8,  # Too high threshold
    target_size=(320, 320)  # Too small resolution
)

# Solution: Optimize for accuracy
config = PipelineConfig(
    confidence_threshold=0.3,  # Lower threshold
    target_size=(640, 640),  # Higher resolution
    augment=True  # Enable augmentation
)
```

#### 3. High False Positive Rate

```python
# Problem: Too many false detections
config = PipelineConfig(
    confidence_threshold=0.3,  # Too low threshold
    iou_threshold=0.3  # Too low IoU
)

# Solution: Stricter filtering
config = PipelineConfig(
    confidence_threshold=0.7,  # Higher threshold
    iou_threshold=0.7,  # Higher IoU
    minimum_track_length=5  # Longer tracks required
)
```

#### 4. Memory Issues with Large Videos

```python
# Problem: Memory usage too high
config = PipelineConfig(
    target_frames=50,  # Too many frames
    enable_detailed_output=True,  # Too much data
    averaging_window_size=20  # Large window
)

# Solution: Memory optimization
config = PipelineConfig(
    target_frames=8,  # Fewer frames
    enable_detailed_output=False,  # Less data
    averaging_window_size=5,  # Smaller window
    enable_frame_by_frame_logging=False  # Less logging
)
```

### Performance Profiling

```python
import cProfile
import pstats

def profile_pipeline_performance():
    """Profile pipeline performance to identify bottlenecks."""
    
    pipeline = ShrimpCountingPipeline()
    
    # Profile processing
    profiler = cProfile.Profile()
    profiler.enable()
    
    try:
        result = pipeline.count_shrimp("test_video.mp4")
    finally:
        profiler.disable()
    
    # Analyze results
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Top 10 functions
    
    print(f"Processing result: {result}")
    
    # Identify bottlenecks
    if result['processing_time_seconds'] > 2.0:
        print("⚠ Performance bottleneck detected")
        print("Consider optimizing the slowest components shown above")
```

### Debug Mode

```python
def enable_debug_mode(pipeline):
    """Enable debug mode for troubleshooting."""
    
    # Enable detailed logging
    import logging
    logging.basicConfig(level=logging.DEBUG)
    
    # Enable frame-by-frame logging
    pipeline.config.enable_frame_by_frame_logging = True
    
    # Enable detailed output
    pipeline.config.enable_detailed_output = True
    
    print("Debug mode enabled")
    print("Check logs for detailed processing information")

# Usage
pipeline = ShrimpCountingPipeline()
enable_debug_mode(pipeline)
result = pipeline.count_shrimp("video.mp4")
```

### Component Isolation Testing

```python
def test_pipeline_components_separately():
    """Test each pipeline component separately to isolate issues."""
    
    # Test frame extraction
    try:
        from preprocessing.frame_extractor import FrameExtractor
        extractor = FrameExtractor(target_frames=10)
        frames = extractor.extract_frames("test_video.mp4")
        print(f"✓ Frame extraction: {len(frames)} frames")
    except Exception as e:
        print(f"✗ Frame extraction failed: {e}")
    
    # Test detection
    try:
        from model.inference import ShrimpDetectionModel
        detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
        detector.load_model()
        detections = detector.predict_single(frames[0], return_format='dict')
        print(f"✓ Detection: {len(detections)} detections")
    except Exception as e:
        print(f"✗ Detection failed: {e}")
    
    # Test tracking
    try:
        from tracking.bytetrack_wrapper import ShrimpTracker
        tracker = ShrimpTracker()
        tracker.initialize_tracker()
        tracks = tracker.update_tracks(detections, 0)
        print(f"✓ Tracking: {len(tracks)} tracks")
    except Exception as e:
        print(f"✗ Tracking failed: {e}")
    
    # Test duplicate removal
    try:
        from counting.duplicate_removal import DuplicateRemover
        remover = DuplicateRemover()
        remover.update_tracks(tracks, 0)
        unique_count = remover.get_unique_count()
        print(f"✓ Duplicate removal: {unique_count} unique")
    except Exception as e:
        print(f"✗ Duplicate removal failed: {e}")
    
    # Test temporal averaging
    try:
        from counting.temporal_averaging import TemporalAverager
        averager = TemporalAverager()
        averager.add_frame_count(unique_count)
        stabilized_count = averager.get_stabilized_count()
        print(f"✓ Temporal averaging: {stabilized_count} stabilized")
    except Exception as e:
        print(f"✗ Temporal averaging failed: {e}")
```

## Conclusion

The ShrimpCountingPipeline provides a comprehensive, production-ready solution for shrimp counting that integrates all previously built modules into a unified system. It offers:

**Key Features:**
- **Complete pipeline integration** of all shrimp counting modules
- **Performance optimization** with <2 second processing requirement
- **Comprehensive error handling** and monitoring
- **Flexible configuration** for different scenarios
- **Batch processing** and real-time capabilities
- **Detailed statistics** and performance metrics

**Performance Characteristics:**
- **Real-time capable** with configurable performance settings
- **Memory efficient** with automatic resource management
- **Scalable** for processing multiple videos
- **Robust** handling of edge cases and detection inconsistencies

**Integration Options:**
- **Simple API** for basic usage
- **Advanced configuration** for optimization
- **Web API integration** for service deployment
- **Batch processing** for large-scale operations
- **Real-time processing** for live applications

For more examples and detailed usage, see the `examples/shrimp_counting_pipeline_example.py` file in the project repository.