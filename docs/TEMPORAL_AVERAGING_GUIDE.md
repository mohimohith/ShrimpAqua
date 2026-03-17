# Temporal Averaging for Shrimp Counting - Documentation

This guide provides comprehensive documentation for the TemporalAverager module that stabilizes shrimp counts across multiple frames using temporal averaging techniques. It helps mitigate detection model inconsistencies and provides more reliable final counts through moving averages and median calculations.

## Overview

The TemporalAverager is a production-ready module that addresses the problem of detection model inconsistencies by using temporal averaging to stabilize shrimp counts across multiple frames. It provides configurable averaging methods, outlier detection, and comprehensive monitoring to ensure reliable final counts.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Configuration Options](#configuration-options)
3. [Averaging Methods](#averaging-methods)
4. [Outlier Detection](#outlier-detection)
5. [Convergence Monitoring](#convergence-monitoring)
6. [Performance Optimization](#performance-optimization)
7. [Integration with Shrimp Counting System](#integration-with-shrimp-counting-system)
8. [API Reference](#api-reference)
9. [Best Practices](#best-practices)
10. [Troubleshooting](#troubleshooting)

## Basic Usage

### Simple Temporal Averaging

```python
from counting.temporal_averaging import TemporalAverager

# Create averager with default configuration
averager = TemporalAverager()

# Add frame counts from shrimp detection
frame_counts = [480, 492, 487, 495, 490]

for count in frame_counts:
    result = averager.add_frame_count(count)
    if result['success']:
        print(f"Added count {count}")

# Get stabilized count using configured method (default: median)
stabilized_count = averager.get_stabilized_count()
print(f"Stabilized count: {stabilized_count}")

# Get individual methods
average_count = averager.get_average_count()
median_count = averager.get_median_count()

print(f"Average: {average_count}")
print(f"Median: {median_count}")
```

### Example with Real Data

```python
# Example frame counts from shrimp detection
frame_counts = [480, 492, 487, 495, 490, 485, 493, 488, 491, 489]

averager = TemporalAverager()

for count in frame_counts:
    averager.add_frame_count(count)

# Results
stabilized = averager.get_stabilized_count()  # 489.0 (median)
average = averager.get_average_count()        # 489.0
median = averager.get_median_count()          # 489.0

print(f"Final stabilized count: {stabilized}")
```

### Convenience Functions

```python
from counting.temporal_averaging import calculate_temporal_average, stabilize_shrimp_count

# Quick calculation
frame_counts = [480, 492, 487, 495, 490]
result = calculate_temporal_average(frame_counts, averaging_method='median')
print(f"Temporal average: {result}")  # 489.0

# Complete stabilization with statistics
result = stabilize_shrimp_count(frame_counts)
print(f"Stabilized count: {result['stabilized_count']}")
print(f"Success: {result['success']}")
print(f"Statistics: {result['statistics']}")
```

## Configuration Options

### Core Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `averaging_window_size` | int | 10 | Size of moving window for averaging |
| `averaging_method` | str | 'median' | Method: 'average' or 'median' |
| `minimum_frames_for_averaging` | int | 3 | Minimum frames required for calculation |
| `enable_outlier_detection` | bool | True | Enable outlier detection and removal |
| `outlier_threshold` | float | 2.0 | Outlier threshold in standard deviations |
| `enable_frame_logging` | bool | True | Enable logging of individual frame counts |

### Advanced Configuration

```python
from counting.temporal_averaging import TemporalAveragingConfig

# High-precision configuration
config = TemporalAveragingConfig(
    averaging_window_size=15,          # Larger window for stability
    averaging_method='median',         # Robust to outliers
    minimum_frames_for_averaging=5,    # Require more data
    enable_outlier_detection=True,     # Remove outliers
    outlier_threshold=1.5,             # Stricter outlier detection
    enable_frame_logging=True          # Log all frame counts
)

averager = TemporalAverager(config)

# Real-time processing configuration
config = TemporalAveragingConfig(
    averaging_window_size=5,           # Smaller window for speed
    averaging_method='average',        # Faster calculation
    minimum_frames_for_averaging=3,    # Quick start
    enable_outlier_detection=False,    # Disable for speed
    enable_frame_logging=False         # Reduce logging overhead
)

averager = TemporalAverager(config)
```

### Dynamic Configuration Updates

```python
# Update configuration during runtime
averager.set_config(TemporalAveragingConfig(
    averaging_window_size=12,
    averaging_method='average',
    minimum_frames_for_averaging=4
))

# Configuration changes are applied immediately
# Buffer is resized if window size changes
```

## Averaging Methods

### 1. Moving Average

The moving average calculates the arithmetic mean of counts within the current window:

```python
# Example with window size 5
frame_counts = [480, 492, 487, 495, 490]
# Average = (480 + 492 + 487 + 495 + 490) / 5 = 488.8

averager = TemporalAverager(
    config=TemporalAveragingConfig(
        averaging_method='average',
        averaging_window_size=5
    )
)

for count in frame_counts:
    averager.add_frame_count(count)

result = averager.get_average_count()  # 488.8
```

**Pros:**
- Smooth results
- Good for stable counts
- Mathematically intuitive

**Cons:**
- Sensitive to outliers
- Can be skewed by extreme values

### 2. Median Calculation

The median finds the middle value in the sorted window of counts:

```python
# Example with window size 5
frame_counts = [480, 492, 487, 495, 490]
# Sorted: [480, 487, 490, 492, 495]
# Median = 490

averager = TemporalAverager(
    config=TemporalAveragingConfig(
        averaging_method='median',
        averaging_window_size=5
    )
)

for count in frame_counts:
    averager.add_frame_count(count)

result = averager.get_median_count()  # 490
```

**Pros:**
- Robust to outliers
- Stable results
- Less affected by extreme values

**Cons:**
- Less smooth than average
- May not reflect gradual trends

### 3. Method Selection Guidelines

```python
# Choose method based on data characteristics

# For stable counts with minimal outliers
config = TemporalAveragingConfig(
    averaging_method='average',
    enable_outlier_detection=False
)

# For counts with frequent outliers
config = TemporalAveragingConfig(
    averaging_method='median',
    enable_outlier_detection=True
)

# For real-time applications
config = TemporalAveragingConfig(
    averaging_method='average',
    averaging_window_size=3,
    enable_outlier_detection=False
)
```

## Outlier Detection

### Standard Deviation Method

The outlier detection uses standard deviation to identify and remove extreme values:

```python
# Example with outliers
frame_counts = [500, 505, 495, 502, 498, 100, 900, 501, 499, 503]

averager = TemporalAverager(
    config=TemporalAveragingConfig(
        averaging_method='median',
        enable_outlier_detection=True,
        outlier_threshold=2.0
    )
)

for count in frame_counts:
    averager.add_frame_count(count)

# Outliers (100, 900) are detected and removed
stabilized_count = averager.get_stabilized_count()
stats = averager.get_statistics()

print(f"Stabilized count: {stabilized_count}")
print(f"Outliers removed: {stats['outliers_removed']}")
```

### Outlier Threshold Configuration

```python
# Stricter outlier detection (removes more values)
config = TemporalAveragingConfig(
    outlier_threshold=1.5,  # Lower threshold = stricter
    enable_outlier_detection=True
)

# More lenient outlier detection (removes fewer values)
config = TemporalAveragingConfig(
    outlier_threshold=3.0,  # Higher threshold = more lenient
    enable_outlier_detection=True
)

# Disable outlier detection
config = TemporalAveragingConfig(
    enable_outlier_detection=False
)
```

### Outlier Detection Logic

```python
def _remove_outliers(self, counts: List[float]) -> List[float]:
    """Remove outliers using standard deviation method."""
    if len(counts) < 3:
        return counts
    
    mean = statistics.mean(counts)
    stdev = statistics.stdev(counts) if len(counts) > 1 else 0
    
    # Filter out outliers
    threshold = self.config.outlier_threshold * stdev
    filtered_counts = [
        count for count in counts
        if abs(count - mean) <= threshold
    ]
    
    # Safety check: don't remove too many counts
    if len(filtered_counts) < max(3, len(counts) // 2):
        return counts  # Keep original if too many removed
    
    return filtered_counts
```

## Convergence Monitoring

### Convergence Status

The TemporalAverager monitors convergence to determine when the count has stabilized:

```python
averager = TemporalAverager()

# Add frame counts
for i in range(20):
    count = 500 + random.uniform(-10, 10)
    averager.add_frame_count(count)

# Check convergence
convergence = averager.get_convergence_status()

print(f"Converged: {convergence['converged']}")
print(f"Reason: {convergence.get('reason', 'N/A')}")

if convergence['converged']:
    print(f"Stability score: {convergence['stability_score']:.3f}")
    print(f"Recent average: {convergence['recent_average']:.2f}")
```

### Convergence Criteria

The convergence algorithm uses these criteria:

1. **Minimum frames**: At least `minimum_frames_for_averaging` frames processed
2. **Variance analysis**: Recent counts show low variance
3. **Stability threshold**: Coefficient of variation < 5%

```python
def get_convergence_status(self) -> Dict[str, Any]:
    """Get convergence status of the temporal averaging."""
    if len(self.frame_counts) < self.config.minimum_frames_for_averaging:
        return {
            'converged': False,
            'reason': 'insufficient_data',
            'frames_needed': self.config.minimum_frames_for_averaging - len(self.frame_counts)
        }
    
    # Calculate recent trend and variance
    recent_counts = counts[-5:] if len(counts) >= 5 else counts
    recent_mean = statistics.mean(recent_counts)
    recent_stdev = statistics.stdev(recent_counts) if len(recent_counts) > 1 else 0
    
    # Check convergence criteria
    cv_threshold = 0.05  # 5% coefficient of variation
    if recent_stdev / recent_mean < cv_threshold:
        return {
            'converged': True,
            'stability_score': 1.0 - (recent_stdev / recent_mean),
            'recent_average': recent_mean,
            'recent_variance': recent_stdev
        }
    else:
        return {
            'converged': False,
            'reason': 'high_variance',
            'stability_score': 1.0 - (recent_stdev / recent_mean),
            'recent_average': recent_mean,
            'recent_variance': recent_stdev
        }
```

### Data Quality Assessment

The system assesses data quality based on coefficient of variation:

```python
def _assess_data_quality(self) -> str:
    """Assess the quality of the current data."""
    if len(self.frame_counts) < self.config.minimum_frames_for_averaging:
        return "insufficient_data"
    
    if len(self.frame_counts) < self.config.averaging_window_size:
        return "partial_window"
    
    # Calculate coefficient of variation
    counts = list(self.frame_counts)
    mean = statistics.mean(counts)
    cv = statistics.stdev(counts) / mean if len(counts) > 1 else 0
    
    if cv < 0.05:      # Less than 5% variation
        return "excellent"
    elif cv < 0.10:     # Less than 10% variation
        return "good"
    elif cv < 0.20:     # Less than 20% variation
        return "fair"
    else:
        return "poor"
```

## Performance Optimization

### Memory Management

```python
# Automatic memory management with deque
averager = TemporalAverager(
    config=TemporalAveragingConfig(
        averaging_window_size=100  # Large window
    )
)

# Process many frames
for i in range(1000):
    count = 500 + random.uniform(-20, 20)
    averager.add_frame_count(count)
    
    # Memory is automatically managed
    # Only last 100 frames are kept in memory

# Get statistics
stats = averager.get_statistics()
print(f"Memory efficient: {stats['current_window_size']} frames in buffer")
```

### Processing Efficiency

```python
# Monitor processing performance
import time

averager = TemporalAverager()

start_time = time.time()

# Process large sequence
frame_counts = [500 + random.uniform(-10, 10) for _ in range(1000)]

for count in frame_counts:
    averager.add_frame_count(count)

total_time = time.time() - start_time
throughput = len(frame_counts) / total_time

print(f"Processing time: {total_time:.3f}s")
print(f"Throughput: {throughput:.1f} frames/second")

# Get processing statistics
stats = averager.get_statistics()
print(f"Processing efficiency: {stats['processing_time']:.3f}s")
```

### Window Size Optimization

```python
# Optimize window size for different scenarios

# Fast processing (small window)
config = TemporalAveragingConfig(
    averaging_window_size=5,      # Fast updates
    averaging_method='average',   # Quick calculation
    enable_outlier_detection=False # Skip outlier detection
)

# High precision (large window)
config = TemporalAveragingConfig(
    averaging_window_size=30,     # More data for stability
    averaging_method='median',    # Robust to outliers
    enable_outlier_detection=True # Remove outliers
)

# Balanced (medium window)
config = TemporalAveragingConfig(
    averaging_window_size=15,     # Good balance
    averaging_method='median',    # Robust
    enable_outlier_detection=True # Quality control
)
```

## Integration with Shrimp Counting System

### Pipeline Integration

```python
from preprocessing.frame_extractor import FrameExtractor
from model.inference import ShrimpDetectionModel
from tracking.bytetrack_wrapper import ShrimpTracker
from counting.duplicate_removal import DuplicateRemover
from counting.temporal_averaging import TemporalAverager

def process_video_with_temporal_averaging(video_path):
    """Complete shrimp counting pipeline with temporal averaging."""
    
    # 1. Extract frames
    extractor = FrameExtractor(target_frames=100)
    frames = extractor.extract_frames(video_path)
    
    # 2. Initialize components
    detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
    detector.load_model()
    
    tracker = ShrimpTracker(min_confidence_threshold=0.5)
    tracker.initialize_tracker()
    
    duplicate_remover = DuplicateRemover()
    
    temporal_averager = TemporalAverager(
        config=TemporalAveragingConfig(
            averaging_window_size=10,
            averaging_method='median',
            minimum_frames_for_averaging=5,
            enable_outlier_detection=True
        )
    )
    
    # 3. Process pipeline
    for frame_id, frame in enumerate(frames):
        # Detect shrimp
        detections = detector.predict_single(frame, return_format='dict')
        
        # Track shrimp
        tracks = tracker.update_tracks(detections, frame_id)
        
        # Remove duplicates
        duplicate_remover.update_tracks(tracks, frame_id)
        
        # Get unique count for this frame
        unique_count = duplicate_remover.get_unique_count()
        
        # Add to temporal averaging
        temporal_averager.add_frame_count(unique_count)
        
        # Optional: Get current stabilized count
        current_stabilized = temporal_averager.get_stabilized_count()
        if current_stabilized:
            print(f"Frame {frame_id}: Current stabilized count: {current_stabilized}")
    
    # 4. Get final results
    final_count = temporal_averager.get_stabilized_count()
    statistics = temporal_averager.get_statistics()
    convergence = temporal_averager.get_convergence_status()
    
    return {
        'final_count': final_count,
        'statistics': statistics,
        'convergence': convergence,
        'success': final_count is not None
    }
```

### Configuration System Integration

```python
from core.config_loader import get_config
from counting.temporal_averaging import create_temporal_averager_from_config

# Load system configuration
config = get_config()

# Create averager from configuration
averager = create_temporal_averager_from_config(config)

# Automatically uses:
# - config.temporal_averaging.averaging_window_size
# - config.temporal_averaging.averaging_method
# - config.temporal_averaging.minimum_frames_for_averaging
# - config.temporal_averaging.enable_outlier_detection
# - config.temporal_averaging.outlier_threshold
# - config.temporal_averaging.enable_frame_logging
```

### Real-time Processing

```python
def real_time_temporal_averaging(camera_feed):
    """Process live camera feed with temporal averaging."""
    
    # Initialize components
    detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
    detector.load_model()
    
    tracker = ShrimpTracker(min_confidence_threshold=0.6)
    tracker.initialize_tracker()
    
    duplicate_remover = DuplicateRemover()
    
    temporal_averager = TemporalAverager(
        config=TemporalAveragingConfig(
            averaging_window_size=8,
            averaging_method='median',
            minimum_frames_for_averaging=4,
            enable_outlier_detection=True
        )
    )
    
    frame_id = 0
    while True:
        # Capture frame
        ret, frame = camera_feed.read()
        if not ret:
            break
        
        # Process pipeline
        detections = detector.predict_single(frame, return_format='dict')
        tracks = tracker.update_tracks(detections, frame_id)
        duplicate_remover.update_tracks(tracks, frame_id)
        
        # Get unique count
        unique_count = duplicate_remover.get_unique_count()
        
        # Add to temporal averaging
        temporal_averager.add_frame_count(unique_count)
        
        # Get current stabilized count
        stabilized_count = temporal_averager.get_stabilized_count()
        
        # Display results
        if stabilized_count:
            cv2.putText(frame, f"Stabilized Count: {stabilized_count:.0f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Real-time Shrimp Counting', frame)
        
        frame_id += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Final results
    final_count = temporal_averager.get_stabilized_count()
    print(f"Final shrimp count: {final_count}")
```

## API Reference

### TemporalAverager Class

#### Constructor

```python
TemporalAverager(config: Optional[TemporalAveragingConfig] = None)
```

#### Core Methods

##### add_frame_count(count) -> Dict[str, Any]
Add a frame count to the temporal averaging buffer.

##### get_average_count() -> Optional[float]
Calculate the moving average count across the current window.

##### get_median_count() -> Optional[float]
Calculate the median count across the current window.

##### get_stabilized_count() -> Optional[float]
Get the stabilized count using the configured averaging method.

##### get_statistics() -> Dict[str, Any]
Get comprehensive statistics about the temporal averaging process.

##### get_convergence_status() -> Dict[str, Any]
Get convergence status of the temporal averaging.

#### Utility Methods

##### reset() -> None
Reset the temporal averager to initial state.

##### cleanup() -> None
Clean up resources.

##### get_frame_history(limit=None) -> List[Dict[str, Any]]
Get the history of frame counts.

##### set_config(config) -> None
Update configuration dynamically.

##### get_data_quality() -> str
Get data quality assessment.

### Convenience Functions

#### calculate_temporal_average(frame_counts, **kwargs) -> Optional[float]
Calculate temporal average/median for a list of frame counts.

#### stabilize_shrimp_count(frame_counts, config=None) -> Dict[str, Any]
Stabilize shrimp count using temporal averaging with full statistics.

#### create_temporal_averager_from_config(config_dict) -> TemporalAverager
Create averager from system configuration.

## Best Practices

### 1. Configuration Selection

```python
# For different scenarios, choose appropriate configuration

# Dense shrimp populations (high variation)
config = TemporalAveragingConfig(
    averaging_window_size=15,      # Larger window for stability
    averaging_method='median',     # Robust to outliers
    enable_outlier_detection=True, # Remove false detections
    outlier_threshold=2.0          # Standard threshold
)

# Sparse shrimp populations (low variation)
config = TemporalAveragingConfig(
    averaging_window_size=8,       # Smaller window for responsiveness
    averaging_method='average',    # Smooth results
    enable_outlier_detection=False # Few outliers expected
)

# Real-time processing
config = TemporalAveragingConfig(
    averaging_window_size=5,       # Fast updates
    averaging_method='average',    # Quick calculation
    minimum_frames_for_averaging=3 # Quick start
)
```

### 2. Error Handling

```python
def robust_temporal_averaging(frame_counts):
    """Robust temporal averaging with error handling."""
    
    try:
        averager = TemporalAverager()
        
        for count in frame_counts:
            # Validate input
            if not isinstance(count, (int, float)) or count < 0:
                print(f"Warning: Invalid count {count}, skipping")
                continue
            
            # Add count
            result = averager.add_frame_count(count)
            
            if not result['success']:
                print(f"Warning: Failed to add count {count}: {result['error']}")
                continue
        
        # Get results
        stabilized_count = averager.get_stabilized_count()
        statistics = averager.get_statistics()
        convergence = averager.get_convergence_status()
        
        return {
            'success': True,
            'stabilized_count': stabilized_count,
            'statistics': statistics,
            'convergence': convergence
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'stabilized_count': None,
            'statistics': {},
            'convergence': {}
        }
```

### 3. Performance Monitoring

```python
def monitor_temporal_averaging_performance(averager, frame_counts):
    """Monitor temporal averaging performance."""
    
    start_time = time.time()
    
    # Process counts
    for count in frame_counts:
        averager.add_frame_count(count)
    
    total_time = time.time() - start_time
    
    # Get statistics
    stats = averager.get_statistics()
    convergence = averager.get_convergence_status()
    
    # Log performance metrics
    logger = logging.getLogger(__name__)
    logger.info(
        f"Temporal averaging completed in {total_time:.3f}s. "
        f"Throughput: {len(frame_counts)/total_time:.1f} frames/sec. "
        f"Stabilized count: {stats.get('stabilized_count', 'N/A')}. "
        f"Convergence: {convergence['converged']}. "
        f"Data quality: {stats.get('data_quality', 'N/A')}"
    )
    
    return {
        'processing_time': total_time,
        'throughput': len(frame_counts)/total_time,
        'stabilized_count': stats.get('stabilized_count'),
        'convergence': convergence,
        'data_quality': stats.get('data_quality')
    }
```

### 4. Memory Management

```python
def memory_efficient_temporal_averaging(frame_counts, batch_size=100):
    """Process large frame sequences with memory efficiency."""
    
    averager = TemporalAverager(
        config=TemporalAveragingConfig(
            averaging_window_size=50  # Large window
        )
    )
    
    max_stabilized_count = 0
    
    # Process in batches
    for i in range(0, len(frame_counts), batch_size):
        batch = frame_counts[i:i+batch_size]
        
        # Process batch
        for count in batch:
            averager.add_frame_count(count)
        
        # Get current stabilized count
        current_count = averager.get_stabilized_count()
        if current_count:
            max_stabilized_count = max(max_stabilized_count, current_count)
        
        # Clean up if needed (keep only recent data)
        if len(averager.frame_counts) > 1000:
            # Reset and keep last window
            recent_counts = list(averager.frame_counts)[-50:]
            averager.reset()
            for count in recent_counts:
                averager.add_frame_count(count)
    
    return max_stabilized_count
```

### 5. Configuration Validation

```python
def validate_temporal_config(config):
    """Validate temporal averaging configuration."""
    errors = []
    
    if config.averaging_window_size < 1:
        errors.append("averaging_window_size must be >= 1")
    
    if config.averaging_method not in ['average', 'median']:
        errors.append("averaging_method must be 'average' or 'median'")
    
    if config.minimum_frames_for_averaging < 1:
        errors.append("minimum_frames_for_averaging must be >= 1")
    
    if config.minimum_frames_for_averaging > config.averaging_window_size:
        errors.append("minimum_frames_for_averaging cannot exceed averaging_window_size")
    
    if config.outlier_threshold <= 0:
        errors.append("outlier_threshold must be > 0")
    
    if errors:
        raise ValueError(f"Invalid configuration: {'; '.join(errors)}")
    
    return True
```

## Troubleshooting

### Common Issues

#### 1. Insufficient Data for Averaging

```python
# Problem: Not enough frames for averaging
averager = TemporalAverager()
averager.add_frame_count(500)  # Only one frame

result = averager.get_stabilized_count()  # Returns None

# Solution: Add more frames or reduce minimum requirement
config = TemporalAveragingConfig(
    minimum_frames_for_averaging=2  # Lower minimum
)
averager = TemporalAverager(config)
```

#### 2. Outliers Not Being Removed

```python
# Problem: Outliers not detected
frame_counts = [500, 505, 495, 1000, 502]  # 1000 is outlier

averager = TemporalAverager(
    config=TemporalAveragingConfig(
        enable_outlier_detection=True,
        outlier_threshold=3.0  # Too high threshold
    )
)

for count in frame_counts:
    averager.add_frame_count(count)

# Solution: Lower the threshold
config = TemporalAveragingConfig(
    enable_outlier_detection=True,
    outlier_threshold=1.5  # Lower threshold
)
```

#### 3. Convergence Not Achieved

```python
# Problem: Count not converging
frame_counts = [500, 600, 400, 700, 300]  # High variance

averager = TemporalAverager()
for count in frame_counts:
    averager.add_frame_count(count)

convergence = averager.get_convergence_status()
print(f"Converged: {convergence['converged']}")  # False

# Solution: Increase window size or use median
config = TemporalAveragingConfig(
    averaging_window_size=10,      # Larger window
    averaging_method='median',     # More robust
    enable_outlier_detection=True  # Remove extremes
)
```

#### 4. Performance Issues

```python
# Problem: Slow processing with large windows
averager = TemporalAverager(
    config=TemporalAveragingConfig(
        averaging_window_size=1000  # Very large window
    )
)

# Solution: Use smaller window or disable outlier detection
config = TemporalAveragingConfig(
    averaging_window_size=50,      # Smaller window
    enable_outlier_detection=False # Faster processing
)
```

### Performance Profiling

```python
import cProfile
import pstats

def profile_temporal_averaging():
    """Profile temporal averaging performance."""
    
    averager = TemporalAverager()
    
    # Create test data
    frame_counts = [500 + random.uniform(-20, 20) for _ in range(1000)]
    
    # Profile processing
    profiler = cProfile.Profile()
    profiler.enable()
    
    for count in frame_counts:
        averager.add_frame_count(count)
    
    profiler.disable()
    
    # Analyze results
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Top 10 functions
    
    # Get final statistics
    final_stats = averager.get_statistics()
    print(f"Final statistics: {final_stats}")
```

### Debugging Frame Issues

```python
def debug_frame_processing(averager, frame_counts):
    """Debug issues with frame processing."""
    
    print("=== Frame Processing Debug ===")
    
    for i, count in enumerate(frame_counts):
        # Add frame count
        result = averager.add_frame_count(count)
        
        # Get statistics
        stats = averager.get_statistics()
        
        # Log detailed information
        print(f"Frame {i+1}:")
        print(f"  Input count: {count}")
        print(f"  Success: {result['success']}")
        print(f"  Total frames: {stats['total_frames_processed']}")
        print(f"  Current window: {list(averager.frame_counts)}")
        print(f"  Current average: {averager.get_average_count()}")
        print(f"  Current median: {averager.get_median_count()}")
        
        # Check for issues
        if not result['success']:
            print(f"  Error: {result['error']}")
        
        if len(averager.frame_counts) > 0:
            current_cv = statistics.stdev(averager.frame_counts) / statistics.mean(averager.frame_counts)
            print(f"  Current CV: {current_cv:.3f}")
```

## Conclusion

The TemporalAverager provides a robust, production-ready solution for stabilizing shrimp counts across multiple frames using temporal averaging techniques. It combines configurable averaging methods with outlier detection and comprehensive monitoring to ensure reliable final counts.

Key features include:
- **Moving average and median calculations** for different use cases
- **Configurable outlier detection** using standard deviation
- **Convergence monitoring** to determine when counts stabilize
- **Data quality assessment** based on coefficient of variation
- **Memory-efficient processing** with automatic buffer management
- **Performance optimization** for real-time applications
- **Comprehensive statistics** and monitoring capabilities
- **Flexible configuration** for different scenarios

For more examples and detailed usage, see the `examples/temporal_averaging_example.py` file in the project repository.