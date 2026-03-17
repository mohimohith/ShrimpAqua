# Duplicate Shrimp Removal - Documentation

This guide provides comprehensive documentation for the DuplicateRemover module that removes duplicate shrimp counts by using tracking IDs to count only unique shrimp across multiple frames.

## Overview

The DuplicateRemover is a production-ready module that solves the problem of duplicate shrimp counting by using tracking IDs to count only unique shrimp across multiple frames. It handles edge cases like temporary disappearances and short-lived false detections while providing configurable filtering and comprehensive statistics.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Configuration Options](#configuration-options)
3. [Duplicate Removal Methods](#duplicate-removal-methods)
4. [Edge Case Handling](#edge-case-handling)
5. [Performance Optimization](#performance-optimization)
6. [Integration with Shrimp Counting System](#integration-with-shrimp-counting-system)
7. [API Reference](#api-reference)
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

## Basic Usage

### Simple Duplicate Removal

```python
from counting.duplicate_removal import DuplicateRemover

# Create remover with default configuration
remover = DuplicateRemover()

# Process tracked objects from shrimp tracker
tracked_objects = [
    {'track_id': 10, 'confidence': 0.85, 'frame_id': 1},
    {'track_id': 11, 'confidence': 0.78, 'frame_id': 1},
    {'track_id': 10, 'confidence': 0.82, 'frame_id': 2},  # Same shrimp
    {'track_id': 12, 'confidence': 0.91, 'frame_id': 2},
]

# Update with tracked objects
for frame_id, frame_objects in enumerate([tracked_objects[:2], tracked_objects[2:]]):
    remover.update_tracks(frame_objects, frame_id)

# Get unique count
unique_count = remover.get_unique_count()
unique_ids = remover.get_unique_track_ids()

print(f"Unique shrimp count: {unique_count}")  # Output: 3
print(f"Unique track IDs: {unique_ids}")       # Output: [10, 11, 12]
```

### Batch Processing

```python
from counting.duplicate_removal import remove_duplicates_batch

# Process entire sequence at once
tracked_sequence = [
    [{'track_id': 10, 'confidence': 0.85}, {'track_id': 11, 'confidence': 0.78}],
    [{'track_id': 10, 'confidence': 0.82}, {'track_id': 12, 'confidence': 0.91}],
    [{'track_id': 11, 'confidence': 0.75}, {'track_id': 12, 'confidence': 0.88}],
]

result = remove_duplicates_batch(
    tracked_sequence,
    minimum_track_length=2,
    minimum_average_confidence=0.7
)

print(f"Unique count: {result['unique_count']}")
print(f"Unique IDs: {result['unique_track_ids']}")
print(f"Statistics: {result['statistics']}")
```

### Context Manager Usage

```python
# Automatic cleanup and resource management
with DuplicateRemover() as remover:
    for frame_id, tracked_objects in enumerate(tracked_sequence):
        remover.update_tracks(tracked_objects, frame_id)
    
    unique_count = remover.get_unique_count()
    print(f"Final count: {unique_count}")

# Resources automatically cleaned up
```

## Configuration Options

### Core Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `minimum_track_length` | int | 3 | Minimum frames a track must appear to be valid |
| `minimum_average_confidence` | float | 0.5 | Minimum average confidence for valid tracks |
| `max_frame_gap` | int | 5 | Maximum allowed gap in frames for track continuity |
| `enable_confidence_filtering` | bool | True | Enable confidence-based track filtering |
| `enable_length_filtering` | bool | True | Enable track length filtering |
| `enable_gap_filtering` | bool | True | Enable gap-based track continuity checking |

### Advanced Configuration

```python
from counting.duplicate_removal import DuplicateRemovalConfig

# High-precision configuration
config = DuplicateRemovalConfig(
    minimum_track_length=5,           # Strict track length requirement
    minimum_average_confidence=0.7,   # High confidence threshold
    max_frame_gap=3,                  # Short gap tolerance
    enable_confidence_filtering=True,
    enable_length_filtering=True,
    enable_gap_filtering=True
)

remover = DuplicateRemover(config)

# Real-time processing configuration
config = DuplicateRemovalConfig(
    minimum_track_length=2,           # Lenient track length
    minimum_average_confidence=0.4,   # Lower confidence threshold
    max_frame_gap=10,                 # Long gap tolerance
    enable_confidence_filtering=True,
    enable_length_filtering=True,
    enable_gap_filtering=False        # Disable gap filtering for speed
)

remover = DuplicateRemover(config)
```

### Dynamic Configuration Updates

```python
# Update configuration during runtime
remover.set_config(DuplicateRemovalConfig(
    minimum_track_length=4,
    minimum_average_confidence=0.6,
    max_frame_gap=6
))

# Configuration changes are applied immediately
# Existing tracks are re-evaluated with new settings
```

## Duplicate Removal Methods

### Track-Based Counting

The core principle is to use unique track IDs to count shrimp only once:

```python
# Example scenario
Frame 1: ID 10, ID 11
Frame 2: ID 10, ID 11, ID 12  # ID 10 and 11 are duplicates
Frame 3: ID 11, ID 12         # ID 11 and 12 are duplicates

# Result: Only count each unique ID once
Unique IDs: [10, 11, 12]
Final count: 3
```

### Filtering Mechanisms

#### 1. Track Length Filtering

```python
# Remove tracks that appear for too few frames
if track.total_detections < config.minimum_track_length:
    remove_track(track_id, "too_short")
```

#### 2. Confidence-Based Filtering

```python
# Remove tracks with low average confidence
avg_confidence = sum(track.confidence_history) / len(track.confidence_history)
if avg_confidence < config.minimum_average_confidence:
    remove_track(track_id, "low_confidence")
```

#### 3. Gap-Based Filtering

```python
# Remove tracks with excessive gaps in detection
if (track.last_seen_frame - track.first_seen_frame) > config.max_frame_gap:
    remove_track(track_id, "excessive_frame_gap")
```

### Track Management

```python
# Track information storage
@dataclass
class ShrimpTrackInfo:
    track_id: int
    first_seen_frame: int
    last_seen_frame: int
    total_detections: int
    confidence_history: List[float]
    is_valid: bool = True
    removed_reason: Optional[str] = None
```

## Edge Case Handling

### 1. Temporary Disappearances (Occlusions)

```python
# Shrimp temporarily hidden behind objects
Frame 1: Shrimp A detected
Frame 2: Shrimp A not detected (occluded)
Frame 3: Shrimp A detected again

# Solution: Allow configurable gap tolerance
config.max_frame_gap = 5  # Allow up to 5 frames of gap
```

### 2. Short-Lived False Detections

```python
# Brief false positives that shouldn't be counted
Frame 1: Real shrimp detected
Frame 2: False detection (noise)
Frame 3: No detection
Frame 4: No detection

# Solution: Minimum track length filtering
config.minimum_track_length = 3  # Require at least 3 detections
```

### 3. Shrimp Leaving Frame

```python
# Shrimp swimming out of camera view
Frame 1-5: Shrimp detected
Frame 6-10: Shrimp not in frame
Frame 11+: Shrimp returns

# Solution: Track continuity checking
config.max_frame_gap = 3  # Consider as same shrimp if gap <= 3 frames
```

### 4. Confidence Drift

```python
# Detection confidence varies over time
Frame 1: Confidence 0.9
Frame 2: Confidence 0.6
Frame 3: Confidence 0.8

# Solution: Average confidence filtering
avg_confidence = (0.9 + 0.6 + 0.8) / 3 = 0.77
# Keep if avg_confidence >= minimum_average_confidence
```

## Performance Optimization

### Memory Management

```python
# Remove inactive tracks to save memory
removed_count = remover.remove_inactive_tracks(max_inactive_frames=10)
print(f"Removed {removed_count} inactive tracks")

# Reset remover for new video processing
remover.reset()
```

### Processing Efficiency

```python
# Monitor processing performance
stats = remover.get_statistics()
print(f"Processing efficiency: {stats['processing_efficiency']:.2f} detections/sec")
print(f"Removal rate: {stats['removal_rate']:.2%}")

# Optimize for different scenarios
if scenario == 'high_density':
    config.minimum_track_length = 2  # Faster processing
elif scenario == 'high_precision':
    config.minimum_track_length = 5  # More accurate
```

### Batch Processing Optimization

```python
# For large video sequences, use batch processing
result = remove_duplicates_batch(
    tracked_sequence,
    minimum_track_length=3,
    minimum_average_confidence=0.5
)

# Get results efficiently
unique_count = result['unique_count']
statistics = result['statistics']
```

## Integration with Shrimp Counting System

### Pipeline Integration

```python
from preprocessing.frame_extractor import FrameExtractor
from model.inference import ShrimpDetectionModel
from tracking.bytetrack_wrapper import ShrimpTracker
from counting.duplicate_removal import DuplicateRemover

def process_video_for_shrimp_counting(video_path):
    # 1. Extract frames
    extractor = FrameExtractor(target_frames=100)
    frames = extractor.extract_frames(video_path)
    
    # 2. Detect shrimp
    detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
    detector.load_model()
    
    # 3. Track shrimp
    tracker = ShrimpTracker(min_confidence_threshold=0.5)
    tracker.initialize_tracker()
    
    # 4. Remove duplicates
    remover = DuplicateRemover(
        config=DuplicateRemovalConfig(
            minimum_track_length=3,
            minimum_average_confidence=0.5
        )
    )
    
    # Process pipeline
    for frame_id, frame in enumerate(frames):
        # Detect
        detections = detector.predict_single(frame, return_format='dict')
        
        # Track
        tracks = tracker.update_tracks(detections, frame_id)
        
        # Remove duplicates
        remover.update_tracks(tracks, frame_id)
    
    # Get final count
    unique_count = remover.get_unique_count()
    unique_ids = remover.get_unique_track_ids()
    
    return unique_count, unique_ids
```

### Configuration System Integration

```python
from core.config_loader import get_config
from counting.duplicate_removal import create_duplicate_remover_from_config

# Load system configuration
config = get_config()

# Create remover from configuration
remover = create_duplicate_remover_from_config(config)

# Automatically uses:
# - config.duplicate_removal.minimum_track_length
# - config.duplicate_removal.minimum_average_confidence
# - config.duplicate_removal.max_frame_gap
# - config.duplicate_removal.enable_confidence_filtering
```

### Real-time Processing

```python
def real_time_duplicate_removal(camera_feed):
    """Process live camera feed for duplicate removal."""
    
    # Initialize components
    detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
    detector.load_model()
    
    tracker = ShrimpTracker(min_confidence_threshold=0.6)
    tracker.initialize_tracker()
    
    remover = DuplicateRemover(
        config=DuplicateRemovalConfig(
            minimum_track_length=2,
            minimum_average_confidence=0.5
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
        remover.update_tracks(tracks, frame_id)
        
        # Get current count
        current_count = remover.get_unique_count()
        
        # Display results
        cv2.putText(frame, f"Unique Shrimp: {current_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Shrimp Counting', frame)
        
        frame_id += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Final results
    final_count = remover.get_unique_count()
    print(f"Final shrimp count: {final_count}")
```

## API Reference

### DuplicateRemover Class

#### Constructor

```python
DuplicateRemover(config: Optional[DuplicateRemovalConfig] = None)
```

#### Core Methods

##### update_tracks(tracked_objects, frame_id=None) -> Dict[str, Any]
Update shrimp tracks with new tracked objects from current frame.

##### get_unique_count() -> int
Get the count of unique shrimp (valid tracks).

##### get_unique_track_ids() -> List[int]
Get list of unique track IDs (valid tracks).

##### get_unique_tracks_info() -> List[ShrimpTrackInfo]
Get detailed information about all unique tracks.

##### get_statistics() -> Dict[str, Any]
Get comprehensive statistics about the duplicate removal process.

#### Utility Methods

##### reset() -> None
Reset the duplicate remover to initial state.

##### cleanup() -> None
Clean up resources.

##### get_track_details(track_id) -> Optional[ShrimpTrackInfo]
Get detailed information about a specific track.

##### remove_inactive_tracks(max_inactive_frames=10) -> int
Remove tracks that haven't been seen recently.

##### set_config(config) -> None
Update configuration dynamically.

### Convenience Functions

#### remove_duplicates_batch(tracked_objects_sequence, **kwargs) -> Dict[str, Any]
Process entire detection sequence at once.

#### count_unique_shrimp_from_tracks(tracked_objects_sequence, config=None) -> int
Count unique shrimp from a sequence of tracked objects.

#### create_duplicate_remover_from_config(config_dict) -> DuplicateRemover
Create remover from system configuration.

## Best Practices

### 1. Configuration Tuning

```python
# For different scenarios, tune configuration accordingly

# Dense shrimp populations
config = DuplicateRemovalConfig(
    minimum_track_length=2,           # Allow shorter tracks
    minimum_average_confidence=0.4,   # Lower confidence threshold
    max_frame_gap=8                   # Allow longer gaps
)

# Sparse shrimp populations
config = DuplicateRemovalConfig(
    minimum_track_length=5,           # Require longer tracks
    minimum_average_confidence=0.7,   # Higher confidence threshold
    max_frame_gap=3                   # Shorter gap tolerance
)

# Real-time processing
config = DuplicateRemovalConfig(
    minimum_track_length=2,           # Fast processing
    minimum_average_confidence=0.5,   # Balanced confidence
    enable_gap_filtering=False        # Disable for speed
)
```

### 2. Memory Management

```python
# Monitor and manage memory usage
def manage_memory(remover, max_tracks=100):
    stats = remover.get_statistics()
    
    if stats['valid_tracks'] > max_tracks:
        # Remove inactive tracks
        remover.remove_inactive_tracks(max_inactive_frames=5)
        
        # Reset if still too many
        if remover.get_statistics()['valid_tracks'] > max_tracks:
            remover.reset()
            print("Reset remover due to memory constraints")

# Call periodically during processing
manage_memory(remover)
```

### 3. Error Handling

```python
def robust_duplicate_removal(tracked_objects_sequence):
    try:
        remover = DuplicateRemover()
        
        for frame_id, tracked_objects in enumerate(tracked_objects_sequence):
            # Validate input
            if not tracked_objects:
                continue
            
            # Process frame
            result = remover.update_tracks(tracked_objects, frame_id)
            
            if not result['success']:
                print(f"Warning: Frame {frame_id} processing failed")
                continue
        
        # Get results
        unique_count = remover.get_unique_count()
        unique_ids = remover.get_unique_track_ids()
        
        return {
            'success': True,
            'count': unique_count,
            'track_ids': unique_ids,
            'statistics': remover.get_statistics()
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'count': 0,
            'track_ids': [],
            'statistics': {}
        }
```

### 4. Performance Monitoring

```python
def monitor_duplicate_removal_performance(remover, tracked_objects_sequence):
    start_time = time.time()
    
    # Process sequence
    for frame_id, tracked_objects in enumerate(tracked_objects_sequence):
        remover.update_tracks(tracked_objects, frame_id)
    
    total_time = time.time() - start_time
    
    # Get statistics
    stats = remover.get_statistics()
    
    # Log performance metrics
    logger = logging.getLogger(__name__)
    logger.info(
        f"Duplicate removal completed in {total_time:.3f}s. "
        f"Throughput: {len(tracked_objects_sequence)/total_time:.1f} frames/sec. "
        f"Unique count: {stats['valid_tracks']}. "
        f"Removal rate: {stats['removal_rate']:.2%}"
    )
    
    return stats
```

### 5. Configuration Validation

```python
def validate_configuration(config):
    """Validate configuration parameters."""
    errors = []
    
    if config.minimum_track_length < 1:
        errors.append("minimum_track_length must be >= 1")
    
    if not (0.0 <= config.minimum_average_confidence <= 1.0):
        errors.append("minimum_average_confidence must be between 0.0 and 1.0")
    
    if config.max_frame_gap < 0:
        errors.append("max_frame_gap must be >= 0")
    
    if errors:
        raise ValueError(f"Invalid configuration: {'; '.join(errors)}")
    
    return True
```

## Troubleshooting

### Common Issues

#### 1. Too Many False Positives

```python
# Problem: Many short-lived detections counted as shrimp
# Solution: Increase minimum track length and confidence

config = DuplicateRemovalConfig(
    minimum_track_length=5,           # Require longer tracks
    minimum_average_confidence=0.7,   # Higher confidence
    enable_confidence_filtering=True,
    enable_length_filtering=True
)
```

#### 2. Missing Real Shrimp

```python
# Problem: Real shrimp not counted due to strict filtering
# Solution: Lower thresholds and increase gap tolerance

config = DuplicateRemovalConfig(
    minimum_track_length=2,           # Allow shorter tracks
    minimum_average_confidence=0.4,   # Lower confidence
    max_frame_gap=10,                 # Allow longer gaps
    enable_confidence_filtering=True,
    enable_length_filtering=True
)
```

#### 3. Inconsistent Counts

```python
# Problem: Different counts for same video
# Solution: Check for configuration consistency and input validation

def debug_inconsistent_counts(video_path):
    # Process video multiple times
    counts = []
    for i in range(3):
        count = process_video(video_path)
        counts.append(count)
    
    # Check consistency
    if len(set(counts)) > 1:
        print(f"Inconsistent counts: {counts}")
        print("Check input data consistency and configuration")
    
    return counts
```

#### 4. Memory Issues

```python
# Problem: High memory usage with long videos
# Solution: Implement periodic cleanup

def memory_efficient_processing(tracked_sequence, batch_size=100):
    remover = DuplicateRemover()
    total_count = 0
    
    for i in range(0, len(tracked_sequence), batch_size):
        batch = tracked_sequence[i:i+batch_size]
        
        # Process batch
        for frame_id, tracked_objects in enumerate(batch):
            remover.update_tracks(tracked_objects, frame_id + i)
        
        # Get batch count
        batch_count = remover.get_unique_count()
        total_count = max(total_count, batch_count)  # Keep maximum
        
        # Clean up for next batch
        remover.reset()
    
    return total_count
```

### Performance Profiling

```python
import cProfile
import pstats

def profile_duplicate_removal():
    remover = DuplicateRemover()
    
    # Create test data
    tracked_sequence = create_test_sequence(num_frames=1000, num_shrimp=50)
    
    # Profile processing
    profiler = cProfile.Profile()
    profiler.enable()
    
    for frame_id, tracked_objects in enumerate(tracked_sequence):
        remover.update_tracks(tracked_objects, frame_id)
    
    profiler.disable()
    
    # Analyze results
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Top 10 functions
    
    # Get final statistics
    final_stats = remover.get_statistics()
    print(f"Final statistics: {final_stats}")
```

### Debugging Track Issues

```python
def debug_track_issues(remover, tracked_objects_sequence):
    """Debug issues with track management."""
    
    print("=== Track Debugging ===")
    
    for frame_id, tracked_objects in enumerate(tracked_objects_sequence):
        # Update tracks
        result = remover.update_tracks(tracked_objects, frame_id)
        
        # Get statistics
        stats = remover.get_statistics()
        
        # Log detailed information
        print(f"Frame {frame_id}:")
        print(f"  Input objects: {len(tracked_objects)}")
        print(f"  Valid tracks: {stats['valid_tracks']}")
        print(f"  Invalid tracks: {stats['invalid_tracks']}")
        print(f"  Removed (short): {stats['tracks_removed_short']}")
        print(f"  Removed (low confidence): {stats['tracks_removed_low_confidence']}")
        
        # Show track details for first few tracks
        track_infos = remover.get_unique_tracks_info()
        for i, track in enumerate(track_infos[:3]):
            print(f"  Track {i+1}: ID={track.track_id}, length={track.total_detections}, "
                  f"avg_conf={sum(track.confidence_history)/len(track.confidence_history):.3f}")
```

## Conclusion

The DuplicateRemover provides a robust, production-ready solution for removing duplicate shrimp counts by using tracking IDs to count only unique shrimp across multiple frames. It combines configurable filtering with comprehensive edge case handling and detailed statistics.

Key features include:
- **Track-based counting** using unique track IDs
- **Configurable filtering** for different scenarios
- **Edge case handling** for occlusions and false detections
- **Memory management** with automatic cleanup
- **Performance optimization** for real-time processing
- **Comprehensive statistics** for monitoring and debugging
- **Flexible configuration** for different use cases

For more examples and detailed usage, see the `examples/duplicate_removal_example.py` file in the project repository.