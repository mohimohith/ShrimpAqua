# Shrimp Tracking Module - Documentation

This guide provides comprehensive documentation for the ShrimpTracker using ByteTrack for shrimp larvae tracking in the Shrimp Counting System.

## Overview

The ShrimpTracker is a production-ready tracking module built on the ByteTrack algorithm that provides robust tracking of shrimp post-larvae (PL) across video frames. It handles occlusions, small movements, and overlapping shrimp while maintaining consistent track IDs for accurate counting.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Tracking Configuration](#tracking-configuration)
3. [Tracking Methods](#tracking-methods)
4. [Output Formats](#output-formats)
5. [Performance Optimization](#performance-optimization)
6. [Integration with Shrimp Counting System](#integration-with-shrimp-counting-system)
7. [API Reference](#api-reference)
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

## Basic Usage

### Simple Tracker Initialization and Usage

```python
from tracking.bytetrack_wrapper import ShrimpTracker

# Create tracker
tracker = ShrimpTracker(
    min_confidence_threshold=0.5,
    max_lost_frames=30,
    iou_threshold=0.8,
    frame_rate=30.0
)

# Initialize tracker
tracker.initialize_tracker()

# Process detections from YOLO model
detections = [
    {
        'bounding_box': {'x1': 100, 'y1': 50, 'x2': 180, 'y2': 80},
        'confidence_score': 0.85,
        'class_id': 0,
        'class_name': 'shrimp'
    }
]

# Update tracks
tracks = tracker.update_tracks(detections, frame_id=1)

print(f"Found {len(tracks)} tracked shrimp")
for track in tracks:
    print(f"  Track ID: {track.track_id}")
    print(f"  Bounding box: ({track.bounding_box[0]:.1f}, {track.bounding_box[1]:.1f}) - "
          f"({track.bounding_box[2]:.1f}, {track.bounding_box[3]:.1f})")
    print(f"  Confidence: {track.confidence:.3f}")
    print(f"  Age: {track.age} frames")
```

### Context Manager Usage

```python
# Automatic initialization and cleanup
with ShrimpTracker(
    min_confidence_threshold=0.5,
    max_lost_frames=30,
    iou_threshold=0.8
) as tracker:
    # Process multiple frames
    for frame_id, detections in enumerate(detection_sequence):
        tracks = tracker.update_tracks(detections, frame_id)
        # Process tracks...
    
    # Tracker automatically cleaned up
```

### Batch Processing

```python
from tracking.bytetrack_wrapper import track_shrimp_batch

# Process entire detection sequence at once
detection_sequence = [
    [frame_0_detections],
    [frame_1_detections],
    [frame_2_detections],
    # ... more frames
]

all_tracks = track_shrimp_batch(
    detection_sequence,
    min_confidence_threshold=0.5,
    max_lost_frames=30,
    iou_threshold=0.8,
    frame_rate=30.0
)

print(f"Processed {len(all_tracks)} frames")
print(f"Total tracks created: {sum(len(tracks) for tracks in all_tracks)}")
```

## Tracking Configuration

### Core Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `min_confidence_threshold` | float | 0.5 | Minimum confidence for detections to be tracked |
| `max_lost_frames` | int | 30 | Maximum frames a track can be lost before removal |
| `iou_threshold` | float | 0.8 | IoU threshold for track association |
| `track_buffer` | int | 30 | Number of frames to keep inactive tracks |
| `frame_rate` | float | 30.0 | Video frame rate for timing calculations |
| `proximity_threshold` | float | 50.0 | Distance threshold for overlapping shrimp separation |

### Advanced Configuration

```python
# High-precision tracking configuration
tracker = ShrimpTracker(
    min_confidence_threshold=0.7,    # Higher confidence for precision
    max_lost_frames=50,               # Longer tracking for occlusions
    iou_threshold=0.9,                # Stricter matching
    track_buffer=50,                  # Keep tracks longer
    frame_rate=60.0,                  # High frame rate video
    proximity_threshold=30.0          # Tighter shrimp separation
)

# Real-time tracking configuration
tracker = ShrimpTracker(
    min_confidence_threshold=0.5,    # Standard confidence
    max_lost_frames=15,               # Shorter tracking for speed
    iou_threshold=0.7,                # Faster matching
    track_buffer=15,                  # Less memory usage
    frame_rate=30.0,                  # Standard frame rate
    proximity_threshold=80.0          # Looser separation for speed
)
```

### Dynamic Configuration Updates

```python
# Update parameters during runtime
tracker.set_tracking_parameters(
    min_confidence_threshold=0.6,
    max_lost_frames=25,
    iou_threshold=0.85
)

# Check current configuration
print(f"Current confidence threshold: {tracker.min_confidence_threshold}")
print(f"Current max lost frames: {tracker.max_lost_frames}")
print(f"Current IoU threshold: {tracker.iou_threshold}")
```

## Tracking Methods

### Single Frame Tracking

```python
def update_tracks(
    self, 
    detections: List[Dict[str, Any]], 
    frame_id: int
) -> List[ShrimpTrack]:
    """
    Update tracks with new detections from current frame.
    
    Args:
        detections: List of detection dictionaries from YOLO model
        frame_id: Current frame identifier
        
    Returns:
        List of active shrimp tracks
    """
```

### Batch Frame Tracking

```python
def track_shrimp_batch(
    detections_sequence: List[List[Dict[str, Any]]],
    min_confidence_threshold: float = 0.5,
    max_lost_frames: int = 30,
    iou_threshold: float = 0.8,
    frame_rate: float = 30.0
) -> List[List[ShrimpTrack]]:
    """
    Convenience function for batch shrimp tracking.
    
    Args:
        detections_sequence: List of detection lists for each frame
        min_confidence_threshold: Minimum confidence for tracking
        max_lost_frames: Maximum frames a track can be lost
        iou_threshold: IoU threshold for track association
        frame_rate: Video frame rate
        
    Returns:
        List of track lists for each frame
    """
```

### Track Management

```python
# Get all active tracks
active_tracks = tracker.get_active_tracks()

# Get track statistics
stats = tracker.get_track_statistics()
print(f"Active tracks: {stats['active_tracks']}")
print(f"Total tracks created: {stats['total_tracks_created']}")
print(f"Tracks lost: {stats['tracks_lost']}")

# Get specific track by ID
track = tracker.get_track_by_id(track_id=123)

# Reset tracker
tracker.reset_tracker()
```

## Output Formats

### ShrimpTrack Data Class

```python
@dataclass
class ShrimpTrack:
    track_id: int              # Unique track identifier
    bounding_box: List[float]  # [x1, y1, x2, y2] coordinates
    confidence: float          # Detection confidence
    frame_id: int              # Current frame ID
    class_id: int              # Class identifier
    class_name: str            # Class name (usually "shrimp")
    age: int                   # Track age in frames
    lost_frames: int           # Number of frames track was lost
    is_active: bool            # Whether track is currently active
```

### Tracking Statistics

```python
stats = tracker.get_track_statistics()
# Returns:
{
    'total_tracks_created': 150,    # Total tracks ever created
    'active_tracks': 25,            # Currently active tracks
    'lost_tracks': 5,               # Tracks currently lost
    'total_detections': 1000,       # Total detections processed
    'new_tracks_created': 10,       # New tracks in last update
    'tracks_lost': 2,               # Tracks lost in last update
    'tracks_recovered': 3           # Tracks recovered from lost state
}
```

### Example Output

```python
# Single frame output
tracks = tracker.update_tracks(detections, frame_id=5)

for track in tracks:
    print(f"Track ID: {track.track_id}")
    print(f"  Bounding box: x1={track.bounding_box[0]:.1f}, "
          f"y1={track.bounding_box[1]:.1f}, "
          f"x2={track.bounding_box[2]:.1f}, "
          f"y2={track.bounding_box[3]:.1f}")
    print(f"  Confidence: {track.confidence:.3f}")
    print(f"  Age: {track.age} frames")
    print(f"  Lost frames: {track.lost_frames}")
    print(f"  Active: {track.is_active}")
```

## Performance Optimization

### ByteTrack Algorithm Optimization

```python
# Optimized for shrimp tracking
tracker = ShrimpTracker(
    track_thresh=0.5,           # Detection threshold
    track_buffer=30,            # Track buffer size
    match_thresh=0.8,           # High matching threshold for shrimp
    momentum=0.6,               # Smooth tracking momentum
    frame_rate=30.0             # Frame rate for timing
)
```

### Memory Management

```python
# For memory-constrained systems
tracker = ShrimpTracker(
    max_lost_frames=10,         # Remove lost tracks quickly
    track_buffer=10,            # Smaller track buffer
    proximity_threshold=100.0   # Larger separation for fewer tracks
)

# Monitor memory usage
stats = tracker.get_track_statistics()
print(f"Active tracks: {stats['active_tracks']}")
print(f"Lost tracks: {stats['lost_tracks']}")

# Clean up when needed
tracker.reset_tracker()
```

### Performance Monitoring

```python
import time

# Monitor tracking performance
def monitor_tracking_performance(tracker, detections_sequence):
    start_time = time.time()
    
    all_tracks = []
    for frame_id, detections in enumerate(detections_sequence):
        frame_start = time.time()
        tracks = tracker.update_tracks(detections, frame_id)
        frame_time = time.time() - frame_start
        
        all_tracks.append(tracks)
        
        print(f"Frame {frame_id}: {len(tracks)} tracks, "
              f"{frame_time*1000:.1f}ms, "
              f"{len(detections)} detections")
    
    total_time = time.time() - start_time
    throughput = len(detections_sequence) / total_time
    
    print(f"Total time: {total_time:.3f}s")
    print(f"Throughput: {throughput:.1f} frames/second")
    
    return all_tracks
```

## Integration with Shrimp Counting System

### Pipeline Integration

```python
from preprocessing.frame_extractor import FrameExtractor
from model.inference import ShrimpDetectionModel
from tracking.bytetrack_wrapper import ShrimpTracker

def process_video_for_shrimp_counting(video_path):
    # 1. Extract frames
    extractor = FrameExtractor(target_frames=100)
    frames = extractor.extract_frames(video_path)
    
    # 2. Detect shrimp in all frames
    detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
    detector.load_model()
    
    detection_sequence = []
    for frame in frames:
        detections = detector.predict_single(frame, return_format='dict')
        detection_sequence.append(detections)
    
    # 3. Track shrimp across frames
    tracker = ShrimpTracker(
        min_confidence_threshold=0.5,
        max_lost_frames=30,
        iou_threshold=0.8
    )
    tracker.initialize_tracker()
    
    all_tracks = []
    for frame_id, detections in enumerate(detection_sequence):
        tracks = tracker.update_tracks(detections, frame_id)
        all_tracks.append(tracks)
    
    # 4. Count unique shrimp
    unique_shrimp_count = len(set(
        track.track_id for frame_tracks in all_tracks for track in frame_tracks
    ))
    
    return unique_shrimp_count, all_tracks, frames
```

### Real-time Processing

```python
def real_time_shrimp_tracking(camera_feed):
    """Process live camera feed for shrimp tracking."""
    
    # Initialize components
    detector = ShrimpDetectionModel(model_path="yolov8_shrimp.pt")
    detector.load_model()
    
    tracker = ShrimpTracker(
        min_confidence_threshold=0.6,
        max_lost_frames=20,
        iou_threshold=0.8
    )
    tracker.initialize_tracker()
    
    frame_id = 0
    while True:
        # Capture frame
        ret, frame = camera_feed.read()
        if not ret:
            break
        
        # Detect shrimp
        detections = detector.predict_single(frame, return_format='dict')
        
        # Track shrimp
        tracks = tracker.update_tracks(detections, frame_id)
        
        # Visualize results
        for track in tracks:
            x1, y1, x2, y2 = map(int, track.bounding_box)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw track ID and confidence
            label = f"ID:{track.track_id} {track.confidence:.2f}"
            cv2.putText(frame, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow('Shrimp Tracking', frame)
        
        frame_id += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Get final statistics
    stats = tracker.get_track_statistics()
    print(f"Total shrimp tracked: {stats['total_tracks_created']}")
```

### Configuration System Integration

```python
from core.config_loader import get_config
from tracking.bytetrack_wrapper import create_shrimp_tracker_from_config

# Load system configuration
config = get_config()

# Create tracker from configuration
tracker = create_shrimp_tracker_from_config(config)

# Automatically uses:
# - config.tracking.confidence_threshold
# - config.tracking.min_track_length
# - config.tracking.iou_threshold
# - config.video_processing.fps

# Initialize and use
tracker.initialize_tracker()
tracks = tracker.update_tracks(detections, frame_id=0)
```

## API Reference

### ShrimpTracker Class

#### Constructor

```python
ShrimpTracker(
    min_confidence_threshold: float = 0.5,
    max_lost_frames: int = 30,
    iou_threshold: float = 0.8,
    track_buffer: int = 30,
    frame_rate: float = 30.0,
    proximity_threshold: float = 50.0
)
```

#### Methods

##### initialize_tracker() -> bool
Initialize the ByteTrack tracker with optimized parameters.

##### update_tracks(detections, frame_id) -> List[ShrimpTrack]
Update tracks with new detections from current frame.

##### get_active_tracks() -> List[ShrimpTrack]
Get all currently active tracks.

##### get_track_statistics() -> Dict[str, Any]
Get tracking statistics and metrics.

##### get_track_by_id(track_id) -> Optional[ShrimpTrack]
Get a specific track by ID.

##### set_tracking_parameters(**kwargs) -> None
Update tracking parameters dynamically.

##### reset_tracker() -> None
Reset the tracker to initial state.

#### Context Manager

```python
with ShrimpTracker(...) as tracker:
    tracks = tracker.update_tracks(detections, frame_id)
# Automatically cleaned up
```

### Convenience Functions

#### track_shrimp_batch(detections_sequence, **kwargs) -> List[List[ShrimpTrack]]
Process entire detection sequence at once.

#### track_shrimp_single_frame(detections, tracker, frame_id) -> List[ShrimpTrack]
Process single frame with existing tracker.

#### create_shrimp_tracker_from_config(config) -> ShrimpTracker
Create tracker from system configuration.

## Best Practices

### 1. Parameter Tuning

```python
# For dense shrimp populations
tracker = ShrimpTracker(
    min_confidence_threshold=0.6,    # Higher confidence to reduce false positives
    max_lost_frames=20,               # Shorter tracking to handle overlaps
    iou_threshold=0.9,                # Stricter matching for dense scenes
    proximity_threshold=30.0          # Tighter separation
)

# For sparse shrimp populations
tracker = ShrimpTracker(
    min_confidence_threshold=0.4,    # Lower confidence to catch more shrimp
    max_lost_frames=50,               # Longer tracking for sparse scenes
    iou_threshold=0.7,                # Softer matching
    proximity_threshold=80.0          # Looser separation
)
```

### 2. Memory Management

```python
# Monitor and manage memory usage
def manage_tracking_memory(tracker, max_tracks=100):
    stats = tracker.get_track_statistics()
    
    if stats['active_tracks'] > max_tracks:
        # Reset tracker if too many tracks
        print(f"Too many tracks ({stats['active_tracks']}), resetting...")
        tracker.reset_tracker()
    
    # Log memory usage
    print(f"Memory usage: {stats['active_tracks']} active, "
          f"{stats['lost_tracks']} lost tracks")
```

### 3. Error Handling

```python
def robust_tracking(detections, tracker, frame_id):
    try:
        if not detections:
            # Handle empty detections
            return tracker.update_tracks([], frame_id)
        
        # Validate detections
        valid_detections = []
        for detection in detections:
            if 'bounding_box' in detection and 'confidence_score' in detection:
                valid_detections.append(detection)
        
        if not valid_detections:
            return tracker.update_tracks([], frame_id)
        
        # Perform tracking
        return tracker.update_tracks(valid_detections, frame_id)
        
    except Exception as e:
        print(f"Tracking error: {e}")
        return tracker.get_active_tracks()  # Return current tracks
```

### 4. Performance Optimization

```python
# Optimize for different scenarios
def optimize_tracker_for_scenario(scenario, tracker):
    if scenario == 'real_time':
        tracker.set_tracking_parameters(
            min_confidence_threshold=0.5,
            max_lost_frames=15,
            iou_threshold=0.7
        )
    elif scenario == 'high_precision':
        tracker.set_tracking_parameters(
            min_confidence_threshold=0.7,
            max_lost_frames=40,
            iou_threshold=0.9
        )
    elif scenario == 'dense_population':
        tracker.set_tracking_parameters(
            min_confidence_threshold=0.6,
            max_lost_frames=20,
            iou_threshold=0.85
        )
```

### 5. Logging and Monitoring

```python
import logging

# Configure detailed tracking logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def monitor_tracking_quality(tracker, detections, frame_id):
    start_time = time.time()
    tracks = tracker.update_tracks(detections, frame_id)
    processing_time = time.time() - start_time
    
    # Log performance metrics
    logger = logging.getLogger(__name__)
    logger.info(
        f"Frame {frame_id}: {len(detections)} detections → "
        f"{len(tracks)} tracks in {processing_time*1000:.1f}ms"
    )
    
    # Log tracking quality
    stats = tracker.get_track_statistics()
    logger.debug(
        f"Tracking stats: {stats['active_tracks']} active, "
        f"{stats['new_tracks_created']} new, "
        f"{stats['tracks_lost']} lost"
    )
    
    return tracks
```

## Troubleshooting

### Common Issues

#### 1. Tracker Initialization Failures

```python
# Problem: ByteTrack import errors
# Solution: Check dependencies

try:
    from yolox.tracker.byte_tracker import BYTETracker
except ImportError:
    print("Install ByteTrack with: pip install yolox")
    # Fallback to simplified tracking
```

#### 2. Poor Tracking Quality

```python
# Problem: Shrimp not tracked consistently
# Solution: Adjust parameters

# Try different IoU thresholds
for iou_thresh in [0.6, 0.7, 0.8, 0.9]:
    tracker.set_tracking_parameters(iou_threshold=iou_thresh)
    tracks = tracker.update_tracks(detections, frame_id)
    print(f"IoU {iou_thresh}: {len(tracks)} tracks")

# Try different confidence thresholds
for conf_thresh in [0.3, 0.5, 0.7]:
    tracker.set_tracking_parameters(min_confidence_threshold=conf_thresh)
    tracks = tracker.update_tracks(detections, frame_id)
    print(f"Conf {conf_thresh}: {len(tracks)} tracks")
```

#### 3. Memory Issues

```python
# Problem: Too many tracks consuming memory
# Solution: Adjust max_lost_frames

tracker.set_tracking_parameters(max_lost_frames=15)  # Remove lost tracks faster

# Monitor memory usage
stats = tracker.get_track_statistics()
print(f"Active tracks: {stats['active_tracks']}")
print(f"Lost tracks: {stats['lost_tracks']}")

# Reset if needed
if stats['active_tracks'] > 200:
    tracker.reset_tracker()
```

#### 4. Occlusion Handling

```python
# Problem: Shrimp lost during occlusions
# Solution: Increase max_lost_frames

tracker.set_tracking_parameters(max_lost_frames=50)  # Track longer through occlusions

# Monitor track recovery
stats = tracker.get_track_statistics()
print(f"Tracks recovered: {stats['tracks_recovered']}")
```

### Performance Profiling

```python
import cProfile
import pstats

def profile_tracking_performance():
    tracker = ShrimpTracker()
    tracker.initialize_tracker()
    
    # Create test data
    detection_sequence = [
        create_synthetic_detections(i, num_shrimp=10)
        for i in range(100)
    ]
    
    # Profile tracking
    profiler = cProfile.Profile()
    profiler.enable()
    
    for frame_id, detections in enumerate(detection_sequence):
        tracker.update_tracks(detections, frame_id)
    
    profiler.disable()
    
    # Analyze results
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Top 10 functions
    
    # Get final statistics
    final_stats = tracker.get_track_statistics()
    print(f"Final stats: {final_stats}")
```

### Debugging Tracking Issues

```python
def debug_tracking_issues(tracker, detections, frame_id):
    """Debug tracking issues with detailed logging."""
    
    print(f"\n=== Debugging Frame {frame_id} ===")
    print(f"Detections: {len(detections)}")
    
    # Show detection details
    for i, detection in enumerate(detections[:3]):
        bbox = detection['bounding_box']
        conf = detection['confidence_score']
        print(f"  Detection {i+1}: bbox=({bbox['x1']:.1f}, {bbox['y1']:.1f}) - "
              f"({bbox['x2']:.1f}, {bbox['y2']:.1f}), conf={conf:.3f}")
    
    # Perform tracking
    tracks = tracker.update_tracks(detections, frame_id)
    
    print(f"Tracks: {len(tracks)}")
    for i, track in enumerate(tracks[:3]):
        print(f"  Track {i+1}: ID={track.track_id}, age={track.age}, "
              f"lost={track.lost_frames}, conf={track.confidence:.3f}")
    
    # Show statistics
    stats = tracker.get_track_statistics()
    print(f"Statistics: {stats}")
    
    return tracks
```

## Conclusion

The ShrimpTracker provides a robust, production-ready solution for tracking shrimp larvae across video frames using the ByteTrack algorithm. It combines high performance with ease of use, comprehensive error handling, and seamless integration with the shrimp counting system.

Key features include:
- **ByteTrack integration** with shrimp-specific optimizations
- **Occlusion handling** with configurable lost frame tolerance
- **Overlapping shrimp separation** with proximity thresholds
- **Consistent track IDs** for accurate counting
- **Comprehensive logging** for monitoring and debugging
- **Flexible configuration** for different scenarios
- **Memory management** with automatic cleanup

For more examples and detailed usage, see the `examples/shrimp_tracking_example.py` file in the project repository.