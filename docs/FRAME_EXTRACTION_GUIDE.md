# Frame Extractor Module - Documentation

This guide provides comprehensive documentation for the FrameExtractor module used in the Shrimp Counting System.

## Overview

The FrameExtractor module provides robust functionality to extract evenly spaced frames from video files for shrimp counting analysis. It handles various edge cases, provides comprehensive logging, and ensures reliable frame extraction using OpenCV.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [Frame Index Computation](#frame-index-computation)
3. [Error Handling](#error-handling)
4. [Performance Considerations](#performance-considerations)
5. [API Reference](#api-reference)
6. [Examples](#examples)
7. [Integration with Shrimp Counting System](#integration-with-shrimp-counting-system)

## Basic Usage

### Simple Frame Extraction

```python
from preprocessing.frame_extractor import FrameExtractor

# Create extractor with default 10 frames
extractor = FrameExtractor()

# Extract frames from video
frames = extractor.extract_frames("path/to/video.mp4")

print(f"Extracted {len(frames)} frames")
print(f"Frame shape: {frames[0].shape}")  # (height, width, channels)
print(f"Frame dtype: {frames[0].dtype}")  # uint8
```

### Custom Frame Count

```python
# Extract 20 frames instead of default 10
extractor = FrameExtractor(target_frames=20)
frames = extractor.extract_frames("video.mp4")
```

### Using Convenience Functions

```python
from preprocessing.frame_extractor import extract_frames_from_video, extract_frames_with_metadata

# Simple extraction
frames = extract_frames_from_video("video.mp4", target_frames=15)

# Extraction with metadata
frames, metadata = extract_frames_with_metadata("video.mp4", target_frames=10)

print(f"Video duration: {metadata['duration']:.2f}s")
print(f"Video FPS: {metadata['fps']}")
print(f"Total frames: {metadata['total_frames']}")
```

## Frame Index Computation

The FrameExtractor computes evenly spaced frame indices using the following algorithm:

### Normal Case (More frames than target)
For a 60-frame video with 10 target frames:
```python
indices = [0, 6, 12, 18, 24, 30, 36, 42, 48, 54]
```

### Edge Cases

#### Fewer frames than target
If video has 5 frames but target is 10:
```python
# Extract all available frames
indices = [0, 1, 2, 3, 4]
```

#### Single frame video
```python
# Extract the single frame
indices = [0]
```

#### Very short videos
The system handles videos with insufficient frames gracefully by extracting all available frames.

## Error Handling

### File Validation

```python
try:
    extractor = FrameExtractor()
    frames = extractor.extract_frames("nonexistent.mp4")
except FileNotFoundError as e:
    print(f"File not found: {e}")
```

### Video Format Issues

```python
try:
    extractor = FrameExtractor()
    frames = extractor.extract_frames("corrupted_video.mp4")
except RuntimeError as e:
    print(f"Video processing error: {e}")
```

### Zero Frame Videos

```python
try:
    extractor = FrameExtractor()
    frames = extractor.extract_frames("empty_video.mp4")
except ValueError as e:
    print(f"Invalid video: {e}")
```

### Comprehensive Error Handling

```python
def safe_extract_frames(video_path, target_frames=10):
    """Safely extract frames with comprehensive error handling."""
    try:
        extractor = FrameExtractor(target_frames=target_frames)
        frames = extractor.extract_frames(video_path)
        return frames, None
    except FileNotFoundError:
        return None, f"Video file not found: {video_path}"
    except ValueError as e:
        return None, f"Invalid video or configuration: {e}"
    except RuntimeError as e:
        return None, f"Video processing failed: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"
```

## Performance Considerations

### Frame Reading Strategy

The FrameExtractor uses sequential frame reading for better reliability across different video codecs:

```python
# Instead of seeking (which may be unreliable for some codecs)
# self._video_capture.set(cv2.CAP_PROP_POS_FRAMES, target_index)

# We read frames sequentially
while current_frame < target_index:
    ret, _ = self._video_capture.read()
    current_frame += 1
```

### Memory Management

- Frames are stored as numpy arrays in memory
- Each frame typically uses ~1-2 MB (depending on resolution)
- For 10 frames of 1920x1080: ~20-40 MB memory usage

### Processing Time

Typical performance characteristics:
- 2-second video (60 frames): ~0.1-0.5 seconds
- 10-second video (300 frames): ~0.5-2.0 seconds
- Performance depends on video codec, resolution, and system specs

### Optimization Tips

```python
# For batch processing, reuse extractor instance
extractor = FrameExtractor(target_frames=10)

for video_path in video_list:
    try:
        frames = extractor.extract_frames(video_path)
        # Process frames...
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
```

## API Reference

### FrameExtractor Class

#### Constructor
```python
FrameExtractor(target_frames: int = 10)
```

**Parameters:**
- `target_frames`: Number of frames to extract (default: 10)

#### Methods

##### extract_frames(video_path)
Extract evenly spaced frames from a video file.

**Parameters:**
- `video_path`: Path to video file (str or Path)

**Returns:**
- List of numpy arrays representing extracted frames

**Raises:**
- `FileNotFoundError`: If video file doesn't exist
- `ValueError`: If video is invalid or has zero frames
- `RuntimeError`: If frame extraction fails

##### _get_video_metadata()
Get video metadata including FPS, frame count, and resolution.

**Returns:**
- Dictionary with keys: 'fps', 'total_frames', 'width', 'height', 'duration'

##### _compute_frame_indices(total_frames, target_frames)
Compute evenly spaced frame indices.

**Parameters:**
- `total_frames`: Total number of frames in video
- `target_frames`: Number of frames to extract

**Returns:**
- List of frame indices to extract

##### _extract_frames_by_indices(frame_indices)
Extract frames at specified indices.

**Parameters:**
- `frame_indices`: List of frame indices to extract

**Returns:**
- List of extracted frames as numpy arrays

##### _cleanup()
Clean up video capture resources.

### Convenience Functions

#### extract_frames_from_video(video_path, target_frames=10)
Convenience function to extract frames from a video file.

**Parameters:**
- `video_path`: Path to video file
- `target_frames`: Number of frames to extract (default: 10)

**Returns:**
- List of extracted frames as numpy arrays

#### extract_frames_with_metadata(video_path, target_frames=10)
Extract frames from a video file and return metadata.

**Parameters:**
- `video_path`: Path to video file
- `target_frames`: Number of frames to extract (default: 10)

**Returns:**
- Tuple of (frames, metadata) where frames is a list of numpy arrays and metadata is a dictionary

## Examples

### Basic Usage Example

```python
from preprocessing.frame_extractor import FrameExtractor
import cv2

def process_shrimp_video(video_path):
    """Process a shrimp counting video."""
    try:
        # Extract frames
        extractor = FrameExtractor(target_frames=10)
        frames = extractor.extract_frames(video_path)
        
        print(f"Successfully extracted {len(frames)} frames")
        
        # Process each frame
        for i, frame in enumerate(frames):
            # Convert BGR to RGB for processing
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame for shrimp detection
            # ... shrimp detection code ...
            
            print(f"Processed frame {i+1}/{len(frames)}")
        
        return frames
        
    except Exception as e:
        print(f"Error processing video {video_path}: {e}")
        return None

# Usage
frames = process_shrimp_video("shrimp_video.mp4")
```

### Batch Processing Example

```python
from pathlib import Path
from preprocessing.frame_extractor import FrameExtractor

def batch_extract_frames(video_directory, output_directory):
    """Extract frames from multiple videos."""
    video_dir = Path(video_directory)
    output_dir = Path(output_directory)
    output_dir.mkdir(exist_ok=True)
    
    # Get all video files
    video_files = list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.avi"))
    
    extractor = FrameExtractor(target_frames=10)
    
    results = []
    
    for video_file in video_files:
        try:
            print(f"Processing {video_file.name}...")
            
            # Extract frames
            frames = extractor.extract_frames(video_file)
            
            # Save frames
            video_output_dir = output_dir / video_file.stem
            video_output_dir.mkdir(exist_ok=True)
            
            for i, frame in enumerate(frames):
                frame_path = video_output_dir / f"frame_{i:03d}.jpg"
                cv2.imwrite(str(frame_path), frame)
            
            results.append({
                'video': video_file.name,
                'frames_extracted': len(frames),
                'status': 'success'
            })
            
            print(f"✓ Extracted {len(frames)} frames from {video_file.name}")
            
        except Exception as e:
            results.append({
                'video': video_file.name,
                'frames_extracted': 0,
                'status': 'failed',
                'error': str(e)
            })
            print(f"✗ Failed to process {video_file.name}: {e}")
    
    return results

# Usage
results = batch_extract_frames("videos/", "extracted_frames/")
```

### Integration with Configuration

```python
from core.config_loader import get_config
from preprocessing.frame_extractor import FrameExtractor

def extract_frames_with_config(video_path):
    """Extract frames using system configuration."""
    config = get_config()
    
    # Use configuration values
    target_frames = config.video_processing.frames_to_extract
    frame_sampling = config.video_processing.frame_sampling_method
    
    if frame_sampling == "uniform":
        extractor = FrameExtractor(target_frames=target_frames)
        frames = extractor.extract_frames(video_path)
        return frames
    else:
        # Handle other sampling methods
        raise ValueError(f"Unsupported sampling method: {frame_sampling}")

# Usage
frames = extract_frames_with_config("shrimp_video.mp4")
```

## Integration with Shrimp Counting System

### Integration Points

1. **Preprocessing Pipeline**: FrameExtractor is part of the preprocessing module
2. **Configuration Integration**: Uses system configuration for frame count and sampling
3. **Error Handling**: Integrates with system logging and error handling
4. **Performance Monitoring**: Provides timing information for performance analysis

### Typical Workflow

```python
# 1. Load configuration
config = get_config()

# 2. Extract frames
extractor = FrameExtractor(target_frames=config.video_processing.frames_to_extract)
frames = extractor.extract_frames(video_path)

# 3. Preprocess frames
preprocessor = ImagePreprocessor(config.model.input_image_size)
processed_frames = [preprocessor.preprocess(frame) for frame in frames]

# 4. Run inference
model = ModelLoader().load_model(config.model.weights_path)
predictions = [model.predict(frame) for frame in processed_frames]

# 5. Track and count
tracker = TrackManager()
tracker.update_tracks(predictions)
count = tracker.get_shrimp_count()
```

### Error Handling Integration

```python
from core.logging import get_logger

logger = get_logger(__name__)

def robust_frame_extraction(video_path):
    """Robust frame extraction with system integration."""
    try:
        extractor = FrameExtractor()
        frames = extractor.extract_frames(video_path)
        
        logger.info(f"Successfully extracted {len(frames)} frames from {video_path}")
        return frames, None
        
    except FileNotFoundError as e:
        logger.error(f"Video file not found: {video_path}")
        return None, str(e)
        
    except ValueError as e:
        logger.error(f"Invalid video file: {video_path} - {e}")
        return None, str(e)
        
    except RuntimeError as e:
        logger.error(f"Frame extraction failed for {video_path}: {e}")
        return None, str(e)
        
    except Exception as e:
        logger.error(f"Unexpected error during frame extraction: {e}")
        return None, str(e)
```

## Best Practices

### 1. Error Handling
- Always wrap frame extraction in try-catch blocks
- Handle specific exceptions (FileNotFoundError, ValueError, RuntimeError)
- Log errors with appropriate severity levels

### 2. Resource Management
- FrameExtractor automatically manages OpenCV resources
- Use context managers for custom resource management if needed
- Clean up temporary files after processing

### 3. Performance Optimization
- Reuse FrameExtractor instances for batch processing
- Consider frame resolution and memory usage
- Use appropriate target frame counts based on video duration

### 4. Configuration Integration
- Use system configuration for frame count and sampling
- Support environment variable overrides
- Validate configuration values before use

### 5. Testing
- Test with various video formats and codecs
- Test edge cases (empty videos, corrupted files, etc.)
- Test performance with different video sizes

## Troubleshooting

### Common Issues

#### 1. Slow Frame Extraction
```python
# Problem: Slow extraction for large videos
# Solution: Use appropriate target frame count
extractor = FrameExtractor(target_frames=10)  # Instead of 100
```

#### 2. Memory Issues
```python
# Problem: High memory usage for large videos
# Solution: Process videos in smaller batches
def process_large_video(video_path, batch_size=5):
    extractor = FrameExtractor(target_frames=batch_size)
    # Process in batches...
```

#### 3. Codec Compatibility
```python
# Problem: Some videos fail to open
# Solution: Check codec support and file integrity
try:
    extractor = FrameExtractor()
    frames = extractor.extract_frames(video_path)
except RuntimeError:
    print("Video codec may not be supported")
```

#### 4. Inconsistent Frame Extraction
```python
# Problem: Different frame counts for same video
# Solution: Use consistent target frame count and sampling method
extractor = FrameExtractor(target_frames=10)  # Always use same count
```

### Debug Information

Enable debug logging to troubleshoot issues:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# This will show detailed frame extraction logs
extractor = FrameExtractor()
frames = extractor.extract_frames("video.mp4")
```

## Conclusion

The FrameExtractor module provides a robust, efficient, and well-integrated solution for extracting frames from videos in the Shrimp Counting System. It handles various edge cases, provides comprehensive error handling, and integrates seamlessly with the system's configuration and logging infrastructure.

For more examples and detailed usage, see the `examples/frame_extraction_example.py` file in the project repository.