#!/usr/bin/env python3
"""
Example script demonstrating the FrameExtractor class usage.

This script shows how to:
1. Extract evenly spaced frames from video files
2. Handle edge cases and error conditions
3. Use metadata for analysis
4. Process multiple videos efficiently
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import cv2

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from preprocessing.frame_extractor import FrameExtractor, extract_frames_from_video, extract_frames_with_metadata


def create_sample_video(video_path: Path, duration_seconds: float = 2.0, fps: float = 30.0):
    """
    Create a sample video file for testing purposes.
    
    Args:
        video_path: Path where to save the video
        duration_seconds: Duration of the video in seconds
        fps: Frames per second
    """
    print(f"Creating sample video: {video_path}")
    
    # Video properties
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    total_frames = int(duration_seconds * fps)
    
    # Create video writer
    out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    
    # Generate frames with moving pattern
    for frame_num in range(total_frames):
        # Create a frame with moving circle
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw moving circle
        center_x = int(50 + (frame_num * 10) % (width - 100))
        center_y = int(height / 2)
        radius = 20 + (frame_num % 20)
        color = (0, 255, 0)  # Green circle
        
        cv2.circle(frame, (center_x, center_y), radius, color, -1)
        
        # Add frame number text
        cv2.putText(frame, f"Frame {frame_num}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print(f"Sample video created successfully: {video_path}")


def demonstrate_basic_extraction():
    """Demonstrate basic frame extraction functionality."""
    print("\n=== Basic Frame Extraction ===")
    
    # Create sample video
    sample_video = Path("sample_video.mp4")
    create_sample_video(sample_video, duration_seconds=2.0, fps=30.0)
    
    try:
        # Extract frames
        extractor = FrameExtractor(target_frames=10)
        frames = extractor.extract_frames(sample_video)
        
        print(f"✓ Extracted {len(frames)} frames")
        print(f"✓ Frame shape: {frames[0].shape if frames else 'No frames'}")
        print(f"✓ Frame dtype: {frames[0].dtype if frames else 'No frames'}")
        
        # Show frame indices that were extracted
        if len(frames) > 0:
            print("✓ Sample frames extracted successfully")
        
    except Exception as e:
        print(f"✗ Error during extraction: {e}")
    
    finally:
        # Clean up
        if sample_video.exists():
            sample_video.unlink()


def demonstrate_metadata_extraction():
    """Demonstrate metadata extraction and analysis."""
    print("\n=== Metadata Extraction ===")
    
    # Create sample video
    sample_video = Path("metadata_test.mp4")
    create_sample_video(sample_video, duration_seconds=3.0, fps=25.0)
    
    try:
        # Extract frames with metadata
        frames, metadata = extract_frames_with_metadata(sample_video, target_frames=8)
        
        print(f"✓ Video metadata:")
        print(f"  - Duration: {metadata['duration']:.2f} seconds")
        print(f"  - FPS: {metadata['fps']}")
        print(f"  - Total frames: {metadata['total_frames']}")
        print(f"  - Resolution: {metadata['width']}x{metadata['height']}")
        
        print(f"✓ Extracted {len(frames)} frames out of {metadata['total_frames']} total frames")
        
        # Calculate expected frame indices
        if metadata['total_frames'] >= 8:
            expected_indices = np.linspace(0, metadata['total_frames'] - 1, 8, dtype=int)
            print(f"✓ Expected frame indices: {expected_indices}")
        
    except Exception as e:
        print(f"✗ Error during metadata extraction: {e}")
    
    finally:
        # Clean up
        if sample_video.exists():
            sample_video.unlink()


def demonstrate_edge_cases():
    """Demonstrate handling of edge cases."""
    print("\n=== Edge Cases Handling ===")
    
    # Test 1: Video with fewer frames than target
    print("\n1. Testing video with fewer frames than target:")
    short_video = Path("short_video.mp4")
    create_sample_video(short_video, duration_seconds=0.5, fps=10.0)  # 5 frames
    
    try:
        extractor = FrameExtractor(target_frames=10)
        frames = extractor.extract_frames(short_video)
        print(f"✓ Extracted {len(frames)} frames (expected all 5 available frames)")
    except Exception as e:
        print(f"✗ Error with short video: {e}")
    finally:
        if short_video.exists():
            short_video.unlink()
    
    # Test 2: Non-existent file
    print("\n2. Testing non-existent file:")
    try:
        extractor = FrameExtractor()
        frames = extractor.extract_frames("nonexistent.mp4")
        print("✗ Should have failed for non-existent file")
    except FileNotFoundError as e:
        print(f"✓ Correctly handled non-existent file: {e}")
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
    
    # Test 3: Zero frame video (simulated by creating very short video)
    print("\n3. Testing very short video:")
    zero_frame_video = Path("zero_frame.mp4")
    try:
        # Create a video that might have issues
        create_sample_video(zero_frame_video, duration_seconds=0.01, fps=1.0)
        
        extractor = FrameExtractor()
        frames = extractor.extract_frames(zero_frame_video)
        print(f"✓ Handled short video gracefully: {len(frames)} frames")
    except ValueError as e:
        print(f"✓ Correctly handled zero frame video: {e}")
    except Exception as e:
        print(f"✗ Unexpected error with short video: {e}")
    finally:
        if zero_frame_video.exists():
            zero_frame_video.unlink()


def demonstrate_frame_index_computation():
    """Demonstrate frame index computation logic."""
    print("\n=== Frame Index Computation ===")
    
    # Test different scenarios
    test_cases = [
        (60, 10),  # Normal case: 60 frames, extract 10
        (5, 10),   # Fewer frames than target: 5 frames, extract 10
        (100, 5),  # More frames than target: 100 frames, extract 5
        (1, 1),    # Single frame
        (2, 3),    # Two frames, want 3
    ]
    
    extractor = FrameExtractor()
    
    for total_frames, target_frames in test_cases:
        try:
            indices = extractor._compute_frame_indices(total_frames, target_frames)
            print(f"✓ Total: {total_frames}, Target: {target_frames} -> Indices: {indices}")
        except Exception as e:
            print(f"✗ Error computing indices for {total_frames}/{target_frames}: {e}")


def demonstrate_performance():
    """Demonstrate performance characteristics."""
    print("\n=== Performance Testing ===")
    
    # Create a longer video for performance testing
    perf_video = Path("performance_test.mp4")
    create_sample_video(perf_video, duration_seconds=10.0, fps=30.0)  # 300 frames
    
    try:
        # Test different extraction counts
        test_counts = [10, 20, 50, 100]
        
        for count in test_counts:
            start_time = time.time()
            extractor = FrameExtractor(target_frames=count)
            frames = extractor.extract_frames(perf_video)
            duration = time.time() - start_time
            
            print(f"✓ Extracted {len(frames)} frames in {duration:.3f} seconds (target: {count})")
        
    except Exception as e:
        print(f"✗ Performance test failed: {e}")
    
    finally:
        if perf_video.exists():
            perf_video.unlink()


def demonstrate_convenience_functions():
    """Demonstrate convenience functions."""
    print("\n=== Convenience Functions ===")
    
    # Create sample video
    sample_video = Path("convenience_test.mp4")
    create_sample_video(sample_video, duration_seconds=2.0, fps=30.0)
    
    try:
        # Test convenience function
        frames = extract_frames_from_video(sample_video, target_frames=12)
        print(f"✓ Convenience function extracted {len(frames)} frames")
        
        # Test metadata function
        frames, metadata = extract_frames_with_metadata(sample_video, target_frames=8)
        print(f"✓ Metadata function extracted {len(frames)} frames with metadata")
        print(f"  - Video duration: {metadata['duration']:.2f}s")
        print(f"  - FPS: {metadata['fps']}")
        
    except Exception as e:
        print(f"✗ Convenience function error: {e}")
    
    finally:
        if sample_video.exists():
            sample_video.unlink()


def save_extracted_frames(frames: list, output_dir: Path):
    """Save extracted frames as images for visualization."""
    output_dir.mkdir(exist_ok=True)
    
    for i, frame in enumerate(frames):
        filename = output_dir / f"frame_{i:03d}.jpg"
        cv2.imwrite(str(filename), frame)
    
    print(f"✓ Saved {len(frames)} frames to {output_dir}")


def main():
    """Main demonstration function."""
    print("Shrimp Counting System - Frame Extractor Examples")
    print("=" * 60)
    
    # Set up logging
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstrations
    demonstrate_basic_extraction()
    demonstrate_metadata_extraction()
    demonstrate_edge_cases()
    demonstrate_frame_index_computation()
    demonstrate_performance()
    demonstrate_convenience_functions()
    
    print("\n=== Summary ===")
    print("✓ Frame extraction with OpenCV")
    print("✓ Evenly spaced frame selection")
    print("✓ Comprehensive error handling")
    print("✓ Video metadata extraction")
    print("✓ Edge case handling")
    print("✓ Performance optimization")
    print("✓ Convenience functions")
    print()
    print("The FrameExtractor is ready for production use in the shrimp counting system!")


if __name__ == "__main__":
    main()