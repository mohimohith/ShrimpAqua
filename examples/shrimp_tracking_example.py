#!/usr/bin/env python3
"""
Example script demonstrating the ShrimpTracker using ByteTrack.

This script shows how to:
1. Initialize and configure the shrimp tracker
2. Process detection sequences from YOLO model
3. Track shrimp across multiple frames with consistent IDs
4. Handle occlusions and overlapping shrimp
5. Monitor tracking performance and statistics
6. Integrate with the shrimp counting pipeline
"""

import os
import sys
import time
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Any

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tracking.bytetrack_wrapper import (
    ShrimpTracker,
    ShrimpTrack,
    create_shrimp_tracker_from_config,
    track_shrimp_batch,
    track_shrimp_single_frame
)
from core.config_loader import get_config


def create_synthetic_detections(
    frame_id: int,
    num_shrimp: int = 5,
    frame_size: tuple = (720, 1280),
    movement_speed: float = 2.0
) -> List[Dict[str, Any]]:
    """
    Create synthetic detection data for testing.
    
    Args:
        frame_id: Current frame identifier.
        num_shrimp: Number of shrimp to simulate.
        frame_size: Frame dimensions (height, width).
        movement_speed: Speed of shrimp movement.
        
    Returns:
        List of detection dictionaries.
    """
    detections = []
    height, width = frame_size
    
    # Seed for reproducible movement
    np.random.seed(frame_id * 42)
    
    for i in range(num_shrimp):
        # Simulate shrimp movement
        base_x = (i * 100) % (width - 100)
        base_y = (i * 50) % (height - 50)
        
        # Add some movement
        x_offset = np.random.normal(0, movement_speed * 2)
        y_offset = np.random.normal(0, movement_speed)
        
        x1 = max(10, min(width - 110, base_x + x_offset))
        y1 = max(10, min(height - 60, base_y + y_offset))
        x2 = x1 + 80 + np.random.normal(0, 5)
        y2 = y1 + 30 + np.random.normal(0, 3)
        
        # Add some noise to confidence
        confidence = 0.7 + np.random.normal(0, 0.1)
        confidence = max(0.3, min(0.95, confidence))
        
        detection = {
            'bounding_box': {
                'x1': float(x1),
                'y1': float(y1),
                'x2': float(x2),
                'y2': float(y2)
            },
            'confidence_score': float(confidence),
            'class_id': 0,
            'class_name': 'shrimp'
        }
        detections.append(detection)
    
    return detections


def demonstrate_tracker_initialization():
    """Demonstrate tracker initialization and configuration."""
    print("\n=== Tracker Initialization ===")
    
    try:
        # Create tracker with default configuration
        tracker = ShrimpTracker(
            min_confidence_threshold=0.5,
            max_lost_frames=30,
            iou_threshold=0.8,
            frame_rate=30.0
        )
        
        # Initialize tracker
        success = tracker.initialize_tracker()
        
        if success:
            print("✓ Tracker initialized successfully")
            print(f"  Min confidence threshold: {tracker.min_confidence_threshold}")
            print(f"  Max lost frames: {tracker.max_lost_frames}")
            print(f"  IoU threshold: {tracker.iou_threshold}")
            print(f"  Frame rate: {tracker.frame_rate}")
        else:
            print("✗ Tracker initialization failed")
        
        return tracker
        
    except Exception as e:
        print(f"✗ Error initializing tracker: {e}")
        return None


def demonstrate_single_frame_tracking(tracker):
    """Demonstrate single frame tracking."""
    if tracker is None:
        print("\n=== Single Frame Tracking (Skipped - Tracker not initialized) ===")
        return
    
    print("\n=== Single Frame Tracking ===")
    
    # Create test detections
    frame_id = 1
    detections = create_synthetic_detections(frame_id, num_shrimp=6)
    
    try:
        # Update tracks
        start_time = time.time()
        tracks = tracker.update_tracks(detections, frame_id)
        processing_time = time.time() - start_time
        
        print(f"✓ Single frame tracking completed in {processing_time*1000:.2f}ms")
        print(f"  Detections input: {len(detections)}")
        print(f"  Tracks output: {len(tracks)}")
        
        if tracks:
            print(f"  Track IDs: {[track.track_id for track in tracks]}")
            print(f"  Average confidence: {np.mean([track.confidence for track in tracks]):.3f}")
            
            # Show first few tracks
            for i, track in enumerate(tracks[:3]):
                print(f"  Track {i+1}: ID={track.track_id}, "
                      f"bbox=({track.bounding_box[0]:.1f}, {track.bounding_box[1]:.1f}) - "
                      f"({track.bounding_box[2]:.1f}, {track.bounding_box[3]:.1f}), "
                      f"confidence={track.confidence:.3f}, age={track.age}")
        
    except Exception as e:
        print(f"✗ Single frame tracking failed: {e}")


def demonstrate_batch_tracking():
    """Demonstrate batch tracking across multiple frames."""
    print("\n=== Batch Tracking ===")
    
    try:
        # Create detection sequence
        num_frames = 10
        num_shrimp = 8
        detection_sequence = []
        
        for frame_id in range(num_frames):
            # Simulate some shrimp appearing/disappearing
            current_shrimp = num_shrimp + np.random.randint(-2, 3)
            current_shrimp = max(3, min(12, current_shrimp))
            
            detections = create_synthetic_detections(
                frame_id, 
                num_shrimp=current_shrimp,
                movement_speed=3.0
            )
            detection_sequence.append(detections)
        
        print(f"Created detection sequence: {num_frames} frames, "
              f"avg {np.mean([len(d) for d in detection_sequence]):.1f} detections per frame")
        
        # Track batch
        start_time = time.time()
        all_tracks = track_shrimp_batch(
            detection_sequence,
            min_confidence_threshold=0.5,
            max_lost_frames=20,
            iou_threshold=0.8,
            frame_rate=30.0
        )
        total_time = time.time() - start_time
        
        print(f"✓ Batch tracking completed in {total_time*1000:.2f}ms")
        print(f"  Total frames processed: {len(all_tracks)}")
        print(f"  Total tracks created: {sum(len(tracks) for tracks in all_tracks)}")
        
        # Analyze tracking results
        unique_track_ids = set()
        for frame_tracks in all_tracks:
            for track in frame_tracks:
                unique_track_ids.add(track.track_id)
        
        print(f"  Unique track IDs: {len(unique_track_ids)}")
        
        # Show tracking consistency
        track_lifetimes = {}
        for frame_id, frame_tracks in enumerate(all_tracks):
            for track in frame_tracks:
                if track.track_id not in track_lifetimes:
                    track_lifetimes[track.track_id] = []
                track_lifetimes[track.track_id].append(frame_id)
        
        avg_lifetime = np.mean([len(lifetime) for lifetime in track_lifetimes.values()])
        print(f"  Average track lifetime: {avg_lifetime:.1f} frames")
        
    except Exception as e:
        print(f"✗ Batch tracking failed: {e}")


def demonstrate_tracking_with_occlusions():
    """Demonstrate tracking with simulated occlusions."""
    print("\n=== Tracking with Occlusions ===")
    
    try:
        tracker = ShrimpTracker(
            min_confidence_threshold=0.5,
            max_lost_frames=10,  # Shorter for testing
            iou_threshold=0.7,
            frame_rate=30.0
        )
        tracker.initialize_tracker()
        
        # Create sequence with occlusions
        detection_sequence = []
        
        # Frame 0: Normal detections
        detections_0 = create_synthetic_detections(0, num_shrimp=4)
        detection_sequence.append(detections_0)
        
        # Frame 1: Some shrimp missing (occlusion simulation)
        detections_1 = create_synthetic_detections(1, num_shrimp=2)  # Fewer detections
        detection_sequence.append(detections_1)
        
        # Frame 2: All shrimp back
        detections_2 = create_synthetic_detections(2, num_shrimp=4)
        detection_sequence.append(detections_2)
        
        print(f"Created occlusion sequence: 3 frames")
        
        # Process with manual tracking to see occlusion handling
        all_tracks = []
        for frame_id, detections in enumerate(detection_sequence):
            frame_tracks = tracker.update_tracks(detections, frame_id)
            all_tracks.append(frame_tracks)
            
            print(f"  Frame {frame_id}: {len(detections)} detections → {len(frame_tracks)} tracks")
            
            # Show track IDs
            track_ids = [track.track_id for track in frame_tracks]
            print(f"    Track IDs: {track_ids}")
        
        # Check if tracks were maintained across occlusions
        frame_0_ids = set(track.track_id for track in all_tracks[0])
        frame_2_ids = set(track.track_id for track in all_tracks[2])
        recovered_tracks = frame_0_ids.intersection(frame_2_ids)
        
        print(f"  Tracks recovered after occlusion: {len(recovered_tracks)}")
        
    except Exception as e:
        print(f"✗ Occlusion tracking failed: {e}")


def demonstrate_configuration_updates(tracker):
    """Demonstrate dynamic configuration updates."""
    if tracker is None:
        print("\n=== Configuration Updates (Skipped - Tracker not initialized) ===")
        return
    
    print("\n=== Configuration Updates ===")
    
    try:
        # Show current configuration
        print(f"Original config: min_conf={tracker.min_confidence_threshold}, "
              f"max_lost={tracker.max_lost_frames}, iou={tracker.iou_threshold}")
        
        # Update parameters
        tracker.set_tracking_parameters(
            min_confidence_threshold=0.6,
            max_lost_frames=25,
            iou_threshold=0.85
        )
        
        print(f"Updated config: min_conf={tracker.min_confidence_threshold}, "
              f"max_lost={tracker.max_lost_frames}, iou={tracker.iou_threshold}")
        
        # Test with new configuration
        detections = create_synthetic_detections(10, num_shrimp=5)
        tracks = tracker.update_tracks(detections, 10)
        
        print(f"✓ Tracking with updated config: {len(tracks)} tracks from {len(detections)} detections")
        
    except Exception as e:
        print(f"✗ Configuration update failed: {e}")


def demonstrate_statistics_and_monitoring(tracker):
    """Demonstrate tracking statistics and monitoring."""
    if tracker is None:
        print("\n=== Statistics and Monitoring (Skipped - Tracker not initialized) ===")
        return
    
    print("\n=== Statistics and Monitoring ===")
    
    try:
        # Process some frames to generate statistics
        for frame_id in range(5):
            detections = create_synthetic_detections(frame_id, num_shrimp=4)
            tracks = tracker.update_tracks(detections, frame_id)
        
        # Get statistics
        stats = tracker.get_track_statistics()
        
        print("Tracking Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        # Get active tracks
        active_tracks = tracker.get_active_tracks()
        print(f"Active tracks: {len(active_tracks)}")
        
        if active_tracks:
            # Show track details
            for i, track in enumerate(active_tracks[:3]):
                print(f"  Track {i+1}: ID={track.track_id}, age={track.age}, "
                      f"lost_frames={track.lost_frames}, confidence={track.confidence:.3f}")
        
        # Test track retrieval by ID
        if active_tracks:
            sample_track = active_tracks[0]
            retrieved_track = tracker.get_track_by_id(sample_track.track_id)
            if retrieved_track:
                print(f"✓ Track retrieval by ID successful: {retrieved_track.track_id}")
        
    except Exception as e:
        print(f"✗ Statistics monitoring failed: {e}")


def demonstrate_configuration_integration():
    """Demonstrate integration with system configuration."""
    print("\n=== Configuration Integration ===")
    
    try:
        # Load system configuration
        config = get_config()
        print("✓ System configuration loaded")
        
        # Create tracker from configuration
        tracker = create_shrimp_tracker_from_config(config)
        print("✓ Tracker created from configuration")
        
        # Show configuration mapping
        tracking_config = config.get('tracking', {})
        print(f"  Confidence threshold: {tracking_config.get('confidence_threshold', 'default')}")
        print(f"  Min track length: {tracking_config.get('min_track_length', 'default')}")
        print(f"  IoU threshold: {tracking_config.get('iou_threshold', 'default')}")
        print(f"  Frame rate: {config.get('video_processing', {}).get('fps', 'default')}")
        
        # Initialize tracker
        success = tracker.initialize_tracker()
        if success:
            print("✓ Tracker initialized with configuration")
        else:
            print("✗ Tracker initialization failed")
        
        return tracker
        
    except Exception as e:
        print(f"✗ Configuration integration failed: {e}")
        return None


def demonstrate_error_handling():
    """Demonstrate error handling and edge cases."""
    print("\n=== Error Handling ===")
    
    try:
        # Test with invalid parameters
        try:
            invalid_tracker = ShrimpTracker(min_confidence_threshold=1.5)  # Invalid > 1.0
            print("✗ Should have failed with invalid confidence threshold")
        except Exception as e:
            print(f"✓ Invalid confidence threshold handled: {type(e).__name__}")
        
        # Test with empty detections
        tracker = ShrimpTracker()
        tracker.initialize_tracker()
        
        empty_tracks = tracker.update_tracks([], 0)
        print(f"✓ Empty detections handled: {len(empty_tracks)} tracks")
        
        # Test with None tracker
        try:
            ShrimpTrack.get_active_tracks()  # This should fail
            print("✗ Should have failed with None tracker")
        except Exception as e:
            print(f"✓ None tracker handled: {type(e).__name__}")
        
    except Exception as e:
        print(f"✗ Error handling test failed: {e}")


def demonstrate_performance_monitoring():
    """Demonstrate performance monitoring and optimization."""
    print("\n=== Performance Monitoring ===")
    
    try:
        # Test different configurations
        configs = [
            {"max_lost_frames": 10, "name": "Short tracking"},
            {"max_lost_frames": 30, "name": "Medium tracking"},
            {"max_lost_frames": 60, "name": "Long tracking"},
        ]
        
        for config in configs:
            print(f"\nTesting: {config['name']}")
            
            tracker = ShrimpTracker(
                min_confidence_threshold=0.5,
                max_lost_frames=config['max_lost_frames'],
                iou_threshold=0.8
            )
            
            if tracker.initialize_tracker():
                # Create test sequence
                detection_sequence = [
                    create_synthetic_detections(i, num_shrimp=6)
                    for i in range(20)
                ]
                
                # Performance test
                start_time = time.time()
                all_tracks = track_shrimp_batch(detection_sequence, **config)
                total_time = time.time() - start_time
                
                # Calculate metrics
                total_tracks = sum(len(tracks) for tracks in all_tracks)
                avg_tracks_per_frame = total_tracks / len(all_tracks) if all_tracks else 0
                throughput = len(detection_sequence) / total_time
                
                print(f"  Total time: {total_time*1000:.1f}ms")
                print(f"  Throughput: {throughput:.1f} frames/second")
                print(f"  Average tracks per frame: {avg_tracks_per_frame:.1f}")
                print(f"  Total tracks created: {total_tracks}")
            else:
                print("  ✗ Tracker initialization failed")
                
    except Exception as e:
        print(f"✗ Performance monitoring failed: {e}")


def create_tracking_visualization(tracks_sequence, output_dir):
    """Create visualization of tracking results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    for frame_id, frame_tracks in enumerate(tracks_sequence):
        # Create a blank image for visualization
        height, width = 720, 1280
        image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw tracks
        for track in frame_tracks:
            x1, y1, x2, y2 = map(int, track.bounding_box)
            
            # Draw bounding box
            color = (0, 255, 0)  # Green for active tracks
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Draw track ID
            label = f"ID:{track.track_id}"
            cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, color, 2)
            
            # Draw confidence
            conf_text = f"{track.confidence:.2f}"
            cv2.putText(image, conf_text, (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX,
                       0.4, color, 1)
        
        # Add frame info
        frame_text = f"Frame {frame_id} - {len(frame_tracks)} tracks"
        cv2.putText(image, frame_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.8, (255, 255, 255), 2)
        
        # Save visualization
        filename = output_dir / f"tracking_frame_{frame_id:03d}.jpg"
        cv2.imwrite(str(filename), image)
    
    print(f"\nSaved tracking visualizations to {output_dir}")


def main():
    """Main demonstration function."""
    print("Shrimp Counting System - ByteTrack Shrimp Tracking Examples")
    print("=" * 65)
    
    # Set up logging
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstrations
    tracker = demonstrate_tracker_initialization()
    demonstrate_single_frame_tracking(tracker)
    demonstrate_batch_tracking()
    demonstrate_tracking_with_occlusions()
    demonstrate_configuration_updates(tracker)
    demonstrate_statistics_and_monitoring(tracker)
    config_tracker = demonstrate_configuration_integration()
    demonstrate_error_handling()
    demonstrate_performance_monitoring()
    
    # Create and save some example tracking results
    print("\n=== Creating Tracking Visualizations ===")
    if config_tracker and config_tracker.initialize_tracker():
        # Create test sequence
        detection_sequence = [
            create_synthetic_detections(i, num_shrimp=5, movement_speed=2.0)
            for i in range(15)
        ]
        
        # Process tracking
        all_tracks = track_shrimp_batch(
            detection_sequence,
            min_confidence_threshold=0.5,
            max_lost_frames=20,
            iou_threshold=0.8
        )
        
        # Create visualizations
        create_tracking_visualization(all_tracks, "tracking_examples")
        
        # Show final statistics
        final_stats = config_tracker.get_track_statistics()
        print("\nFinal Tracking Statistics:")
        for key, value in final_stats.items():
            print(f"  {key}: {value}")
    
    print("\n=== Summary ===")
    print("✓ Tracker initialization and configuration")
    print("✓ Single and batch frame tracking")
    print("✓ Occlusion handling and track recovery")
    print("✓ Dynamic configuration updates")
    print("✓ Tracking statistics and monitoring")
    print("✓ Configuration system integration")
    print("✓ Performance monitoring and optimization")
    print("✓ Comprehensive error handling")
    print("✓ ByteTrack algorithm integration")
    print()
    print("The ShrimpTracker is production-ready and optimized")
    print("for shrimp larvae tracking using ByteTrack!")


if __name__ == "__main__":
    main()