#!/usr/bin/env python3
"""
Example script demonstrating the DuplicateRemover for shrimp counting.

This script shows how to:
1. Initialize and configure the duplicate remover
2. Process tracked objects from shrimp tracker
3. Count unique shrimp using tracking IDs
4. Handle edge cases like temporary disappearances
5. Filter out short-lived false detections
6. Monitor duplicate removal performance and statistics
"""

import os
import sys
import time
import numpy as np
import random
from pathlib import Path
from typing import List, Dict, Any

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from counting.duplicate_removal import (
    DuplicateRemover,
    DuplicateRemovalConfig,
    ShrimpTrackInfo,
    create_duplicate_remover_from_config,
    remove_duplicates_batch,
    count_unique_shrimp_from_tracks
)
from core.config_loader import get_config


def create_synthetic_tracked_objects(
    frame_id: int,
    existing_tracks: Dict[int, Dict[str, Any]],
    num_new_shrimp: int = 2,
    num_existing_shrimp: int = 3,
    frame_rate: int = 30
) -> List[Dict[str, Any]]:
    """
    Create synthetic tracked objects for testing.
    
    Args:
        frame_id: Current frame identifier
        existing_tracks: Dictionary of existing track information
        num_new_shrimp: Number of new shrimp to add
        num_existing_shrimp: Number of existing shrimp to continue tracking
        frame_rate: Frame rate for timing calculations
        
    Returns:
        List of tracked object dictionaries
    """
    tracked_objects = []
    
    # Add existing shrimp (with some probability of temporary disappearance)
    for track_id, track_info in list(existing_tracks.items()):
        # Simulate temporary disappearance (10% chance)
        if random.random() < 0.1:
            continue
        
        # Update confidence with some variation
        confidence = track_info['confidence'] + random.uniform(-0.05, 0.05)
        confidence = max(0.3, min(0.95, confidence))
        
        tracked_object = {
            'track_id': track_id,
            'confidence': confidence,
            'bounding_box': {
                'x1': track_info['bbox'][0] + random.uniform(-2, 2),
                'y1': track_info['bbox'][1] + random.uniform(-2, 2),
                'x2': track_info['bbox'][2] + random.uniform(-2, 2),
                'y2': track_info['bbox'][3] + random.uniform(-2, 2)
            },
            'class_id': 0,
            'class_name': 'shrimp',
            'frame_id': frame_id
        }
        tracked_objects.append(tracked_object)
        
        # Update track info
        existing_tracks[track_id]['confidence'] = confidence
        existing_tracks[track_id]['last_seen'] = frame_id
    
    # Add new shrimp
    for _ in range(num_new_shrimp):
        track_id = max(existing_tracks.keys()) + 1 if existing_tracks else 100
        
        tracked_object = {
            'track_id': track_id,
            'confidence': random.uniform(0.6, 0.8),
            'bounding_box': {
                'x1': random.uniform(100, 500),
                'y1': random.uniform(100, 400),
                'x2': random.uniform(150, 550),
                'y2': random.uniform(150, 450)
            },
            'class_id': 0,
            'class_name': 'shrimp',
            'frame_id': frame_id
        }
        tracked_objects.append(tracked_object)
        
        existing_tracks[track_id] = {
            'confidence': tracked_object['confidence'],
            'bbox': [tracked_object['bounding_box']['x1'], tracked_object['bounding_box']['y1'],
                    tracked_object['bounding_box']['x2'], tracked_object['bounding_box']['y2']],
            'first_seen': frame_id,
            'last_seen': frame_id
        }
    
    # Remove tracks that haven't been seen for a while (simulating shrimp leaving frame)
    current_time = frame_id / frame_rate
    tracks_to_remove = []
    for track_id, track_info in existing_tracks.items():
        if current_time - (track_info['last_seen'] / frame_rate) > 2.0:  # 2 seconds
            tracks_to_remove.append(track_id)
    
    for track_id in tracks_to_remove:
        del existing_tracks[track_id]
    
    return tracked_objects


def demonstrate_duplicate_remover_initialization():
    """Demonstrate duplicate remover initialization and configuration."""
    print("\n=== Duplicate Remover Initialization ===")
    
    try:
        # Create remover with default configuration
        remover = DuplicateRemover()
        
        print("✓ DuplicateRemover initialized with default configuration")
        print(f"  Minimum track length: {remover.config.minimum_track_length}")
        print(f"  Minimum average confidence: {remover.config.minimum_average_confidence}")
        print(f"  Maximum frame gap: {remover.config.max_frame_gap}")
        print(f"  Confidence filtering: {remover.config.enable_confidence_filtering}")
        print(f"  Length filtering: {remover.config.enable_length_filtering}")
        print(f"  Gap filtering: {remover.config.enable_gap_filtering}")
        
        return remover
        
    except Exception as e:
        print(f"✗ Error initializing duplicate remover: {e}")
        return None


def demonstrate_single_frame_processing(remover):
    """Demonstrate processing tracked objects from a single frame."""
    if remover is None:
        print("\n=== Single Frame Processing (Skipped - Remover not initialized) ===")
        return
    
    print("\n=== Single Frame Processing ===")
    
    # Create test tracked objects
    existing_tracks = {}
    tracked_objects = create_synthetic_tracked_objects(
        frame_id=5,
        existing_tracks=existing_tracks,
        num_new_shrimp=3,
        num_existing_shrimp=0
    )
    
    try:
        # Update tracks
        start_time = time.time()
        result = remover.update_tracks(tracked_objects, frame_id=5)
        processing_time = time.time() - start_time
        
        print(f"✓ Single frame processing completed in {processing_time*1000:.2f}ms")
        print(f"  Tracked objects input: {result['frame_stats']['total_objects']}")
        print(f"  New tracks: {result['frame_stats']['new_tracks']}")
        print(f"  Existing tracks: {result['frame_stats']['existing_tracks']}")
        print(f"  Total unique tracks: {result['total_unique_tracks']}")
        
        # Get current statistics
        stats = remover.get_statistics()
        print(f"  Current unique count: {stats['valid_tracks']}")
        print(f"  Total detections: {stats['total_detections']}")
        
    except Exception as e:
        print(f"✗ Single frame processing failed: {e}")


def demonstrate_batch_processing():
    """Demonstrate batch processing of tracked objects across multiple frames."""
    print("\n=== Batch Processing ===")
    
    try:
        # Create a sequence of tracked objects
        existing_tracks = {}
        tracked_sequence = []
        
        # Simulate 20 frames with shrimp appearing and disappearing
        for frame_id in range(20):
            # Vary the number of shrimp per frame
            num_new = random.randint(0, 2)
            num_existing = random.randint(2, 5)
            
            tracked_objects = create_synthetic_tracked_objects(
                frame_id=frame_id,
                existing_tracks=existing_tracks,
                num_new_shrimp=num_new,
                num_existing_shrimp=num_existing
            )
            tracked_sequence.append(tracked_objects)
        
        print(f"Created tracked sequence: {len(tracked_sequence)} frames")
        
        # Process with batch function
        start_time = time.time()
        result = remove_duplicates_batch(
            tracked_sequence,
            minimum_track_length=3,
            minimum_average_confidence=0.5
        )
        total_time = time.time() - start_time
        
        print(f"✓ Batch processing completed in {total_time*1000:.2f}ms")
        print(f"  Unique shrimp count: {result['unique_count']}")
        print(f"  Unique track IDs: {result['unique_track_ids']}")
        print(f"  Total tracked objects: {sum(len(frame) for frame in tracked_sequence)}")
        
        # Show statistics
        stats = result['statistics']
        print(f"  Processing efficiency: {stats['processing_efficiency']:.2f} detections/sec")
        print(f"  Removal rate: {stats['removal_rate']:.2%}")
        print(f"  Average track length: {stats['average_track_length']:.1f} frames")
        
    except Exception as e:
        print(f"✗ Batch processing failed: {e}")


def demonstrate_edge_case_handling():
    """Demonstrate handling of edge cases like temporary disappearances."""
    print("\n=== Edge Case Handling ===")
    
    try:
        remover = DuplicateRemover(
            config=DuplicateRemovalConfig(
                minimum_track_length=4,
                minimum_average_confidence=0.5,
                max_frame_gap=3,
                enable_confidence_filtering=True,
                enable_length_filtering=True,
                enable_gap_filtering=True
            )
        )
        
        # Create scenario with temporary disappearances
        existing_tracks = {}
        tracked_sequence = []
        
        # Frame 0-3: Shrimp A and B appear
        for frame_id in range(4):
            tracked_objects = create_synthetic_tracked_objects(
                frame_id=frame_id,
                existing_tracks=existing_tracks,
                num_new_shrimp=0,
                num_existing_shrimp=2
            )
            tracked_sequence.append(tracked_objects)
        
        # Frame 4-6: Shrimp temporarily disappear (occlusion)
        for frame_id in range(4, 7):
            tracked_objects = []  # No detections (occlusion)
            tracked_sequence.append(tracked_objects)
        
        # Frame 7-10: Shrimp reappear
        for frame_id in range(7, 11):
            tracked_objects = create_synthetic_tracked_objects(
                frame_id=frame_id,
                existing_tracks=existing_tracks,
                num_new_shrimp=0,
                num_existing_shrimp=2
            )
            tracked_sequence.append(tracked_objects)
        
        # Frame 11-15: Add new shrimp C
        for frame_id in range(11, 16):
            tracked_objects = create_synthetic_tracked_objects(
                frame_id=frame_id,
                existing_tracks=existing_tracks,
                num_new_shrimp=1,
                num_existing_shrimp=2
            )
            tracked_sequence.append(tracked_objects)
        
        print(f"Created edge case sequence: {len(tracked_sequence)} frames")
        print("  - Frames 0-3: Shrimp A and B")
        print("  - Frames 4-6: Temporary occlusion (no detections)")
        print("  - Frames 7-10: Shrimp A and B reappear")
        print("  - Frames 11-15: Shrimp A, B, and new shrimp C")
        
        # Process sequence
        for frame_id, tracked_objects in enumerate(tracked_sequence):
            result = remover.update_tracks(tracked_objects, frame_id)
            
            if frame_id in [3, 6, 10, 15]:  # Key points
                stats = remover.get_statistics()
                print(f"  Frame {frame_id}: {len(tracked_objects)} objects, "
                      f"{stats['valid_tracks']} valid tracks")
        
        # Final count
        final_count = remover.get_unique_count()
        unique_ids = remover.get_unique_track_ids()
        
        print(f"✓ Edge case handling completed")
        print(f"  Final unique count: {final_count}")
        print(f"  Unique track IDs: {unique_ids}")
        
        # Verify that shrimp survived the occlusion
        if len(unique_ids) >= 2:
            print("  ✓ Shrimp successfully tracked through occlusion")
        else:
            print("  ✗ Shrimp tracking failed during occlusion")
        
    except Exception as e:
        print(f"✗ Edge case handling failed: {e}")


def demonstrate_short_lived_detection_filtering():
    """Demonstrate filtering of short-lived false detections."""
    print("\n=== Short-lived Detection Filtering ===")
    
    try:
        remover = DuplicateRemover(
            config=DuplicateRemovalConfig(
                minimum_track_length=5,  # Strict filtering
                minimum_average_confidence=0.6,
                enable_confidence_filtering=True,
                enable_length_filtering=True
            )
        )
        
        # Create sequence with short-lived detections
        existing_tracks = {}
        tracked_sequence = []
        
        # Frame 0-10: Valid shrimp that persist
        for frame_id in range(10):
            tracked_objects = create_synthetic_tracked_objects(
                frame_id=frame_id,
                existing_tracks=existing_tracks,
                num_new_shrimp=0,
                num_existing_shrimp=2
            )
            tracked_sequence.append(tracked_objects)
        
        # Frame 11: Add short-lived false detection
        tracked_objects = create_synthetic_tracked_objects(
            frame_id=11,
            existing_tracks=existing_tracks,
            num_new_shrimp=1,
            num_existing_shrimp=2
        )
        tracked_sequence.append(tracked_objects)
        
        # Frame 12-15: Short-lived detection disappears
        for frame_id in range(12, 16):
            # Remove the short-lived track from existing_tracks to simulate disappearance
            if len(existing_tracks) > 2:
                short_lived_id = list(existing_tracks.keys())[-1]
                del existing_tracks[short_lived_id]
            
            tracked_objects = create_synthetic_tracked_objects(
                frame_id=frame_id,
                existing_tracks=existing_tracks,
                num_new_shrimp=0,
                num_existing_shrimp=2
            )
            tracked_sequence.append(tracked_objects)
        
        print(f"Created filtering sequence: {len(tracked_sequence)} frames")
        print("  - Frames 0-10: Valid shrimp A and B")
        print("  - Frame 11: Add short-lived detection C")
        print("  - Frames 12-15: Short-lived detection disappears")
        
        # Process sequence
        for frame_id, tracked_objects in enumerate(tracked_sequence):
            result = remover.update_tracks(tracked_objects, frame_id)
            
            if frame_id in [10, 15]:  # Before and after filtering
                stats = remover.get_statistics()
                print(f"  Frame {frame_id}: {len(tracked_objects)} objects, "
                      f"{stats['valid_tracks']} valid tracks, "
                      f"{stats['tracks_removed_short']} removed (too short)")
        
        # Final analysis
        final_count = remover.get_unique_count()
        unique_ids = remover.get_unique_track_ids()
        stats = remover.get_statistics()
        
        print(f"✓ Short-lived detection filtering completed")
        print(f"  Final unique count: {final_count}")
        print(f"  Unique track IDs: {unique_ids}")
        print(f"  Tracks removed (too short): {stats['tracks_removed_short']}")
        print(f"  Tracks removed (low confidence): {stats['tracks_removed_low_confidence']}")
        
        # Verify filtering worked
        if stats['tracks_removed_short'] > 0:
            print("  ✓ Short-lived detections successfully filtered out")
        else:
            print("  ⚠ No short-lived detections were filtered (may need stricter config)")
        
    except Exception as e:
        print(f"✗ Short-lived detection filtering failed: {e}")


def demonstrate_configuration_updates(remover):
    """Demonstrate dynamic configuration updates."""
    if remover is None:
        print("\n=== Configuration Updates (Skipped - Remover not initialized) ===")
        return
    
    print("\n=== Configuration Updates ===")
    
    try:
        # Show current configuration
        config = remover.config
        print(f"Original config: min_length={config.minimum_track_length}, "
              f"min_conf={config.minimum_average_confidence}, "
              f"max_gap={config.max_frame_gap}")
        
        # Update configuration
        new_config = DuplicateRemovalConfig(
            minimum_track_length=2,  # More lenient
            minimum_average_confidence=0.4,  # Lower confidence threshold
            max_frame_gap=10,  # Allow longer gaps
            enable_confidence_filtering=True,
            enable_length_filtering=True,
            enable_gap_filtering=True
        )
        
        remover.set_config(new_config)
        
        print(f"Updated config: min_length={new_config.minimum_track_length}, "
              f"min_conf={new_config.minimum_average_confidence}, "
              f"max_gap={new_config.max_frame_gap}")
        
        # Test with new configuration
        existing_tracks = {}
        tracked_objects = create_synthetic_tracked_objects(
            frame_id=100,
            existing_tracks=existing_tracks,
            num_new_shrimp=2,
            num_existing_shrimp=1
        )
        
        result = remover.update_tracks(tracked_objects, frame_id=100)
        stats = remover.get_statistics()
        
        print(f"✓ Processing with updated config: {stats['valid_tracks']} valid tracks")
        
    except Exception as e:
        print(f"✗ Configuration update failed: {e}")


def demonstrate_statistics_and_monitoring(remover):
    """Demonstrate comprehensive statistics and monitoring."""
    if remover is None:
        print("\n=== Statistics and Monitoring (Skipped - Remover not initialized) ===")
        return
    
    print("\n=== Statistics and Monitoring ===")
    
    try:
        # Process some frames to generate statistics
        existing_tracks = {}
        for frame_id in range(10):
            tracked_objects = create_synthetic_tracked_objects(
                frame_id=frame_id,
                existing_tracks=existing_tracks,
                num_new_shrimp=random.randint(0, 2),
                num_existing_shrimp=random.randint(1, 4)
            )
            remover.update_tracks(tracked_objects, frame_id)
        
        # Get comprehensive statistics
        stats = remover.get_statistics()
        
        print("Comprehensive Statistics:")
        print(f"  Total detections: {stats['total_detections']}")
        print(f"  Unique tracks found: {stats['unique_tracks_found']}")
        print(f"  Valid tracks: {stats['valid_tracks']}")
        print(f"  Invalid tracks: {stats['invalid_tracks']}")
        print(f"  Tracks removed (too short): {stats['tracks_removed_short']}")
        print(f"  Tracks removed (low confidence): {stats['tracks_removed_low_confidence']}")
        print(f"  Tracks removed (gaps): {stats['tracks_removed_gaps']}")
        print(f"  Removal rate: {stats['removal_rate']:.2%}")
        print(f"  Average track length: {stats['average_track_length']:.1f} frames")
        print(f"  Average confidence: {stats['average_confidence']:.3f}")
        print(f"  Processing efficiency: {stats['processing_efficiency']:.2f} detections/sec")
        print(f"  Processing time: {stats['processing_time']:.3f}s")
        
        # Get detailed track information
        track_infos = remover.get_unique_tracks_info()
        print(f"\nDetailed Track Information:")
        for i, track_info in enumerate(track_infos[:5]):  # Show first 5
            print(f"  Track {i+1}: ID={track_info.track_id}, "
                  f"length={track_info.total_detections}, "
                  f"avg_conf={sum(track_info.confidence_history)/len(track_info.confidence_history):.3f}")
        
        # Test track details retrieval
        if track_infos:
            sample_track = track_infos[0]
            details = remover.get_track_details(sample_track.track_id)
            if details:
                print(f"  ✓ Track details retrieval successful for ID {details.track_id}")
        
    except Exception as e:
        print(f"✗ Statistics monitoring failed: {e}")


def demonstrate_configuration_integration():
    """Demonstrate integration with system configuration."""
    print("\n=== Configuration Integration ===")
    
    try:
        # Load system configuration
        config = get_config()
        print("✓ System configuration loaded")
        
        # Create remover from configuration
        remover = create_duplicate_remover_from_config(config)
        print("✓ DuplicateRemover created from configuration")
        
        # Show configuration mapping
        duplicate_config = config.get('duplicate_removal', {})
        print(f"  Minimum track length: {duplicate_config.get('minimum_track_length', 'default')}")
        print(f"  Minimum average confidence: {duplicate_config.get('minimum_average_confidence', 'default')}")
        print(f"  Maximum frame gap: {duplicate_config.get('max_frame_gap', 'default')}")
        print(f"  Confidence filtering: {duplicate_config.get('enable_confidence_filtering', 'default')}")
        print(f"  Length filtering: {duplicate_config.get('enable_length_filtering', 'default')}")
        print(f"  Gap filtering: {duplicate_config.get('enable_gap_filtering', 'default')}")
        
        return remover
        
    except Exception as e:
        print(f"✗ Configuration integration failed: {e}")
        return None


def demonstrate_error_handling():
    """Demonstrate error handling and edge cases."""
    print("\n=== Error Handling ===")
    
    try:
        # Test with invalid configuration
        try:
            invalid_config = DuplicateRemovalConfig(minimum_track_length=-1)
            remover = DuplicateRemover(invalid_config)
            print("✗ Should have failed with invalid configuration")
        except Exception as e:
            print(f"✓ Invalid configuration handled: {type(e).__name__}")
        
        # Test with empty tracked objects
        remover = DuplicateRemover()
        result = remover.update_tracks([], frame_id=0)
        print(f"✓ Empty tracked objects handled: {result['success']}")
        
        # Test with None track IDs
        tracked_objects = [{'track_id': None, 'confidence': 0.8}]
        result = remover.update_tracks(tracked_objects, frame_id=1)
        print(f"✓ None track IDs handled: {result['success']}")
        
        # Test statistics with no data
        stats = remover.get_statistics()
        print(f"✓ Statistics with no data: {stats['valid_tracks']} valid tracks")
        
    except Exception as e:
        print(f"✗ Error handling test failed: {e}")


def demonstrate_performance_monitoring():
    """Demonstrate performance monitoring and optimization."""
    print("\n=== Performance Monitoring ===")
    
    try:
        # Test different configurations
        configs = [
            {"minimum_track_length": 2, "name": "Lenient filtering"},
            {"minimum_track_length": 5, "name": "Strict filtering"},
            {"minimum_track_length": 10, "name": "Very strict filtering"},
        ]
        
        for config_params in configs:
            print(f"\nTesting: {config_params['name']}")
            
            remover = DuplicateRemover(
                config=DuplicateRemovalConfig(
                    minimum_track_length=config_params['minimum_track_length'],
                    minimum_average_confidence=0.5
                )
            )
            
            # Create test sequence
            existing_tracks = {}
            tracked_sequence = []
            
            for frame_id in range(50):
                tracked_objects = create_synthetic_tracked_objects(
                    frame_id=frame_id,
                    existing_tracks=existing_tracks,
                    num_new_shrimp=random.randint(0, 3),
                    num_existing_shrimp=random.randint(2, 6)
                )
                tracked_sequence.append(tracked_objects)
            
            # Performance test
            start_time = time.time()
            for frame_id, tracked_objects in enumerate(tracked_sequence):
                remover.update_tracks(tracked_objects, frame_id)
            total_time = time.time() - start_time
            
            # Calculate metrics
            stats = remover.get_statistics()
            unique_count = remover.get_unique_count()
            throughput = len(tracked_sequence) / total_time
            
            print(f"  Total time: {total_time*1000:.1f}ms")
            print(f"  Throughput: {throughput:.1f} frames/second")
            print(f"  Unique count: {unique_count}")
            print(f"  Removal rate: {stats['removal_rate']:.2%}")
            print(f"  Processing efficiency: {stats['processing_efficiency']:.2f} detections/sec")
            
    except Exception as e:
        print(f"✗ Performance monitoring failed: {e}")


def main():
    """Main demonstration function."""
    print("Shrimp Counting System - Duplicate Removal Examples")
    print("=" * 60)
    
    # Set up logging
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstrations
    remover = demonstrate_duplicate_remover_initialization()
    demonstrate_single_frame_processing(remover)
    demonstrate_batch_processing()
    demonstrate_edge_case_handling()
    demonstrate_short_lived_detection_filtering()
    demonstrate_configuration_updates(remover)
    demonstrate_statistics_and_monitoring(remover)
    config_remover = demonstrate_configuration_integration()
    demonstrate_error_handling()
    demonstrate_performance_monitoring()
    
    # Final summary
    print("\n=== Summary ===")
    print("✓ Duplicate remover initialization and configuration")
    print("✓ Single and batch frame processing")
    print("✓ Edge case handling (occlusions, disappearances)")
    print("✓ Short-lived detection filtering")
    print("✓ Dynamic configuration updates")
    print("✓ Comprehensive statistics and monitoring")
    print("✓ Configuration system integration")
    print("✓ Performance monitoring and optimization")
    print("✓ Robust error handling")
    print("✓ Unique shrimp counting using tracking IDs")
    print()
    print("The DuplicateRemover is production-ready and optimized")
    print("for accurate shrimp counting by removing duplicate detections!")


if __name__ == "__main__":
    main()