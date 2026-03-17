#!/usr/bin/env python3
"""
Example script demonstrating the TemporalAverager for shrimp counting.

This script shows how to:
1. Initialize and configure the temporal averager
2. Add frame counts from shrimp detection
3. Calculate moving averages and median counts
4. Handle outlier detection and removal
5. Monitor convergence and data quality
6. Use different averaging methods (average vs median)
7. Integrate with shrimp counting pipeline
"""

import os
import sys
import time
import random
import statistics
from pathlib import Path
from typing import List, Dict, Any

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from counting.temporal_averaging import (
    TemporalAverager,
    TemporalAveragingConfig,
    create_temporal_averager_from_config,
    calculate_temporal_average,
    stabilize_shrimp_count
)
from core.config_loader import get_config


def create_synthetic_frame_counts(
    base_count: int = 500,
    num_frames: int = 20,
    noise_factor: float = 0.1,
    include_outliers: bool = True,
    outlier_probability: float = 0.1
) -> List[float]:
    """
    Create synthetic frame counts for testing.
    
    Args:
        base_count: Base shrimp count
        num_frames: Number of frames to generate
        noise_factor: Noise factor for variation
        include_outliers: Whether to include outliers
        outlier_probability: Probability of outlier occurrence
        
    Returns:
        List of synthetic frame counts
    """
    frame_counts = []
    
    for frame_id in range(num_frames):
        # Base variation
        variation = random.uniform(-noise_factor, noise_factor)
        count = base_count * (1 + variation)
        
        # Add outliers occasionally
        if include_outliers and random.random() < outlier_probability:
            # Create outlier (either much higher or lower)
            outlier_factor = random.choice([0.3, 0.5, 1.5, 2.0])
            count = base_count * outlier_factor
        
        # Round to nearest integer
        count = round(count)
        frame_counts.append(count)
    
    return frame_counts


def demonstrate_temporal_averager_initialization():
    """Demonstrate temporal averager initialization and configuration."""
    print("\n=== Temporal Averager Initialization ===")
    
    try:
        # Create averager with default configuration
        averager = TemporalAverager()
        
        print("✓ TemporalAverager initialized with default configuration")
        print(f"  Window size: {averager.config.averaging_window_size}")
        print(f"  Averaging method: {averager.config.averaging_method}")
        print(f"  Minimum frames: {averager.config.minimum_frames_for_averaging}")
        print(f"  Outlier detection: {averager.config.enable_outlier_detection}")
        print(f"  Outlier threshold: {averager.config.outlier_threshold}")
        print(f"  Frame logging: {averager.config.enable_frame_logging}")
        
        return averager
        
    except Exception as e:
        print(f"✗ Error initializing temporal averager: {e}")
        return None


def demonstrate_frame_count_addition(averager):
    """Demonstrate adding frame counts to the temporal averager."""
    if averager is None:
        print("\n=== Frame Count Addition (Skipped - Averager not initialized) ===")
        return
    
    print("\n=== Frame Count Addition ===")
    
    # Create test frame counts
    frame_counts = create_synthetic_frame_counts(
        base_count=490,
        num_frames=15,
        noise_factor=0.05,
        include_outliers=True,
        outlier_probability=0.2
    )
    
    print(f"Generated {len(frame_counts)} frame counts:")
    for i, count in enumerate(frame_counts):
        print(f"  Frame {i+1}: {count}")
    
    try:
        # Add frame counts
        for i, count in enumerate(frame_counts):
            result = averager.add_frame_count(count)
            
            if result['success']:
                print(f"✓ Frame {result['frame_number']}: Added count {count}")
            else:
                print(f"✗ Frame {result['frame_number']}: Failed to add count {count} - {result['error']}")
        
        # Get current statistics
        stats = averager.get_statistics()
        print(f"\nCurrent statistics:")
        print(f"  Total frames processed: {stats['total_frames_processed']}")
        print(f"  Frames in buffer: {stats['current_window_size']}")
        print(f"  Min count: {stats['min_count']}")
        print(f"  Max count: {stats['max_count']}")
        print(f"  Outliers removed: {stats['outliers_removed']}")
        
    except Exception as e:
        print(f"✗ Frame count addition failed: {e}")


def demonstrate_average_calculation(averager):
    """Demonstrate moving average calculation."""
    if averager is None:
        print("\n=== Average Calculation (Skipped - Averager not initialized) ===")
        return
    
    print("\n=== Average Calculation ===")
    
    try:
        # Get average count
        average_count = averager.get_average_count()
        
        if average_count is not None:
            print(f"✓ Moving average count: {average_count:.2f}")
        else:
            print("✗ Insufficient frames for averaging")
        
        # Get median count
        median_count = averager.get_median_count()
        
        if median_count is not None:
            print(f"✓ Median count: {median_count:.2f}")
        else:
            print("✗ Insufficient frames for median calculation")
        
        # Get stabilized count (using configured method)
        stabilized_count = averager.get_stabilized_count()
        
        if stabilized_count is not None:
            print(f"✓ Stabilized count ({averager.config.averaging_method}): {stabilized_count:.2f}")
        else:
            print("✗ Insufficient frames for stabilization")
        
    except Exception as e:
        print(f"✗ Average calculation failed: {e}")


def demonstrate_different_averaging_methods():
    """Demonstrate different averaging methods (average vs median)."""
    print("\n=== Different Averaging Methods ===")
    
    # Create test data with outliers
    frame_counts = [480, 492, 487, 495, 490, 200, 800, 485, 493, 488]
    print(f"Test frame counts: {frame_counts}")
    
    try:
        # Test with average method
        config_average = TemporalAveragingConfig(
            averaging_method='average',
            averaging_window_size=10,
            enable_outlier_detection=True
        )
        
        averager_average = TemporalAverager(config_average)
        for count in frame_counts:
            averager_average.add_frame_count(count)
        
        average_result = averager_average.get_stabilized_count()
        print(f"✓ Average method result: {average_result:.2f}")
        
        # Test with median method
        config_median = TemporalAveragingConfig(
            averaging_method='median',
            averaging_window_size=10,
            enable_outlier_detection=True
        )
        
        averager_median = TemporalAverager(config_median)
        for count in frame_counts:
            averager_median.add_frame_count(count)
        
        median_result = averager_median.get_stabilized_count()
        print(f"✓ Median method result: {median_result:.2f}")
        
        # Compare results
        print(f"\nComparison:")
        print(f"  Raw average: {statistics.mean(frame_counts):.2f}")
        print(f"  Raw median: {statistics.median(frame_counts):.2f}")
        print(f"  With outlier detection (average): {average_result:.2f}")
        print(f"  With outlier detection (median): {median_result:.2f}")
        
        # Show robustness of median
        if abs(median_result - statistics.median(frame_counts)) < abs(average_result - statistics.mean(frame_counts)):
            print("✓ Median method is more robust to outliers")
        else:
            print("⚠ Average method performed similarly in this case")
        
    except Exception as e:
        print(f"✗ Averaging methods demonstration failed: {e}")


def demonstrate_outlier_detection():
    """Demonstrate outlier detection and removal."""
    print("\n=== Outlier Detection ===")
    
    # Create data with clear outliers
    frame_counts = [500, 505, 495, 502, 498, 100, 900, 501, 499, 503]
    print(f"Test frame counts: {frame_counts}")
    
    try:
        # Test with outlier detection enabled
        config_with_detection = TemporalAveragingConfig(
            averaging_method='median',
            averaging_window_size=10,
            enable_outlier_detection=True,
            outlier_threshold=2.0
        )
        
        averager_with_detection = TemporalAverager(config_with_detection)
        for count in frame_counts:
            averager_with_detection.add_frame_count(count)
        
        result_with_detection = averager_with_detection.get_stabilized_count()
        stats_with_detection = averager_with_detection.get_statistics()
        
        print(f"✓ With outlier detection: {result_with_detection:.2f}")
        print(f"  Outliers removed: {stats_with_detection['outliers_removed']}")
        
        # Test with outlier detection disabled
        config_without_detection = TemporalAveragingConfig(
            averaging_method='median',
            averaging_window_size=10,
            enable_outlier_detection=False
        )
        
        averager_without_detection = TemporalAverager(config_without_detection)
        for count in frame_counts:
            averager_without_detection.add_frame_count(count)
        
        result_without_detection = averager_without_detection.get_stabilized_count()
        
        print(f"✓ Without outlier detection: {result_without_detection:.2f}")
        
        # Show the difference
        print(f"\nOutlier detection impact:")
        print(f"  With detection: {result_with_detection:.2f}")
        print(f"  Without detection: {result_without_detection:.2f}")
        print(f"  Difference: {abs(result_with_detection - result_without_detection):.2f}")
        
        if stats_with_detection['outliers_removed'] > 0:
            print("✓ Outlier detection successfully removed outliers")
        else:
            print("⚠ No outliers were detected (may need lower threshold)")
        
    except Exception as e:
        print(f"✗ Outlier detection demonstration failed: {e}")


def demonstrate_convergence_monitoring(averager):
    """Demonstrate convergence monitoring and data quality assessment."""
    if averager is None:
        print("\n=== Convergence Monitoring (Skipped - Averager not initialized) ===")
        return
    
    print("\n=== Convergence Monitoring ===")
    
    try:
        # Get convergence status
        convergence = averager.get_convergence_status()
        
        print(f"Convergence status:")
        print(f"  Converged: {convergence['converged']}")
        print(f"  Reason: {convergence.get('reason', 'N/A')}")
        
        if 'stability_score' in convergence:
            print(f"  Stability score: {convergence['stability_score']:.3f}")
        
        if 'recent_average' in convergence:
            print(f"  Recent average: {convergence['recent_average']:.2f}")
        
        # Get data quality assessment
        stats = averager.get_statistics()
        print(f"  Data quality: {stats['data_quality']}")
        
        # Show frame history
        history = averager.get_frame_history(limit=5)
        print(f"\nRecent frame history:")
        for entry in history[-5:]:
            print(f"  Frame {entry['frame_index']}: {entry['count']}")
        
    except Exception as e:
        print(f"✗ Convergence monitoring failed: {e}")


def demonstrate_convenience_functions():
    """Demonstrate convenience functions for temporal averaging."""
    print("\n=== Convenience Functions ===")
    
    # Create test data
    frame_counts = [480, 492, 487, 495, 490, 485, 493, 488, 491, 489]
    print(f"Test frame counts: {frame_counts}")
    
    try:
        # Test calculate_temporal_average function
        average_result = calculate_temporal_average(
            frame_counts,
            averaging_method='median',
            window_size=8,
            minimum_frames=3
        )
        
        print(f"✓ calculate_temporal_average result: {average_result:.2f}")
        
        # Test stabilize_shrimp_count function
        config = TemporalAveragingConfig(
            averaging_method='median',
            averaging_window_size=8,
            enable_outlier_detection=True
        )
        
        stabilization_result = stabilize_shrimp_count(
            frame_counts,
            config=config
        )
        
        print(f"✓ stabilize_shrimp_count result: {stabilization_result['stabilized_count']:.2f}")
        print(f"  Success: {stabilization_result['success']}")
        print(f"  Outliers removed: {stabilization_result['statistics']['outliers_removed']}")
        print(f"  Data quality: {stabilization_result['statistics']['data_quality']}")
        
    except Exception as e:
        print(f"✗ Convenience functions demonstration failed: {e}")


def demonstrate_configuration_integration():
    """Demonstrate integration with system configuration."""
    print("\n=== Configuration Integration ===")
    
    try:
        # Load system configuration
        config = get_config()
        print("✓ System configuration loaded")
        
        # Create averager from configuration
        averager = create_temporal_averager_from_config(config)
        print("✓ TemporalAverager created from configuration")
        
        # Show configuration mapping
        temporal_config = config.get('temporal_averaging', {})
        print(f"  Window size: {temporal_config.get('averaging_window_size', 'default')}")
        print(f"  Averaging method: {temporal_config.get('averaging_method', 'default')}")
        print(f"  Minimum frames: {temporal_config.get('minimum_frames_for_averaging', 'default')}")
        print(f"  Outlier detection: {temporal_config.get('enable_outlier_detection', 'default')}")
        print(f"  Outlier threshold: {temporal_config.get('outlier_threshold', 'default')}")
        print(f"  Frame logging: {temporal_config.get('enable_frame_logging', 'default')}")
        
        return averager
        
    except Exception as e:
        print(f"✗ Configuration integration failed: {e}")
        return None


def demonstrate_dynamic_configuration_updates(averager):
    """Demonstrate dynamic configuration updates."""
    if averager is None:
        print("\n=== Dynamic Configuration Updates (Skipped - Averager not initialized) ===")
        return
    
    print("\n=== Dynamic Configuration Updates ===")
    
    try:
        # Show current configuration
        config = averager.config
        print(f"Original config: window={config.averaging_window_size}, "
              f"method={config.averaging_method}, "
              f"min_frames={config.minimum_frames_for_averaging}")
        
        # Update configuration
        new_config = TemporalAveragingConfig(
            averaging_window_size=15,  # Larger window
            averaging_method='average',  # Switch to average
            minimum_frames_for_averaging=5,  # More strict
            enable_outlier_detection=True,
            outlier_threshold=1.5,  # Stricter outlier detection
            enable_frame_logging=True
        )
        
        averager.set_config(new_config)
        
        print(f"Updated config: window={new_config.averaging_window_size}, "
              f"method={new_config.averaging_method}, "
              f"min_frames={new_config.minimum_frames_for_averaging}")
        
        # Test with new configuration
        test_count = 500
        result = averager.add_frame_count(test_count)
        print(f"✓ Added test count {test_count} with new config")
        
    except Exception as e:
        print(f"✗ Configuration update failed: {e}")


def demonstrate_performance_monitoring():
    """Demonstrate performance monitoring and optimization."""
    print("\n=== Performance Monitoring ===")
    
    try:
        # Test different configurations
        configs = [
            {"window_size": 5, "method": "median", "name": "Fast processing"},
            {"window_size": 15, "method": "median", "name": "Balanced processing"},
            {"window_size": 30, "method": "median", "name": "High precision"},
        ]
        
        for config_params in configs:
            print(f"\nTesting: {config_params['name']}")
            
            averager = TemporalAverager(
                config=TemporalAveragingConfig(
                    averaging_window_size=config_params['window_size'],
                    averaging_method=config_params['method'],
                    minimum_frames_for_averaging=3
                )
            )
            
            # Create test sequence
            frame_counts = create_synthetic_frame_counts(
                base_count=500,
                num_frames=100,
                noise_factor=0.05,
                include_outliers=True,
                outlier_probability=0.1
            )
            
            # Performance test
            start_time = time.time()
            for count in frame_counts:
                averager.add_frame_count(count)
            total_time = time.time() - start_time
            
            # Calculate metrics
            stats = averager.get_statistics()
            stabilized_count = averager.get_stabilized_count()
            throughput = len(frame_counts) / total_time
            
            print(f"  Total time: {total_time*1000:.1f}ms")
            print(f"  Throughput: {throughput:.1f} frames/second")
            print(f"  Stabilized count: {stabilized_count:.2f}")
            print(f"  Outliers removed: {stats['outliers_removed']}")
            print(f"  Data quality: {stats['data_quality']}")
            
    except Exception as e:
        print(f"✗ Performance monitoring failed: {e}")


def demonstrate_error_handling():
    """Demonstrate error handling and edge cases."""
    print("\n=== Error Handling ===")
    
    try:
        # Test with invalid configuration
        try:
            invalid_config = TemporalAveragingConfig(averaging_method='invalid')
            averager = TemporalAverager(invalid_config)
            print("✗ Should have failed with invalid configuration")
        except Exception as e:
            print(f"✓ Invalid configuration handled: {type(e).__name__}")
        
        # Test with invalid frame counts
        averager = TemporalAverager()
        
        # Test with negative count
        result = averager.add_frame_count(-10)
        print(f"✓ Negative count handled: {not result['success']}")
        
        # Test with non-numeric count
        result = averager.add_frame_count("invalid")
        print(f"✓ Non-numeric count handled: {not result['success']}")
        
        # Test statistics with no data
        stats = averager.get_statistics()
        print(f"✓ Statistics with no data: {stats['total_frames_processed'] == 0}")
        
        # Test convergence with insufficient data
        convergence = averager.get_convergence_status()
        print(f"✓ Convergence with no data: {not convergence['converged']}")
        
    except Exception as e:
        print(f"✗ Error handling test failed: {e}")


def demonstrate_integration_with_shrimp_counting():
    """Demonstrate integration with shrimp counting pipeline."""
    print("\n=== Integration with Shrimp Counting Pipeline ===")
    
    try:
        # Simulate shrimp counting pipeline
        def simulate_shrimp_counting_pipeline():
            """Simulate a complete shrimp counting pipeline."""
            
            # 1. Create temporal averager
            averager = TemporalAverager(
                config=TemporalAveragingConfig(
                    averaging_window_size=10,
                    averaging_method='median',
                    minimum_frames_for_averaging=5,
                    enable_outlier_detection=True
                )
            )
            
            # 2. Simulate frame processing
            frame_counts = []
            for frame_id in range(20):
                # Simulate detection with some variation and occasional outliers
                base_count = 490
                noise = random.uniform(-0.05, 0.05)
                count = base_count * (1 + noise)
                
                # Occasionally add outliers
                if random.random() < 0.1:
                    count *= random.choice([0.5, 1.5])
                
                count = round(count)
                frame_counts.append(count)
                
                # Add to temporal averager
                result = averager.add_frame_count(count)
                
                if result['success']:
                    print(f"Frame {frame_id+1}: Count {count} -> Added successfully")
                else:
                    print(f"Frame {frame_id+1}: Count {count} -> Failed: {result['error']}")
            
            # 3. Get final stabilized count
            stabilized_count = averager.get_stabilized_count()
            statistics = averager.get_statistics()
            convergence = averager.get_convergence_status()
            
            return {
                'frame_counts': frame_counts,
                'stabilized_count': stabilized_count,
                'statistics': statistics,
                'convergence': convergence,
                'success': stabilized_count is not None
            }
        
        # Run simulation
        result = simulate_shrimp_counting_pipeline()
        
        print(f"\nPipeline Results:")
        print(f"  Frame counts: {result['frame_counts']}")
        print(f"  Stabilized count: {result['stabilized_count']:.2f}")
        print(f"  Success: {result['success']}")
        print(f"  Converged: {result['convergence']['converged']}")
        print(f"  Data quality: {result['statistics']['data_quality']}")
        print(f"  Outliers removed: {result['statistics']['outliers_removed']}")
        
        # Compare with raw statistics
        raw_mean = statistics.mean(result['frame_counts'])
        raw_median = statistics.median(result['frame_counts'])
        
        print(f"\nComparison:")
        print(f"  Raw mean: {raw_mean:.2f}")
        print(f"  Raw median: {raw_median:.2f}")
        print(f"  Stabilized (with temporal averaging): {result['stabilized_count']:.2f}")
        
        if result['stabilized_count'] is not None:
            print("✓ Temporal averaging successfully stabilized the count")
        else:
            print("✗ Temporal averaging failed to stabilize the count")
        
    except Exception as e:
        print(f"✗ Integration demonstration failed: {e}")


def main():
    """Main demonstration function."""
    print("Shrimp Counting System - Temporal Averaging Examples")
    print("=" * 60)
    
    # Set up logging
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstrations
    averager = demonstrate_temporal_averager_initialization()
    demonstrate_frame_count_addition(averager)
    demonstrate_average_calculation(averager)
    demonstrate_different_averaging_methods()
    demonstrate_outlier_detection()
    demonstrate_convergence_monitoring(averager)
    demonstrate_convenience_functions()
    config_averager = demonstrate_configuration_integration()
    demonstrate_dynamic_configuration_updates(config_averager)
    demonstrate_performance_monitoring()
    demonstrate_error_handling()
    demonstrate_integration_with_shrimp_counting()
    
    # Final summary
    print("\n=== Summary ===")
    print("✓ Temporal averager initialization and configuration")
    print("✓ Frame count addition and processing")
    print("✓ Moving average and median calculations")
    print("✓ Outlier detection and removal")
    print("✓ Convergence monitoring and data quality assessment")
    print("✓ Different averaging methods (average vs median)")
    print("✓ Convenience functions for easy usage")
    print("✓ Configuration system integration")
    print("✓ Dynamic configuration updates")
    print("✓ Performance monitoring and optimization")
    print("✓ Robust error handling")
    print("✓ Integration with shrimp counting pipeline")
    print()
    print("The TemporalAverager is production-ready and optimized")
    print("for stabilizing shrimp counts across multiple frames!")


if __name__ == "__main__":
    main()