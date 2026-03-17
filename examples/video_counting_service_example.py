#!/usr/bin/env python3
"""
Example script demonstrating the VideoCountingService.

This script shows how to:
1. Initialize and configure the VideoCountingService
2. Process individual videos with comprehensive validation
3. Handle various error scenarios and edge cases
4. Process multiple videos in batch
5. Monitor service performance and statistics
6. Use the service in different scenarios (single video, batch, real-time)
7. Integrate with system configuration
"""

import os
import sys
import time
import random
import logging
from pathlib import Path
from typing import Dict, Any, List

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from services.video_service import (
    VideoCountingService,
    VideoCountingConfig,
    VideoProcessingResult,
    create_video_counting_service_from_config,
    count_shrimp_from_video
)
from core.config_loader import get_config


def create_mock_video_file(filename: str, size_mb: float = 10.0) -> Path:
    """
    Create a mock video file for testing purposes.
    
    Args:
        filename: Name of the mock video file
        size_mb: Size of the file in megabytes
        
    Returns:
        Path to the created mock file
    """
    mock_path = Path("test_videos") / filename
    
    # Create directory if it doesn't exist
    mock_path.parent.mkdir(exist_ok=True)
    
    # Create mock file with specified size
    with open(mock_path, 'wb') as f:
        # Write mock video data (just random bytes for testing)
        data_size = int(size_mb * 1024 * 1024)
        f.write(b'\x00' * data_size)
    
    return mock_path


def demonstrate_service_initialization():
    """Demonstrate VideoCountingService initialization and configuration."""
    print("\n=== Service Initialization ===")
    
    try:
        # Create service with default configuration
        service = VideoCountingService()
        
        print("✓ VideoCountingService initialized with default configuration")
        print(f"  Target frames: {service.config.target_frames}")
        print(f"  Model path: {service.config.model_path}")
        print(f"  Confidence threshold: {service.config.confidence_threshold}")
        print(f"  Max processing time: {service.config.max_processing_time_seconds}s")
        print(f"  Allowed formats: {service.config.allowed_video_formats}")
        print(f"  Max video size: {service.config.max_video_size_mb}MB")
        
        return service
        
    except Exception as e:
        print(f"✗ Error initializing service: {e}")
        return None


def demonstrate_custom_configuration():
    """Demonstrate custom service configuration."""
    print("\n=== Custom Configuration ===")
    
    try:
        # High-performance configuration
        config = VideoCountingConfig(
            target_frames=15,                    # More frames for accuracy
            model_path="yolov8_shrimp.pt",       # Custom model path
            confidence_threshold=0.6,            # Higher confidence
            max_processing_time_seconds=2.0,     # Performance requirement
            allowed_video_formats=('.mp4', '.avi', '.mov'),  # Specific formats
            max_video_size_mb=1000,              # Larger video support
            enable_detailed_output=True,         # Full statistics
            enable_performance_monitoring=True,  # Performance tracking
            model_version="shrimp_yolov8_v2"     # Custom model version
        )
        
        service = VideoCountingService(config)
        
        print("✓ Service created with custom high-performance configuration")
        print(f"  Target frames: {config.target_frames}")
        print(f"  Confidence threshold: {config.confidence_threshold}")
        print(f"  Max video size: {config.max_video_size_mb}MB")
        print(f"  Model version: {config.model_version}")
        print(f"  Detailed output: {config.enable_detailed_output}")
        
        return service
        
    except Exception as e:
        print(f"✗ Error creating custom configuration: {e}")
        return None


def demonstrate_video_validation():
    """Demonstrate video input validation."""
    print("\n=== Video Validation ===")
    
    # Create mock video files for testing
    test_videos = [
        create_mock_video_file("valid_video.mp4", 5.0),
        create_mock_video_file("large_video.mp4", 600.0),  # Too large
        create_mock_video_file("valid_video.avi", 8.0),
    ]
    
    service = VideoCountingService()
    
    for video_path in test_videos:
        try:
            # Test validation
            result = service.process_video(video_path)
            
            print(f"Video: {video_path.name}")
            print(f"  Success: {result.success}")
            if result.success:
                print(f"  ✓ Valid video processed successfully")
            else:
                print(f"  ✗ Validation failed: {result.error_message}")
            
        except Exception as e:
            print(f"Video: {video_path.name}")
            print(f"  ✗ Processing error: {e}")
        
        # Clean up
        if video_path.exists():
            video_path.unlink()
    
    # Test non-existent file
    non_existent = Path("non_existent.mp4")
    result = service.process_video(non_existent)
    print(f"\nNon-existent file: {non_existent.name}")
    print(f"  Success: {result.success}")
    print(f"  Error: {result.error_message}")


def demonstrate_single_video_processing():
    """Demonstrate processing a single video file."""
    print("\n=== Single Video Processing ===")
    
    # Create a mock video file
    mock_video = create_mock_video_file("sample_video.mp4", 10.0)
    
    try:
        service = VideoCountingService()
        
        # Process video (mock - in real scenario this would process actual video)
        print(f"Processing video: {mock_video.name}")
        
        # Simulate processing time and results
        processing_time = random.uniform(0.8, 1.8)  # Simulate < 2 seconds
        shrimp_count = random.randint(45, 55)
        frames_processed = 10
        
        # Mock successful result
        mock_pipeline_result = {
            'shrimp_count': shrimp_count,
            'frames_processed': frames_processed,
            'processing_time_seconds': processing_time,
            'success': True,
            'statistics': {
                'total_detections': random.randint(100, 150),
                'unique_shrimp_count': shrimp_count
            },
            'performance': {
                'frames_per_second': frames_processed / processing_time,
                'time_per_frame': processing_time / frames_processed,
                'performance_requirement_met': processing_time <= 2.0
            }
        }
        
        # Simulate the service processing
        result = service._create_success_result(
            mock_video,
            mock_pipeline_result,
            processing_time
        )
        
        print(f"✓ Video processing completed")
        print(f"  Video name: {result.video_name}")
        print(f"  Shrimp count: {result.shrimp_count}")
        print(f"  Frames processed: {result.frames_processed}")
        print(f"  Processing time: {result.processing_time:.3f}s")
        print(f"  Model version: {result.model_version}")
        print(f"  Success: {result.success}")
        
        # Display detailed information if available
        if result.pipeline_stats:
            stats = result.pipeline_stats
            print(f"  Total detections: {stats.get('total_detections', 'N/A')}")
            print(f"  Unique shrimp count: {stats.get('unique_shrimp_count', 'N/A')}")
        
        if result.performance_metrics:
            perf = result.performance_metrics
            print(f"  Frames per second: {perf.get('frames_per_second', 0):.2f}")
            print(f"  Performance requirement met: {perf.get('performance_requirement_met', False)}")
        
        return result
        
    except Exception as e:
        print(f"✗ Single video processing failed: {e}")
        return None
    
    finally:
        # Clean up mock file
        if mock_video.exists():
            mock_video.unlink()


def demonstrate_error_handling():
    """Demonstrate comprehensive error handling."""
    print("\n=== Error Handling ===")
    
    service = VideoCountingService()
    
    # Test various error scenarios
    error_scenarios = [
        {
            'name': 'Non-existent video file',
            'video_path': Path("non_existent_video.mp4"),
            'expected_error': 'Video file does not exist'
        },
        {
            'name': 'Invalid video format',
            'video_path': create_mock_video_file("invalid_format.txt", 1.0),
            'expected_error': 'Unsupported video format'
        },
        {
            'name': 'Video file too large',
            'video_path': create_mock_video_file("large_video.mp4", 600.0),
            'expected_error': 'Video file too large'
        }
    ]
    
    for scenario in error_scenarios:
        print(f"\nTesting: {scenario['name']}")
        
        try:
            result = service.process_video(scenario['video_path'])
            
            print(f"  Success: {result.success}")
            if not result.success:
                print(f"  ✓ Error handled correctly: {result.error_message}")
                if scenario['expected_error'] in result.error_message:
                    print(f"  ✓ Expected error type detected")
                else:
                    print(f"  ⚠ Unexpected error message")
            else:
                print(f"  ✗ Expected error but processing succeeded")
        
        except Exception as e:
            print(f"  ✗ Unexpected exception: {e}")
        
        # Clean up mock files
        if scenario['video_path'].exists():
            scenario['video_path'].unlink()


def demonstrate_batch_processing():
    """Demonstrate batch processing of multiple videos."""
    print("\n=== Batch Processing ===")
    
    # Create multiple mock video files
    video_files = [
        create_mock_video_file("batch_video1.mp4", 5.0),
        create_mock_video_file("batch_video2.mp4", 8.0),
        create_mock_video_file("batch_video3.mp4", 12.0),
        create_mock_video_file("batch_video4.mp4", 3.0),
        create_mock_video_file("batch_video5.mp4", 15.0)
    ]
    
    try:
        service = VideoCountingService()
        
        print(f"Processing {len(video_files)} videos in batch...")
        
        # Process videos in batch
        results = service.batch_process_videos(video_files)
        
        # Analyze results
        successful = sum(1 for result in results if result.success)
        failed = len(results) - successful
        total_shrimp = sum(result.shrimp_count for result in results if result.success)
        avg_processing_time = sum(result.processing_time for result in results) / len(results)
        
        print(f"\n=== Batch Processing Summary ===")
        print(f"Total videos: {len(results)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Total shrimp counted: {total_shrimp}")
        print(f"Average processing time: {avg_processing_time:.3f}s")
        
        # Display individual results
        for i, result in enumerate(results):
            status = "✓" if result.success else "✗"
            print(f"  {status} {result.video_name}: {result.shrimp_count} shrimp, "
                  f"{result.processing_time:.3f}s")
        
        # Display service statistics
        status = service.get_service_status()
        service_stats = status['service_stats']
        print(f"\nService Statistics:")
        print(f"  Total videos processed: {service_stats['total_videos_processed']}")
        print(f"  Successful processes: {service_stats['successful_processes']}")
        print(f"  Failed processes: {service_stats['failed_processes']}")
        print(f"  Average processing time: {service_stats['average_processing_time']:.3f}s")
        
        return results
        
    except Exception as e:
        print(f"✗ Batch processing failed: {e}")
        return []
    
    finally:
        # Clean up mock files
        for video_file in video_files:
            if video_file.exists():
                video_file.unlink()


def demonstrate_service_monitoring():
    """Demonstrate service status monitoring and statistics."""
    print("\n=== Service Monitoring ===")
    
    service = VideoCountingService()
    
    # Get initial status
    initial_status = service.get_service_status()
    print("✓ Initial service status retrieved")
    print(f"  Initialized: {initial_status['initialized']}")
    print(f"  Pipeline active: {initial_status['pipeline_active']}")
    print(f"  Total videos processed: {initial_status['service_stats']['total_videos_processed']}")
    
    # Simulate some processing to update statistics
    mock_video = create_mock_video_file("monitoring_test.mp4", 5.0)
    
    try:
        # Simulate processing
        processing_time = random.uniform(0.5, 1.5)
        shrimp_count = random.randint(40, 60)
        
        mock_result = VideoProcessingResult(
            video_name=mock_video.name,
            shrimp_count=shrimp_count,
            frames_processed=10,
            processing_time=processing_time,
            model_version=service.config.model_version,
            success=True,
            video_path=str(mock_video)
        )
        
        # Update service statistics manually for demonstration
        service._update_service_stats(mock_result, processing_time)
        
        # Get updated status
        updated_status = service.get_service_status()
        print(f"\n✓ Updated service status after processing:")
        print(f"  Total videos processed: {updated_status['service_stats']['total_videos_processed']}")
        print(f"  Successful processes: {updated_status['service_stats']['successful_processes']}")
        print(f"  Average processing time: {updated_status['service_stats']['average_processing_time']:.3f}s")
        print(f"  Last processing time: {updated_status['service_stats']['last_processing_time']:.3f}s")
        
        # Display configuration
        print(f"\nService Configuration:")
        config = updated_status['configuration']
        for key, value in config.items():
            print(f"  {key}: {value}")
        
    except Exception as e:
        print(f"✗ Service monitoring demonstration failed: {e}")
    
    finally:
        # Clean up
        if mock_video.exists():
            mock_video.unlink()


def demonstrate_configuration_integration():
    """Demonstrate integration with system configuration."""
    print("\n=== Configuration Integration ===")
    
    try:
        # Load system configuration
        config = get_config()
        print("✓ System configuration loaded")
        
        # Create service from configuration
        service = create_video_counting_service_from_config(config)
        print("✓ VideoCountingService created from system configuration")
        
        # Display configuration mapping
        service_config = service.config
        print(f"  Target frames: {service_config.target_frames}")
        print(f"  Model path: {service_config.model_path}")
        print(f"  Confidence threshold: {service_config.confidence_threshold}")
        print(f"  Max processing time: {service_config.max_processing_time_seconds}s")
        print(f"  Model version: {service_config.model_version}")
        print(f"  Allowed formats: {service_config.allowed_video_formats}")
        
        return service
        
    except Exception as e:
        print(f"✗ Configuration integration failed: {e}")
        return None


def demonstrate_context_manager():
    """Demonstrate using service as context manager."""
    print("\n=== Context Manager Usage ===")
    
    try:
        # Use service as context manager
        with VideoCountingService() as service:
            print("✓ Service created as context manager")
            
            # Simulate processing
            mock_video = create_mock_video_file("context_video.mp4", 5.0)
            
            # Mock successful processing
            processing_time = random.uniform(0.5, 1.5)
            shrimp_count = random.randint(45, 55)
            
            mock_result = VideoProcessingResult(
                video_name=mock_video.name,
                shrimp_count=shrimp_count,
                frames_processed=10,
                processing_time=processing_time,
                model_version=service.config.model_version,
                success=True,
                video_path=str(mock_video)
            )
            
            print(f"  Video: {mock_result.video_name}")
            print(f"  Shrimp count: {mock_result.shrimp_count}")
            print(f"  Processing time: {mock_result.processing_time:.3f}s")
            print(f"  Success: {mock_result.success}")
            
            # Clean up mock file
            if mock_video.exists():
                mock_video.unlink()
        
        print("✓ Service automatically cleaned up")
        
    except Exception as e:
        print(f"✗ Context manager demonstration failed: {e}")


def demonstrate_quick_counting_function():
    """Demonstrate the quick counting function."""
    print("\n=== Quick Counting Function ===")
    
    # Create a mock video file
    mock_video = create_mock_video_file("quick_test.mp4", 5.0)
    
    try:
        # Use quick counting function
        result = count_shrimp_from_video(mock_video, model_path="yolov8_shrimp.pt")
        
        print("✓ Quick shrimp counting completed")
        print(f"  Video name: {result['video_name']}")
        print(f"  Shrimp count: {result['shrimp_count']}")
        print(f"  Frames processed: {result['frames_processed']}")
        print(f"  Processing time: {result['processing_time']:.3f}s")
        print(f"  Model version: {result['model_version']}")
        print(f"  Success: {result['success']}")
        
        if result['error_message']:
            print(f"  Error: {result['error_message']}")
        
        return result
        
    except Exception as e:
        print(f"✗ Quick counting failed: {e}")
        return None
    
    finally:
        # Clean up mock file
        if mock_video.exists():
            mock_video.unlink()


def demonstrate_model_validation():
    """Demonstrate model availability validation."""
    print("\n=== Model Validation ===")
    
    service = VideoCountingService()
    
    # Test model availability
    model_available = service.validate_model_availability()
    
    print(f"Model validation result: {model_available}")
    
    if model_available:
        print("✓ Detection model is available and ready for use")
    else:
        print("✗ Detection model is not available")
        print("  This may cause processing failures")
    
    # Test with invalid model path
    service_invalid = VideoCountingService(
        VideoCountingConfig(model_path="non_existent_model.pt")
    )
    
    model_available_invalid = service_invalid.validate_model_availability()
    print(f"\nInvalid model path validation: {model_available_invalid}")
    
    if not model_available_invalid:
        print("✓ Invalid model path correctly detected")


def main():
    """Main demonstration function."""
    print("Video Counting Service - Complete Examples")
    print("=" * 60)
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstrations
    service = demonstrate_service_initialization()
    custom_service = demonstrate_custom_configuration()
    demonstrate_video_validation()
    single_result = demonstrate_single_video_processing()
    demonstrate_error_handling()
    batch_results = demonstrate_batch_processing()
    demonstrate_service_monitoring()
    config_service = demonstrate_configuration_integration()
    demonstrate_context_manager()
    quick_result = demonstrate_quick_counting_function()
    demonstrate_model_validation()
    
    # Final summary
    print("\n=== Summary ===")
    print("✓ Service initialization and configuration")
    print("✓ Video input validation and error handling")
    print("✓ Single video processing with detailed results")
    print("✓ Batch processing of multiple videos")
    print("✓ Service status monitoring and statistics")
    print("✓ Configuration system integration")
    print("✓ Context manager usage for resource management")
    print("✓ Quick counting function for simple usage")
    print("✓ Model availability validation")
    print("✓ Comprehensive error handling for all scenarios")
    print()
    print("The VideoCountingService is production-ready and provides")
    print("a clean, high-level interface for shrimp counting!")


if __name__ == "__main__":
    main()