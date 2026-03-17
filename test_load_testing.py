#!/usr/bin/env python3
"""
Test script for the load testing functionality.

This script validates the load testing tools and demonstrates their usage.
"""

import asyncio
import logging
import tempfile
import numpy as np
import cv2
from pathlib import Path

from core.logging import setup_logging
from tools.load_testing import (
    LoadTestConfig,
    TestMetrics,
    VideoGenerator,
    LoadTestUser,
    LoadTestRunner,
    LoadTestReporter,
    create_default_config,
    run_quick_load_test
)

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


def test_video_generator():
    """Test the VideoGenerator class."""
    logger.info("Testing VideoGenerator...")
    
    try:
        config = LoadTestConfig(
            concurrent_users=1,
            video_duration_seconds=2,
            video_fps=10,
            video_resolution=(320, 240)
        )
        generator = VideoGenerator(config)
        
        # Create a test video
        video_path = generator.create_test_video(1)
        assert video_path.exists(), "Video file should exist"
        assert video_path.suffix == ".mp4", "Video should be MP4 format"
        
        # Verify video properties
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        assert fps == config.video_fps, f"FPS should be {config.video_fps}, got {fps}"
        assert frame_count == config.video_duration_seconds * config.video_fps, f"Frame count should be {config.video_duration_seconds * config.video_fps}, got {frame_count}"
        assert width == config.video_resolution[0], f"Width should be {config.video_resolution[0]}, got {width}"
        assert height == config.video_resolution[1], f"Height should be {config.video_resolution[1]}, got {height}"
        
        # Clean up
        generator.cleanup()
        assert not video_path.exists(), "Video file should be cleaned up"
        
        logger.info("✓ VideoGenerator test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ VideoGenerator test failed: {e}")
        return False


def test_load_test_config():
    """Test the LoadTestConfig class."""
    logger.info("Testing LoadTestConfig...")
    
    try:
        config = LoadTestConfig(
            concurrent_users=50,
            test_duration_seconds=120,
            ramp_up_time_seconds=15
        )
        
        assert config.concurrent_users == 50
        assert config.test_duration_seconds == 120
        assert config.ramp_up_time_seconds == 15
        assert config.api_base_url == "http://localhost:8000"
        assert config.cleanup_after_test == True
        
        logger.info("✓ LoadTestConfig test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ LoadTestConfig test failed: {e}")
        return False


def test_test_metrics():
    """Test the TestMetrics class."""
    logger.info("Testing TestMetrics...")
    
    try:
        metrics = TestMetrics()
        
        # Test initial state
        assert metrics.total_requests == 0
        assert metrics.successful_requests == 0
        assert metrics.failed_requests == 0
        assert len(metrics.api_response_times) == 0
        assert len(metrics.job_processing_times) == 0
        assert len(metrics.worker_utilization) == 0
        
        # Test adding metrics
        metrics.api_response_times.extend([1.0, 2.0, 1.5, 3.0, 2.5])
        metrics.job_processing_times.extend([5.0, 6.0, 4.5, 7.0, 5.5])
        metrics.worker_utilization.extend([20.0, 30.0, 25.0, 40.0, 35.0])
        metrics.successful_requests = 5
        metrics.failed_requests = 1
        metrics.concurrent_users_peak = 10
        
        # Test calculations would be done by LoadTestRunner
        assert len(metrics.api_response_times) == 5
        assert len(metrics.job_processing_times) == 5
        assert len(metrics.worker_utilization) == 5
        
        logger.info("✓ TestMetrics test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ TestMetrics test failed: {e}")
        return False


def test_create_default_config():
    """Test the create_default_config function."""
    logger.info("Testing create_default_config...")
    
    try:
        config = create_default_config(25)
        
        assert config.concurrent_users == 25
        assert config.test_duration_seconds == 60
        assert config.ramp_up_time_seconds == 10
        assert config.video_duration_seconds == 5
        assert config.video_resolution == (640, 480)
        assert config.api_base_url == "http://localhost:8000"
        assert config.cleanup_after_test == True
        
        logger.info("✓ create_default_config test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ create_default_config test failed: {e}")
        return False


def test_load_test_reporter():
    """Test the LoadTestReporter class."""
    logger.info("Testing LoadTestReporter...")
    
    try:
        config = LoadTestConfig(concurrent_users=10, test_duration_seconds=60)
        metrics = TestMetrics()
        
        # Add some test data
        metrics.successful_requests = 45
        metrics.failed_requests = 5
        metrics.api_response_times = [1.0, 1.5, 2.0, 1.2, 1.8] * 9  # 45 successful requests
        metrics.job_processing_times = [5.0, 6.0, 4.5, 7.0, 5.5] * 9  # 45 jobs
        metrics.worker_utilization = [20.0, 30.0, 25.0, 40.0, 35.0] * 12  # 60 measurements
        metrics.concurrent_users_peak = 10
        
        # Generate report
        report = LoadTestReporter.generate_report(metrics, config)
        
        assert "# Shrimp Counting API Load Test Report" in report
        assert "Concurrent Users: 10" in report
        assert "Successful Requests: 45" in report
        assert "Failed Requests: 5" in report
        assert "Error Rate: 10.00%" in report
        assert "P50 Response Time:" in report
        assert "P95 Response Time:" in report
        assert "Peak Worker Utilization:" in report
        
        # Test saving to file
        temp_file = Path(tempfile.mktemp(suffix=".md"))
        report_with_file = LoadTestReporter.generate_report(metrics, config, str(temp_file))
        
        assert temp_file.exists(), "Report file should be created"
        temp_file.unlink()  # Clean up
        
        logger.info("✓ LoadTestReporter test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ LoadTestReporter test failed: {e}")
        return False


async def test_load_test_runner_basic():
    """Test basic LoadTestRunner functionality (without actual API calls)."""
    logger.info("Testing LoadTestRunner basic functionality...")
    
    try:
        config = LoadTestConfig(
            concurrent_users=2,
            test_duration_seconds=5,  # Very short test
            ramp_up_time_seconds=1,
            cleanup_after_test=True
        )
        
        runner = LoadTestRunner(config)
        
        # Test ramp-up logic
        await runner.ramp_up_users()
        assert len(runner.users) == 2, f"Should have 2 users, got {len(runner.users)}"
        
        # Test user creation
        for i, user in enumerate(runner.users):
            assert user.user_id == i
            assert user.config == config
            assert user.metrics == runner.metrics
        
        # Stop users
        await runner.stop_all_users()
        
        logger.info("✓ LoadTestRunner basic test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ LoadTestRunner basic test failed: {e}")
        return False


def test_integration_example():
    """Test integration example without actual API calls."""
    logger.info("Testing integration example...")
    
    try:
        # Create configuration
        config = LoadTestConfig(
            concurrent_users=5,
            test_duration_seconds=10,
            ramp_up_time_seconds=2,
            api_base_url="http://localhost:8000"
        )
        
        # Create components
        generator = VideoGenerator(config)
        metrics = TestMetrics()
        user = LoadTestUser(1, config, generator, metrics)
        
        # Test video generation
        video_path = generator.create_test_video(1)
        assert video_path.exists(), "Test video should be created"
        
        # Clean up
        generator.cleanup()
        assert not video_path.exists(), "Test video should be cleaned up"
        
        logger.info("✓ Integration example test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Integration example test failed: {e}")
        return False


async def run_all_tests():
    """Run all load testing validation tests."""
    logger.info("Starting load testing validation tests...")
    
    tests = [
        ("VideoGenerator", test_video_generator),
        ("LoadTestConfig", test_load_test_config),
        ("TestMetrics", test_test_metrics),
        ("create_default_config", test_create_default_config),
        ("LoadTestReporter", test_load_test_reporter),
        ("LoadTestRunner Basic", test_load_test_runner_basic),
        ("Integration Example", test_integration_example),
    ]
    
    results = []
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running test: {test_name}")
        logger.info(f"{'='*50}")
        
        try:
            if asyncio.iscoroutinefunction(test_func):
                success = await test_func()
            else:
                success = test_func()
            
            if success:
                logger.info(f"✓ {test_name} - PASSED")
                passed += 1
            else:
                logger.error(f"✗ {test_name} - FAILED")
            results.append((test_name, success))
        except Exception as e:
            logger.error(f"✗ {test_name} - ERROR: {e}")
            results.append((test_name, False))
    
    # Print summary
    logger.info(f"\n{'='*50}")
    logger.info("LOAD TESTING VALIDATION SUMMARY")
    logger.info(f"{'='*50}")
    logger.info(f"Total tests: {total}")
    logger.info(f"Passed: {passed}")
    logger.info(f"Failed: {total - passed}")
    logger.info(f"Success rate: {(passed/total)*100:.1f}%")
    
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        logger.info(f"  {test_name}: {status}")
    
    if passed == total:
        logger.info("\n🎉 All load testing validation tests passed!")
        logger.info("\nLoad testing tools are ready for use!")
        logger.info("Usage examples:")
        logger.info("  - python tools/load_testing/load_test_runner.py")
        logger.info("  - python test_load_testing.py")
        logger.info("  - from tools.load_testing import run_quick_load_test")
        return True
    else:
        logger.warning(f"\n⚠️  {total - passed} test(s) failed. Please check the implementation.")
        return False


if __name__ == "__main__":
    success = asyncio.run(run_all_tests())
    exit(0 if success else 1)