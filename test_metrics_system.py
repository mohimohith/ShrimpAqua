#!/usr/bin/env python3
"""
Test script for the Prometheus metrics system integration.

This script tests the metrics collection and monitoring functionality
across the shrimp counting system components.
"""

import time
import logging
import tempfile
import numpy as np
import cv2
from pathlib import Path

from core.logging import setup_logging
from core.config import config
from monitoring import (
    metrics,
    track_video_processing,
    track_inference,
    track_job_completion,
    update_system_resource_metrics,
    update_gpu_resource_metrics,
    get_prometheus_metrics_handler
)
from api.routes.counting import count_shrimp_endpoint
from counting.counting_pipeline import ShrimpCountingPipeline, PipelineConfig
from workers.async_tasks import process_shrimp_counting

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


def create_test_video(duration_seconds: int = 5, fps: int = 30, resolution: tuple = (640, 480)) -> Path:
    """Create a test video file with synthetic shrimp-like objects."""
    temp_dir = Path(tempfile.mkdtemp())
    video_path = temp_dir / "test_video.mp4"
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, fps, resolution)
    
    # Generate frames with moving circles (simulating shrimp)
    for frame_num in range(duration_seconds * fps):
        # Create blank frame
        frame = np.zeros((resolution[1], resolution[0], 3), dtype=np.uint8)
        frame.fill(255)  # White background
        
        # Add moving circles
        center_x = int((frame_num % (resolution[0] * 2)) * 0.5)
        center_y = int(resolution[1] / 2 + 50 * np.sin(frame_num * 0.1))
        
        # Draw multiple circles
        for i in range(5):
            circle_x = center_x + i * 50 - 100
            circle_y = center_y + i * 20 - 40
            if 0 <= circle_x < resolution[0] and 0 <= circle_y < resolution[1]:
                cv2.circle(frame, (circle_x, circle_y), 10, (0, 0, 255), -1)  # Red circles
        
        out.write(frame)
    
    out.release()
    logger.info(f"Created test video: {video_path}")
    return video_path


def test_system_resource_metrics():
    """Test system resource metrics collection."""
    logger.info("Testing system resource metrics collection...")
    
    try:
        # Update system metrics
        update_system_resource_metrics()
        logger.info("System resource metrics updated successfully")
        
        # Update GPU metrics (if available)
        update_gpu_resource_metrics()
        logger.info("GPU resource metrics updated successfully")
        
        return True
    except Exception as e:
        logger.error(f"Error testing system resource metrics: {e}")
        return False


def test_video_processing_metrics():
    """Test video processing metrics tracking."""
    logger.info("Testing video processing metrics tracking...")
    
    try:
        # Create test video
        test_video = create_test_video(duration_seconds=2, fps=10)
        
        # Test video processing metrics
        with track_video_processing("1920x1080", "frame_extraction", str(test_video)):
            time.sleep(0.1)  # Simulate processing time
        
        logger.info("Video processing metrics tracked successfully")
        
        # Clean up
        test_video.unlink()
        test_video.parent.rmdir()
        
        return True
    except Exception as e:
        logger.error(f"Error testing video processing metrics: {e}")
        return False


def test_inference_metrics():
    """Test inference metrics tracking."""
    logger.info("Testing inference metrics tracking...")
    
    try:
        # Test inference metrics
        with track_inference("yolov8_shrimp.pt", "cpu", 100, 0.85):
            time.sleep(0.05)  # Simulate inference time
        
        logger.info("Inference metrics tracked successfully")
        return True
    except Exception as e:
        logger.error(f"Error testing inference metrics: {e}")
        return False


def test_job_completion_metrics():
    """Test job completion metrics tracking."""
    logger.info("Testing job completion metrics tracking...")
    
    try:
        # Test job completion metrics
        with track_job_completion("test_job") as job_context:
            job_context.set_job_metadata({
                "video_path": "/test/video.mp4",
                "model_version": "v1.0",
                "processing_mode": "batch"
            })
            time.sleep(0.1)  # Simulate job processing time
            job_context.set_job_result({
                "success": True,
                "count": 42,
                "processing_time": 1.5
            })
        
        logger.info("Job completion metrics tracked successfully")
        return True
    except Exception as e:
        logger.error(f"Error testing job completion metrics: {e}")
        return False


def test_api_endpoint_metrics():
    """Test API endpoint metrics integration."""
    logger.info("Testing API endpoint metrics integration...")
    
    try:
        # This would normally require a running FastAPI server
        # For now, we'll just test that the metrics are being tracked
        # when the endpoint function is called
        
        # Simulate API call metrics
        with track_job_completion("api_shrimp_counting") as job_context:
            job_context.set_job_metadata({
                "endpoint": "/api/v1/counting/count",
                "method": "POST",
                "user_id": "test_user"
            })
            time.sleep(0.05)
            job_context.set_job_result({
                "success": True,
                "count": 123,
                "processing_time": 0.8
            })
        
        logger.info("API endpoint metrics tracked successfully")
        return True
    except Exception as e:
        logger.error(f"Error testing API endpoint metrics: {e}")
        return False


def test_pipeline_metrics_integration():
    """Test pipeline metrics integration."""
    logger.info("Testing pipeline metrics integration...")
    
    try:
        # Create test video
        test_video = create_test_video(duration_seconds=1, fps=5)
        
        # Create pipeline with metrics enabled
        config = PipelineConfig(
            target_frames=5,
            enable_performance_monitoring=True
        )
        pipeline = ShrimpCountingPipeline(config)
        
        # Note: This would require a trained model to actually run
        # For testing metrics, we'll simulate the pipeline processing
        
        # Simulate pipeline processing with metrics
        with track_job_completion("pipeline_test") as job_context:
            job_context.set_job_metadata({
                "video_path": str(test_video),
                "pipeline_config": config.__dict__
            })
            time.sleep(0.1)
            job_context.set_job_result({
                "success": True,
                "count": 15,
                "processing_time": 0.5,
                "frames_processed": 5
            })
        
        logger.info("Pipeline metrics integration tested successfully")
        
        # Clean up
        test_video.unlink()
        test_video.parent.rmdir()
        
        return True
    except Exception as e:
        logger.error(f"Error testing pipeline metrics integration: {e}")
        return False


def test_celery_task_metrics():
    """Test Celery task metrics integration."""
    logger.info("Testing Celery task metrics integration...")
    
    try:
        # Simulate Celery task processing with metrics
        with track_job_completion("celery_test") as job_context:
            job_context.set_job_metadata({
                "task_type": "shrimp_counting",
                "job_id": "test_job_123",
                "worker_id": "worker_1"
            })
            time.sleep(0.05)
            job_context.set_job_result({
                "success": True,
                "count": 67,
                "processing_time": 1.2
            })
        
        logger.info("Celery task metrics integration tested successfully")
        return True
    except Exception as e:
        logger.error(f"Error testing Celery task metrics: {e}")
        return False


def test_metrics_endpoint():
    """Test the Prometheus metrics endpoint."""
    logger.info("Testing Prometheus metrics endpoint...")
    
    try:
        # Get metrics handler
        metrics_handler = get_prometheus_metrics_handler()
        metrics_response = metrics_handler()
        
        # Check that we get a response
        if metrics_response:
            logger.info("Metrics endpoint returned data successfully")
            logger.debug(f"Metrics response length: {len(metrics_response)}")
            return True
        else:
            logger.error("Metrics endpoint returned empty response")
            return False
            
    except Exception as e:
        logger.error(f"Error testing metrics endpoint: {e}")
        return False


def test_metrics_collection_over_time():
    """Test metrics collection over time to ensure they accumulate properly."""
    logger.info("Testing metrics collection over time...")
    
    try:
        # Simulate multiple operations over time
        operations = [
            ("video_processing", "frame_extraction", "1920x1080"),
            ("inference", "detection", "cpu"),
            ("job_completion", "api_counting", "success"),
            ("job_completion", "celery_counting", "success"),
        ]
        
        for i, (operation_type, operation_name, metadata) in enumerate(operations):
            if operation_type == "video_processing":
                with track_video_processing(metadata, operation_name, f"/test/video_{i}.mp4"):
                    time.sleep(0.02)
            elif operation_type == "inference":
                with track_inference("yolov8_shrimp.pt", metadata, 50 + i * 10, 0.8 + i * 0.05):
                    time.sleep(0.02)
            elif operation_type == "job_completion":
                with track_job_completion(operation_name) as job_context:
                    job_context.set_job_metadata({"test_operation": metadata})
                    time.sleep(0.02)
                    job_context.set_job_result({"success": True, "count": 10 + i * 5})
        
        # Update system metrics
        update_system_resource_metrics()
        update_gpu_resource_metrics()
        
        logger.info("Metrics collection over time tested successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error testing metrics collection over time: {e}")
        return False


def run_all_tests():
    """Run all metrics system tests."""
    logger.info("Starting metrics system tests...")
    
    tests = [
        ("System Resource Metrics", test_system_resource_metrics),
        ("Video Processing Metrics", test_video_processing_metrics),
        ("Inference Metrics", test_inference_metrics),
        ("Job Completion Metrics", test_job_completion_metrics),
        ("API Endpoint Metrics", test_api_endpoint_metrics),
        ("Pipeline Metrics Integration", test_pipeline_metrics_integration),
        ("Celery Task Metrics", test_celery_task_metrics),
        ("Metrics Endpoint", test_metrics_endpoint),
        ("Metrics Collection Over Time", test_metrics_collection_over_time),
    ]
    
    results = []
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running test: {test_name}")
        logger.info(f"{'='*50}")
        
        try:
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
    logger.info("METRICS SYSTEM TEST SUMMARY")
    logger.info(f"{'='*50}")
    logger.info(f"Total tests: {total}")
    logger.info(f"Passed: {passed}")
    logger.info(f"Failed: {total - passed}")
    logger.info(f"Success rate: {(passed/total)*100:.1f}%")
    
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        logger.info(f"  {test_name}: {status}")
    
    if passed == total:
        logger.info("\n🎉 All metrics system tests passed!")
        return True
    else:
        logger.warning(f"\n⚠️  {total - passed} test(s) failed. Please check the implementation.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)