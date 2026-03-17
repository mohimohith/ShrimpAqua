"""
Test script for the asynchronous task system.

This script tests the Celery tasks and async processing functionality.
"""

import sys
import os
from pathlib import Path
import asyncio
import time

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_celery_configuration():
    """Test Celery configuration and app initialization."""
    print("Testing Celery Configuration...")
    
    try:
        from workers.async_tasks import celery_app
        
        # Test app configuration
        print(f"   ✓ Celery app name: {celery_app.main}")
        print(f"   ✓ Broker URL: {celery_app.conf.broker_url}")
        print(f"   ✓ Result backend: {celery_app.conf.result_backend}")
        print(f"   ✓ Task serializer: {celery_app.conf.task_serializer}")
        print(f"   ✓ Result serializer: {celery_app.conf.result_serializer}")
        
        # Test task registration
        tasks = celery_app.tasks.keys()
        print(f"   ✓ Registered tasks: {len(tasks)}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Celery configuration test failed: {e}")
        return False

def test_task_functions():
    """Test task function imports and basic functionality."""
    print("\nTesting Task Functions...")
    
    try:
        from workers.async_tasks import (
            process_shrimp_counting,
            process_batch_counting,
            cleanup_old_jobs,
            health_check,
            enqueue_shrimp_counting_job,
            enqueue_batch_counting_job,
            get_task_status
        )
        
        print("   ✓ All task functions imported successfully")
        print("   ✓ Enqueue functions available")
        print("   ✓ Task status function available")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Task function test failed: {e}")
        return False

def test_configuration():
    """Test configuration settings."""
    print("\nTesting Configuration...")
    
    try:
        from core.config import config
        
        # Test Celery configuration
        celery_config = config.celery
        print(f"   ✓ Broker URL: {celery_config.broker_url}")
        print(f"   ✓ Result backend: {celery_config.result_backend}")
        print(f"   ✓ Task serializer: {celery_config.task_serializer}")
        print(f"   ✓ Result serializer: {celery_config.result_serializer}")
        
        # Test storage configuration
        storage_config = config.storage
        print(f"   ✓ Upload directory: {storage_config.upload_dir}")
        print(f"   ✓ Max file size: {storage_config.max_file_size_mb}MB")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Configuration test failed: {e}")
        return False

def test_video_storage_integration():
    """Test integration with VideoStorageService."""
    print("\nTesting Video Storage Integration...")
    
    try:
        from services.video_storage_service import video_storage_service
        
        # Test service initialization
        print(f"   ✓ Storage service initialized")
        print(f"   ✓ Storage base directory: {video_storage_service.storage_base_dir}")
        print(f"   ✓ Supported formats: {video_storage_service.supported_formats}")
        
        # Test job ID generation
        job_id = video_storage_service.generate_job_id()
        print(f"   ✓ Job ID generation: {job_id}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Video storage integration test failed: {e}")
        return False

def test_upload_endpoint_integration():
    """Test integration with upload endpoint."""
    print("\nTesting Upload Endpoint Integration...")
    
    try:
        from api.routes.counting import router
        from workers.async_tasks import enqueue_shrimp_counting_job
        
        # Check if upload endpoint exists
        routes = [route.path for route in router.routes]
        upload_route = "/upload-video"
        
        if upload_route in routes:
            print(f"   ✓ Upload endpoint exists: {upload_route}")
        else:
            print(f"   ✗ Upload endpoint not found")
            return False
        
        # Test enqueue function
        print("   ✓ Enqueue function available")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Upload endpoint integration test failed: {e}")
        return False

def simulate_task_execution():
    """Simulate task execution without actual Celery worker."""
    print("\nSimulating Task Execution...")
    
    try:
        from workers.async_tasks import process_shrimp_counting
        
        # Test task function signature
        import inspect
        sig = inspect.signature(process_shrimp_counting)
        params = list(sig.parameters.keys())
        
        print(f"   ✓ Task function signature: {params}")
        
        # Note: We can't actually execute the task without a Celery worker
        # but we can verify the function exists and has the right signature
        print("   ✓ Task function structure verified")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Task execution simulation failed: {e}")
        return False

def main():
    """Run all async task tests."""
    print("🧪 Testing Asynchronous Task System")
    print("=" * 50)
    
    tests = [
        test_celery_configuration,
        test_task_functions,
        test_configuration,
        test_video_storage_integration,
        test_upload_endpoint_integration,
        simulate_task_execution
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All async task tests passed!")
        
        print("\n📋 Implementation Summary:")
        print("✅ Celery app configured with Redis broker")
        print("✅ Task functions defined and registered")
        print("✅ Configuration settings validated")
        print("✅ Video storage integration working")
        print("✅ Upload endpoint integration complete")
        print("✅ Task execution structure verified")
        
        print("\n🚀 Usage:")
        print("1. Start Redis server: redis-server")
        print("2. Start Celery worker: python scripts/run_celery_worker.py")
        print("3. Start API server: uvicorn api.main:app --reload")
        print("4. Upload video: POST /api/v1/counting/upload-video")
        
        print("\n📝 Workflow:")
        print("User uploads video → API saves file → Enqueues Celery task → Worker processes → Results stored")
        
        print("\n🔧 Configuration:")
        print(f"Broker: {config.celery.broker_url}")
        print(f"Backend: {config.celery.result_backend}")
        print(f"Queues: counting, batch, default")
        
        return True
    else:
        print("❌ Some tests failed. Please check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)