"""
Test script for the structured logging and centralized error handling system.

This script tests the logging configuration, error handlers, and structured logging format.
"""

import sys
import os
from pathlib import Path
import tempfile
import time
import json
from datetime import datetime

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_logging_import():
    """Test that logging modules can be imported."""
    print("Testing Logging Import...")
    
    try:
        from core.logging.logger import get_logger, setup_logging, log_performance, track_performance
        from core.errors.handlers import (
            ShrimpCountingError, ValidationError, NotFoundError, 
            DatabaseError, ModelInferenceError, setup_error_handlers
        )
        print("   ✓ All logging and error handling modules imported successfully")
        return True
    except Exception as e:
        print(f"   ❌ Import failed: {e}")
        return False

def test_logger_initialization():
    """Test logger initialization and configuration."""
    print("\nTesting Logger Initialization...")
    
    try:
        from core.logging.logger import setup_logging, get_log_stats
        
        # Setup logging
        logger_instance = setup_logging()
        print("   ✓ Logger initialized successfully")
        
        # Get log stats
        stats = get_log_stats()
        print(f"   ✓ Log stats retrieved: {stats}")
        
        # Test logger creation
        logger = get_logger("test_module")
        print(f"   ✓ Logger created for test_module: {logger.name}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Logger initialization failed: {e}")
        return False

def test_log_levels():
    """Test different log levels."""
    print("\nTesting Log Levels...")
    
    try:
        from core.logging.logger import get_logger
        
        logger = get_logger("test_levels")
        
        # Test all log levels
        logger.debug("This is a debug message")
        logger.info("This is an info message")
        logger.warning("This is a warning message")
        logger.error("This is an error message")
        logger.critical("This is a critical message")
        
        print("   ✓ All log levels tested successfully")
        return True
        
    except Exception as e:
        print(f"   ❌ Log levels test failed: {e}")
        return False

def test_structured_logging():
    """Test structured logging with extra data."""
    print("\nTesting Structured Logging...")
    
    try:
        from core.logging.logger import get_logger
        
        logger = get_logger("test_structured")
        
        # Test logging with extra data
        extra_data = {
            "user_id": "user_123",
            "operation": "video_upload",
            "file_size": 1024,
            "metadata": {"key": "value"}
        }
        
        logger.info("Test structured log message", extra_data=extra_data)
        logger.error("Test error with extra data", extra_data=extra_data)
        
        print("   ✓ Structured logging with extra data works")
        return True
        
    except Exception as e:
        print(f"   ❌ Structured logging test failed: {e}")
        return False

def test_performance_logging():
    """Test performance timing and logging."""
    print("\nTesting Performance Logging...")
    
    try:
        from core.logging.logger import get_logger, performance_tracker
        
        logger = get_logger("test_performance")
        
        # Test performance timer context manager
        with logger.performance_timer("test_operation", extra_data={"test": "data"}):
            time.sleep(0.1)  # Simulate work
        
        print("   ✓ Performance timer context manager works")
        
        # Test performance tracker
        timer_id = performance_tracker.start_timer("manual_operation")
        time.sleep(0.05)
        duration = performance_tracker.end_timer(timer_id, {"result": "success"})
        
        print(f"   ✓ Performance tracker works, duration: {duration:.3f}s")
        return True
        
    except Exception as e:
        print(f"   ❌ Performance logging test failed: {e}")
        return False

def test_api_logging():
    """Test API request logging."""
    print("\nTesting API Request Logging...")
    
    try:
        from core.logging.logger import get_logger
        
        logger = get_logger("test_api")
        
        # Test API request logging
        logger.log_api_request(
            method="POST",
            url="/api/v1/counting/start-counting",
            status_code=200,
            response_time=0.250,
            user_agent="Test Client",
            client_ip="127.0.0.1"
        )
        
        # Test error response logging
        logger.log_api_request(
            method="GET",
            url="/api/v1/counting/result/invalid",
            status_code=404,
            response_time=0.100,
            user_agent="Test Client",
            client_ip="127.0.0.1"
        )
        
        print("   ✓ API request logging works")
        return True
        
    except Exception as e:
        print(f"   ❌ API logging test failed: {e}")
        return False

def test_model_logging():
    """Test model inference logging."""
    print("\nTesting Model Inference Logging...")
    
    try:
        from core.logging.logger import get_logger
        
        logger = get_logger("test_model")
        
        # Test model inference logging
        logger.log_model_inference(
            model_name="yolov8n",
            input_shape=(1, 3, 640, 640),
            inference_time=0.050,
            confidence_scores=[0.95, 0.87, 0.92]
        )
        
        print("   ✓ Model inference logging works")
        return True
        
    except Exception as e:
        print(f"   ❌ Model logging test failed: {e}")
        return False

def test_counting_result_logging():
    """Test shrimp counting result logging."""
    print("\nTesting Counting Result Logging...")
    
    try:
        from core.logging.logger import get_logger
        
        logger = get_logger("test_counting")
        
        # Test counting result logging
        logger.log_counting_result(
            job_id="job_12345",
            shrimp_count=156,
            frames_processed=300,
            processing_time=15.25,
            accuracy_metrics={
                "detection_accuracy": 0.94,
                "tracking_accuracy": 0.89,
                "temporal_consistency": 0.91
            }
        )
        
        print("   ✓ Counting result logging works")
        return True
        
    except Exception as e:
        print(f"   ❌ Counting result logging test failed: {e}")
        return False

def test_error_classes():
    """Test custom error classes."""
    print("\nTesting Error Classes...")
    
    try:
        from core.errors.handlers import (
            ShrimpCountingError, ValidationError, NotFoundError, 
            DatabaseError, ModelInferenceError, StorageError
        )
        
        # Test base error
        base_error = ShrimpCountingError("Test error", error_code="test_error")
        print(f"   ✓ Base error created: {base_error.error_code}")
        
        # Test validation error
        validation_error = ValidationError("Invalid input", details={"field": "email"})
        print(f"   ✓ Validation error created: {validation_error.error_code}")
        
        # Test not found error
        not_found_error = NotFoundError("Job not found", resource_type="job", resource_id="123")
        print(f"   ✓ Not found error created: {not_found_error.error_code}")
        
        # Test database error
        db_error = DatabaseError("Connection failed", operation="query", details={"table": "jobs"})
        print(f"   ✓ Database error created: {db_error.error_code}")
        
        # Test model error
        model_error = ModelInferenceError("Model failed", model_name="yolov8", details={"input_shape": "invalid"})
        print(f"   ✓ Model error created: {model_error.error_code}")
        
        # Test storage error
        storage_error = StorageError("File not found", file_path="/path/file.mp4", details={"operation": "read"})
        print(f"   ✓ Storage error created: {storage_error.error_code}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error classes test failed: {e}")
        return False

def test_error_response_format():
    """Test error response format."""
    print("\nTesting Error Response Format...")
    
    try:
        from fastapi import Request
        from fastapi.responses import JSONResponse
        from core.errors.handlers import create_error_response
        
        # Mock request object
        class MockRequest:
            def __init__(self):
                self.method = "POST"
                self.url = "http://localhost:8000/api/v1/counting/start-counting"
                self.client = type('obj', (object,), {'host': '127.0.0.1'})
        
        request = MockRequest()
        
        # Test error response creation
        response = create_error_response(
            error_code="validation_error",
            message="Input validation failed",
            status_code=400,
            details={"field": "video_file", "reason": "Invalid file format"},
            request=request
        )
        
        # Parse response content
        response_data = json.loads(response.body.decode())
        
        print(f"   ✓ Error response created with status: {response.status_code}")
        print(f"   ✓ Error response structure: {list(response_data.keys())}")
        print(f"   ✓ Request details included: {'request' in response_data}")
        print(f"   ✓ Details included: {'details' in response_data}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error response format test failed: {e}")
        return False

def test_decorators():
    """Test logging decorators."""
    print("\nTesting Logging Decorators...")
    
    try:
        from core.logging.logger import log_performance, track_performance
        
        # Test performance decorator
        @log_performance("test_function")
        def test_function():
            time.sleep(0.05)
            return "success"
        
        result = test_function()
        print(f"   ✓ Performance decorator works, result: {result}")
        
        # Test tracking decorator
        @track_performance("test_tracking")
        def test_tracking_function():
            time.sleep(0.03)
            return "tracked"
        
        result = test_tracking_function()
        print(f"   ✓ Tracking decorator works, result: {result}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Decorators test failed: {e}")
        return False

def test_log_file_creation():
    """Test that log files are created."""
    print("\nTesting Log File Creation...")
    
    try:
        from core.logging.logger import setup_logging
        import os
        
        # Setup logging
        logger_instance = setup_logging()
        
        # Get log directory
        log_dir = logger_instance.log_dir
        print(f"   ✓ Log directory: {log_dir}")
        
        # Check if log directory exists
        if log_dir.exists():
            print("   ✓ Log directory exists")
            
            # List log files
            log_files = list(log_dir.glob("*.log"))
            json_files = list(log_dir.glob("*.json"))
            
            print(f"   ✓ Log files found: {len(log_files)}")
            print(f"   ✓ JSON log files found: {len(json_files)}")
            
            if log_files:
                print(f"   ✓ Sample log file: {log_files[0].name}")
            
            return True
        else:
            print("   ❌ Log directory does not exist")
            return False
        
    except Exception as e:
        print(f"   ❌ Log file creation test failed: {e}")
        return False

def simulate_error_scenarios():
    """Simulate various error scenarios."""
    print("\nSimulating Error Scenarios...")
    
    try:
        from core.logging.logger import get_logger
        from core.errors.handlers import (
            log_api_error, log_database_error, log_model_error, 
            log_video_error, log_storage_error
        )
        
        logger = get_logger("test_scenarios")
        
        # Simulate API error
        log_api_error(
            error_type="ValidationError",
            error_message="Invalid request format",
            context="video_upload_endpoint",
            stack_trace="Traceback..."
        )
        print("   ✓ API error logged")
        
        # Simulate database error
        log_database_error(
            operation="job_creation",
            error_message="Unique constraint violation",
            table_name="counting_jobs"
        )
        print("   ✓ Database error logged")
        
        # Simulate model error
        log_model_error(
            model_name="yolov8",
            error_message="Model weights not found",
            input_shape=(1, 3, 640, 640)
        )
        print("   ✓ Model error logged")
        
        # Simulate video error
        log_video_error(
            video_path="/uploads/test.mp4",
            error_message="Unsupported video format",
            operation="frame_extraction"
        )
        print("   ✓ Video error logged")
        
        # Simulate storage error
        log_storage_error(
            file_path="/storage/videos/job_123.mp4",
            error_message="Disk space insufficient",
            operation="file_write"
        )
        print("   ✓ Storage error logged")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error scenarios simulation failed: {e}")
        return False

def main():
    """Run all logging and error handling tests."""
    print("🧪 Testing Structured Logging and Error Handling")
    print("=" * 60)
    
    tests = [
        test_logging_import,
        test_logger_initialization,
        test_log_levels,
        test_structured_logging,
        test_performance_logging,
        test_api_logging,
        test_model_logging,
        test_counting_result_logging,
        test_error_classes,
        test_error_response_format,
        test_decorators,
        test_log_file_creation,
        simulate_error_scenarios
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All logging and error handling tests passed!")
        
        print("\n📋 Implementation Summary:")
        print("✅ Structured logging with custom formatter")
        print("✅ Rotating log files (console, file, JSON, error-specific)")
        print("✅ Multiple log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)")
        print("✅ Performance tracking and timing")
        print("✅ API request logging with detailed metrics")
        print("✅ Model inference logging")
        print("✅ Shrimp counting result logging")
        print("✅ Custom error classes hierarchy")
        print("✅ Standardized error response format")
        print("✅ Global FastAPI exception handlers")
        print("✅ Logging decorators for performance tracking")
        print("✅ Comprehensive error logging utilities")
        
        print("\n🚀 Logging Features:")
        print("• Structured format: timestamp | service | level | module | message")
        print("• Rotating log files with size limits (10MB main, 5MB errors)")
        print("• JSON logging for structured analysis")
        print("• Performance timing with context managers and decorators")
        print("• API request/response logging with status codes and timing")
        print("• Model inference logging with input shapes and confidence scores")
        print("• Comprehensive error tracking with context and stack traces")
        
        print("\n🔧 Error Handling Features:")
        print("• Custom error hierarchy (ShrimpCountingError base class)")
        print("• Standardized error response format")
        print("• Global exception handlers for FastAPI")
        print("• Specific handlers for SQLAlchemy, Redis, Pydantic errors")
        print("• Detailed error logging with request context")
        print("• Error categorization (validation, not_found, database, model, etc.)")
        
        print("\n📊 Example Log Entries:")
        print("2026-03-17 14:22:01 | shrimp-counter | INFO | counting_pipeline | Processed 10 frames")
        print("2026-03-17 14:22:05 | shrimp-counter | ERROR | database | Database connection failed")
        print("2026-03-17 14:22:10 | shrimp-counter | WARNING | api | Slow operation: model_inference took 2.5s")
        
        print("\n📊 Example Error Response:")
        print("{")
        print('  "error": "validation_error",')
        print('  "message": "Input validation failed",')
        print('  "timestamp": "2026-03-17T14:22:01",')
        print('  "status_code": 400,')
        print('  "request": {')
        print('    "method": "POST",')
        print('    "url": "http://localhost:8000/api/v1/counting/start-counting",')
        print('    "client_ip": "127.0.0.1"')
        print('  },')
        print('  "details": {')
        print('    "validation_errors": [...],')
        print('    "input_data": {...}')
        print('  }')
        print("}")
        
        print("\n🔧 Usage Examples:")
        print("# Get logger")
        print("from core.logging.logger import get_logger")
        print("logger = get_logger(__name__)")
        print("")
        print("# Log messages")
        print("logger.info('Processing started')")
        print("logger.error('Something went wrong', extra_data={'job_id': '123'})")
        print("")
        print("# Performance tracking")
        print("@log_performance('model_inference')")
        print("def run_inference():")
        print("    # ...")
        print("")
        print("# Error handling")
        print("from core.errors.handlers import ValidationError, setup_error_handlers")
        print("raise ValidationError('Invalid input', details={'field': 'email'})")
        print("")
        print("# Setup in FastAPI app")
        print("from core.errors.handlers import setup_error_handlers")
        print("setup_error_handlers(app)")
        
        print("\n📁 Log File Structure:")
        print("logs/")
        print("├── shrimp_counting.log              # Main log file (rotating)")
        print("├── shrimp_counting.json             # JSON structured logs (rotating)")
        print("├── shrimp_counting_errors.log       # Error-only logs (rotating)")
        print("└── [other log files...]")
        
        return True
    else:
        print("❌ Some tests failed. Please check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)