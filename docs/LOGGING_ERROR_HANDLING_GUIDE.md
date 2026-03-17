# Structured Logging and Error Handling Implementation Guide

This guide explains the implementation of structured logging and centralized error handling for the shrimp counting system.

## Overview

The logging and error handling system provides comprehensive monitoring, debugging, and error management capabilities with structured log format, rotating log files, and standardized error responses.

## Architecture

```
FastAPI Application → Error Handlers → Structured Logging → Log Files
```

### Components

1. **Structured Logger** (`core/logging/logger.py`)
   - Custom log formatter with structured format
   - Rotating log files with size limits
   - Performance tracking and timing
   - Multiple output formats (console, file, JSON)

2. **Error Handling** (`core/errors/handlers.py`)
   - Custom error hierarchy
   - Standardized error response format
   - Global FastAPI exception handlers
   - Comprehensive error logging

## Structured Logging

### Log Format

```
timestamp | service_name | log_level | module | message
```

**Example:**
```
2026-03-17 14:22:01 | shrimp-counter | INFO | counting_pipeline | Processed 10 frames
2026-03-17 14:22:05 | shrimp-counter | ERROR | database | Database connection failed
2026-03-17 14:22:10 | shrimp-counter | WARNING | api | Slow operation: model_inference took 2.5s
```

### Log Levels

- **DEBUG**: Detailed debugging information
- **INFO**: General information and progress updates
- **WARNING**: Warning messages for potential issues
- **ERROR**: Error messages for failed operations
- **CRITICAL**: Critical errors requiring immediate attention

### Log File Structure

```
logs/
├── shrimp_counting.log              # Main log file (rotating, 10MB)
├── shrimp_counting.json             # JSON structured logs (rotating, 10MB)
├── shrimp_counting_errors.log       # Error-only logs (rotating, 5MB)
└── [other log files...]
```

## Logger Configuration

### Basic Usage

```python
from core.logging.logger import get_logger

# Get logger for current module
logger = get_logger(__name__)

# Log messages
logger.info("Processing started")
logger.error("Something went wrong", extra_data={"job_id": "123"})
logger.warning("Potential issue detected")
```

### Structured Logging with Extra Data

```python
# Log with additional structured data
extra_data = {
    "user_id": "user_123",
    "operation": "video_upload",
    "file_size": 1024,
    "metadata": {"key": "value"}
}

logger.info("Video uploaded successfully", extra_data=extra_data)
logger.error("Upload failed", extra_data=extra_data)
```

### Performance Tracking

```python
from core.logging.logger import get_logger

logger = get_logger(__name__)

# Using context manager
with logger.performance_timer("model_inference", extra_data={"model": "yolov8"}):
    # Perform inference
    result = model.predict(input_data)

# Using performance tracker
from core.logging.logger import performance_tracker

timer_id = performance_tracker.start_timer("database_query")
# Execute query
result = db.query(...)
performance_tracker.end_timer(timer_id, {"rows": len(result)})
```

### API Request Logging

```python
from core.logging.logger import get_logger

logger = get_logger(__name__)

# Log API requests
logger.log_api_request(
    method="POST",
    url="/api/v1/counting/start-counting",
    status_code=200,
    response_time=0.250,
    user_agent="Test Client",
    client_ip="127.0.0.1"
)
```

### Model Inference Logging

```python
from core.logging.logger import get_logger

logger = get_logger(__name__)

# Log model inference
logger.log_model_inference(
    model_name="yolov8n",
    input_shape=(1, 3, 640, 640),
    inference_time=0.050,
    confidence_scores=[0.95, 0.87, 0.92]
)
```

### Counting Result Logging

```python
from core.logging.logger import get_logger

logger = get_logger(__name__)

# Log counting results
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
```

## Error Handling

### Custom Error Hierarchy

```python
from core.errors.handlers import (
    ShrimpCountingError, ValidationError, NotFoundError,
    DatabaseError, ModelInferenceError, StorageError
)

# Base error
raise ShrimpCountingError("General error", error_code="general_error")

# Validation error
raise ValidationError("Invalid input", details={"field": "email"})

# Not found error
raise NotFoundError("Job not found", resource_type="job", resource_id="123")

# Database error
raise DatabaseError("Connection failed", operation="query")

# Model error
raise ModelInferenceError("Model failed", model_name="yolov8")

# Storage error
raise StorageError("File not found", file_path="/path/file.mp4")
```

### Error Response Format

```json
{
  "error": "validation_error",
  "message": "Input validation failed",
  "timestamp": "2026-03-17T14:22:01",
  "status_code": 400,
  "request": {
    "method": "POST",
    "url": "http://localhost:8000/api/v1/counting/start-counting",
    "client_ip": "127.0.0.1"
  },
  "details": {
    "validation_errors": [
      {
        "field": "video_file",
        "message": "File is required",
        "type": "missing"
      }
    ],
    "input_data": {...}
  }
}
```

### Global Error Handlers

```python
from fastapi import FastAPI
from core.errors.handlers import setup_error_handlers

app = FastAPI()

# Setup global error handlers
setup_error_handlers(app)
```

### Specific Error Handlers

```python
from fastapi import Request
from fastapi.responses import JSONResponse
from core.errors.handlers import create_error_response

# Custom error handler
@app.exception_handler(CustomError)
async def handle_custom_error(request: Request, exc: CustomError):
    return create_error_response(
        error_code="custom_error",
        message=str(exc),
        status_code=422,
        details={"custom_field": "custom_value"},
        request=request
    )
```

## Logging Decorators

### Performance Decorator

```python
from core.logging.logger import log_performance

@log_performance("model_inference")
def run_inference(model, input_data):
    # Perform inference
    return model.predict(input_data)

# Usage
result = run_inference(model, input_data)
# Automatically logs timing information
```

### Tracking Decorator

```python
from core.logging.logger import track_performance

@track_performance("database_operation")
def execute_query(query):
    # Execute database query
    return db.execute(query)

# Usage
result = execute_query("SELECT * FROM jobs")
# Automatically tracks and logs performance metrics
```

## Error Logging Utilities

### API Error Logging

```python
from core.errors.handlers import log_api_error

log_api_error(
    error_type="ValidationError",
    error_message="Invalid request format",
    context="video_upload_endpoint",
    stack_trace="Traceback..."
)
```

### Database Error Logging

```python
from core.errors.handlers import log_database_error

log_database_error(
    operation="job_creation",
    error_message="Unique constraint violation",
    table_name="counting_jobs"
)
```

### Model Error Logging

```python
from core.errors.handlers import log_model_error

log_model_error(
    model_name="yolov8",
    error_message="Model weights not found",
    input_shape=(1, 3, 640, 640)
)
```

### Video Error Logging

```python
from core.errors.handlers import log_video_error

log_video_error(
    video_path="/uploads/test.mp4",
    error_message="Unsupported video format",
    operation="frame_extraction"
)
```

### Storage Error Logging

```python
from core.errors.handlers import log_storage_error

log_storage_error(
    file_path="/storage/videos/job_123.mp4",
    error_message="Disk space insufficient",
    operation="file_write"
)
```

## FastAPI Integration

### Application Setup

```python
from fastapi import FastAPI
from core.logging.logger import setup_logging
from core.errors.handlers import setup_error_handlers

app = FastAPI()

# Setup logging
setup_logging()

# Setup error handlers
setup_error_handlers(app)

@app.get("/")
async def root():
    logger = get_logger(__name__)
    logger.info("Root endpoint accessed")
    return {"message": "Shrimp Counting API"}

@app.post("/api/v1/counting/start-counting")
async def start_counting(request: Request, video_file: UploadFile):
    logger = get_logger(__name__)
    
    try:
        # Process video
        result = await process_video(video_file)
        
        # Log successful processing
        logger.log_counting_result(
            job_id=result.job_id,
            shrimp_count=result.count,
            frames_processed=result.frames_processed,
            processing_time=result.processing_time
        )
        
        return {"job_id": result.job_id, "status": "processing"}
        
    except ValidationError as e:
        logger.error(f"Validation error: {e.message}")
        raise e
        
    except Exception as e:
        logger.critical(f"Unexpected error: {str(e)}")
        raise ShrimpCountingError("Processing failed", error_code="processing_error")
```

### Middleware for Request Logging

```python
from fastapi import Request, Response
from fastapi.middleware.base import BaseHTTPMiddleware
from core.logging.logger import get_logger

class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        logger = get_logger(__name__)
        
        # Log request start
        start_time = time.time()
        logger.info(f"Request started: {request.method} {request.url}")
        
        # Process request
        response = await call_next(request)
        
        # Calculate response time
        response_time = time.time() - start_time
        
        # Log response
        logger.log_api_request(
            method=request.method,
            url=str(request.url),
            status_code=response.status_code,
            response_time=response_time,
            user_agent=request.headers.get("user-agent"),
            client_ip=request.client.host if request.client else None
        )
        
        return response

# Add middleware to app
app.add_middleware(LoggingMiddleware)
```

## Configuration

### Environment Variables

```bash
# Logging configuration
LOG_LEVEL=INFO
LOG_DIR=./logs
LOG_MAX_SIZE=10485760  # 10MB in bytes
LOG_BACKUP_COUNT=5

# Application configuration
APP_NAME=shrimp-counter
```

### Configuration Class

```python
from core.config import config

# Access logging configuration
log_level = config.log_level
log_dir = config.storage.temp_dir / "logs"
app_name = config.app_name
```

## Best Practices

### 1. Use Appropriate Log Levels

```python
logger.debug("Detailed debugging information")
logger.info("General information and progress")
logger.warning("Potential issues or unexpected conditions")
logger.error("Error conditions that don't stop the application")
logger.critical("Critical errors that may cause application failure")
```

### 2. Include Context in Logs

```python
# Good: Include relevant context
logger.info("Job started", extra_data={
    "job_id": job_id,
    "video_path": video_path,
    "user_id": user_id
})

# Bad: Missing context
logger.info("Job started")
```

### 3. Use Structured Data

```python
# Good: Use structured data for analysis
logger.error("Database error", extra_data={
    "operation": "query",
    "table": "counting_jobs",
    "error_code": "constraint_violation"
})

# Bad: Unstructured message
logger.error("Database error in query on counting_jobs table: constraint violation")
```

### 4. Log Performance Metrics

```python
# Log timing for operations
with logger.performance_timer("model_inference", extra_data={"model": "yolov8"}):
    result = model.predict(input_data)

# Log API response times
logger.log_api_request(
    method="POST",
    url="/api/v1/counting/start-counting",
    status_code=200,
    response_time=0.250
)
```

### 5. Handle Errors Gracefully

```python
try:
    result = process_video(video_file)
except ValidationError as e:
    logger.error(f"Validation failed: {e.message}")
    raise e
except DatabaseError as e:
    logger.error(f"Database error: {e.message}")
    raise ShrimpCountingError("Database operation failed")
except Exception as e:
    logger.critical(f"Unexpected error: {str(e)}")
    raise ShrimpCountingError("Processing failed")
```

## Monitoring and Analysis

### Log Analysis

```python
import json
from pathlib import Path

# Read JSON logs for analysis
log_file = Path("logs/shrimp_counting.json")
with open(log_file) as f:
    for line in f:
        log_entry = json.loads(line)
        if log_entry["level"] == "ERROR":
            print(f"Error: {log_entry['message']}")
            print(f"Module: {log_entry['module']}")
            print(f"Timestamp: {log_entry['timestamp']}")
```

### Performance Monitoring

```python
from core.logging.logger import performance_tracker

# Get performance metrics
metrics = performance_tracker.get_metrics()

# Analyze slow operations
slow_operations = [
    metric for metric in metrics.values()
    if metric["duration"] and metric["duration"] > 1.0
]

for operation in slow_operations:
    print(f"Slow operation: {operation['operation']} took {operation['duration']:.2f}s")
```

### Error Rate Monitoring

```python
# Count errors by type
error_counts = {}
for log_entry in log_entries:
    if log_entry["level"] == "ERROR":
        error_type = log_entry.get("extra_data", {}).get("error_type", "unknown")
        error_counts[error_type] = error_counts.get(error_type, 0) + 1

print("Error rates by type:")
for error_type, count in error_counts.items():
    print(f"  {error_type}: {count}")
```

## Troubleshooting

### Common Issues

1. **Log files not created**
   - Check log directory permissions
   - Verify log directory path in configuration
   - Ensure logging is properly initialized

2. **Missing log entries**
   - Check log level configuration
   - Verify logger is properly configured
   - Check for exceptions in logging code

3. **Performance issues with logging**
   - Reduce log level in production
   - Use asynchronous logging for high-volume applications
   - Implement log sampling for high-frequency operations

4. **Error responses not formatted correctly**
   - Verify error handlers are properly registered
   - Check error response creation function
   - Ensure request context is available

### Debugging Tips

```python
# Enable debug logging
import logging
logging.getLogger().setLevel(logging.DEBUG)

# Test error handling
from core.errors.handlers import ShrimpCountingError
raise ShrimpCountingError("Test error", error_code="test_error")

# Check log file contents
with open("logs/shrimp_counting.log") as f:
    print(f.read())
```

This structured logging and error handling implementation provides comprehensive monitoring, debugging, and error management capabilities for the shrimp counting system, ensuring reliable operation and easy troubleshooting.